#!/usr/bin/env python3
r"""Compare offline action bundles or run strict real-checkpoint paired inference.

Offline comparison::

    python scripts/compare_pi05_precision.py compare \
        --baseline runs/bf16.npz --candidate runs/int8_dynamic.npz --out runs/cmp

Real-checkpoint v1 (explicit ids and an existing noise bank are mandatory)::

    python scripts/compare_pi05_precision.py run \
        --model-dir /path/pi05_libero_base \
        --observations runs/obs_50 \
        --sample-ids mid-libero_10-task0-trial0-replan0002 \
        --noise runs/saved_noise.npz \
        --tokenizer /path/tokenizer.model --norm-stats /path/norm_stats.json \
        --precisions bf16,int8_dynamic --out runs/paired-v1

For BF16/BF16 repeatability, pass ``--precisions bf16,bf16`` and declare
``--repeatability-max-abs`` before the run. Exit codes: 0 passed, 1 contract/data
error, 2 inference failure, 3 gate failed.
"""

from __future__ import annotations

import argparse
import gc
import importlib.metadata
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import uuid
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

try:
    from apxinf_robo import precision_compare as _pc
except ModuleNotFoundError:
    _SRC = str(Path(__file__).resolve().parents[1] / "src")
    if _SRC not in sys.path:
        sys.path.insert(0, _SRC)
    from apxinf_robo import precision_compare as _pc

DOMAINS = _pc.DOMAINS
PRECISION_ALIASES = _pc.PRECISION_ALIASES
PUBLISHED_RUN_SCHEMA = _pc.PUBLISHED_RUN_SCHEMA
ComparisonContract = _pc.ComparisonContract
ContractError = _pc.ContractError
PublishedRun = _pc.PublishedRun
SampleRecord = _pc.SampleRecord
arrays_from_result = _pc.arrays_from_result
checkpoint_manifest = _pc.checkpoint_manifest
compare_outputs = _pc.compare_outputs
engine_precision = _pc.engine_precision
environment_manifest = _pc.environment_manifest
evaluate_gates = _pc.evaluate_gates
load_bundle = _pc.load_bundle
load_paired_samples = _pc.load_paired_samples
repeatability_block = _pc.repeatability_block
resolve_published_run = _pc.resolve_published_run
save_bundle = _pc.save_bundle
sha256_file = _pc.sha256_file
validate_policy_metadata = _pc.validate_policy_metadata
verify_noise_echo = _pc.verify_noise_echo
write_report = _pc.write_report

EXIT_OK = 0
EXIT_CONTRACT = 1
EXIT_INFER = 2
EXIT_GATE = 3


def _contract_from(
    args: argparse.Namespace,
    *,
    baseline: str | None = None,
    candidate: str | None = None,
) -> ComparisonContract:
    return ComparisonContract(
        horizon=args.horizon,
        executed_prefix=args.executed_prefix,
        full_action_dim=args.full_action_dim,
        valid_action_dim=args.valid_action_dim,
        gripper_dim=args.gripper_dim,
        gripper_domain=args.gripper_domain,
        baseline_precision=baseline or getattr(args, "baseline_precision", "bf16"),
        candidate_precision=candidate
        or getattr(args, "candidate_precision", "int8_dynamic"),
    )


def _validate_max_prefix_mae(value: float | None, command: str) -> int | None:
    if value is not None and (
        isinstance(value, bool) or not math.isfinite(value) or value < 0.0
    ):
        print(
            f"{command}: --max-prefix-mae must be a finite non-negative number",
            file=sys.stderr,
        )
        return EXIT_CONTRACT
    return None


def _apply_gates(report: dict, args: argparse.Namespace) -> dict:
    gate = evaluate_gates(
        report,
        max_prefix_mae=args.max_prefix_mae,
        fail_on_gripper_flip=args.fail_on_gripper_flip,
        domain=args.gate_domain,
    )
    repeatability = report.get("repeatability")
    if repeatability is not None:
        tolerance = args.repeatability_max_abs
        observed = repeatability.get("max_abs")
        if tolerance is None:
            gate["reasons"].append("missing_repeatability_tolerance")
        elif not math.isfinite(float(tolerance)) or float(tolerance) < 0.0:
            gate["reasons"].append("invalid_repeatability_tolerance")
        elif observed is None or not np.isfinite(observed):
            gate["reasons"].append("missing_repeatability_max_abs")
        elif float(observed) > float(tolerance):
            gate["reasons"].append("repeatability_max_abs_exceeds")
        gate["repeatability_max_abs"] = (
            float(tolerance)
            if tolerance is not None and math.isfinite(float(tolerance))
            else None
        )
        gate["observed_repeatability_max_abs"] = (
            float(observed)
            if isinstance(observed, (int, float)) and np.isfinite(observed)
            else None
        )
        if gate["reasons"]:
            gate["status"] = "failed"
    report["gates"] = gate
    return gate


def _print_summary(report: dict, gate: dict) -> None:
    summary_domain = gate.get("domain") or report["metric_domain"]
    prefix = report["domains"].get(summary_domain) or {}
    mae = prefix.get("slices", {}).get("executed_prefix", {}).get("mae")
    gripper = (report.get("gripper") or {}).get("slices", {}).get("executed_prefix", {})
    payload = {
        "status": report["status"],
        "metric_domain": summary_domain,
        "prefix_mae": mae,
        "gripper_disagreement_rate": gripper.get("disagreement_rate"),
        "gate": gate,
    }
    published = report.get("published_run")
    if isinstance(published, Mapping) and published.get("run_id"):
        payload["run_id"] = published["run_id"]
    print(json.dumps(payload, sort_keys=True))


def _write_text_fsync(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())


def _pointer_references_run(pointer_target: Path, run_id: str) -> bool:
    """Return True if ``pointer_target`` points to ``run_id`` or cannot be safely inspected."""
    if not pointer_target.exists():
        return False
    try:
        document = json.loads(pointer_target.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 - fail safe: keep completed generation if uncertain
        return True
    if not isinstance(document, Mapping):
        return True
    published = document.get("published_run")
    if not isinstance(published, Mapping):
        return False
    return published.get("run_id") == run_id


def _publish_generation(
    *,
    report: dict,
    args: argparse.Namespace,
    labels: Sequence[str],
    loaded_records: Sequence[Sequence[SampleRecord]],
    run_id: str,
) -> int:
    """Write both bundles and the report into ``runs/<run_id>/``, then atomically swap one pointer."""
    out = Path(args.out)
    pointer_target = out / "report.json" if out.suffix != ".json" else out
    out_dir = pointer_target.parent
    gen_rel_dir = Path("runs") / run_id
    gen_dir = out_dir / gen_rel_dir
    pointer_tmp = out_dir / f".{pointer_target.name}.{run_id}.tmp"
    pointer_switch_attempted = False
    try:
        gen_dir.mkdir(parents=True, exist_ok=True)
        bundle_paths: dict[str, Path] = {}
        bundle_hashes: dict[str, str] = {}
        env_files: dict[str, str] = {}
        for role, label, records in zip(
            ("baseline", "candidate"), labels, loaded_records
        ):
            bundle_path = gen_dir / f"{role}_{label}.npz"
            save_bundle(bundle_path, records, run_id=run_id)
            digest = sha256_file(bundle_path)
            bundle_paths[role] = bundle_path
            bundle_hashes[role] = digest
            env_files[str(bundle_path)] = digest

        env_info = environment_manifest()
        env_info["files"] = env_files
        report["environment"] = env_info
        report["published_run"] = {
            "schema": PUBLISHED_RUN_SCHEMA,
            "run_id": run_id,
            "generation_dir": gen_rel_dir.as_posix(),
            "baseline": (gen_rel_dir / bundle_paths["baseline"].name).as_posix(),
            "candidate": (gen_rel_dir / bundle_paths["candidate"].name).as_posix(),
            "report": (gen_rel_dir / pointer_target.name).as_posix(),
            "baseline_precision": labels[0],
            "candidate_precision": labels[1],
            "baseline_sha256": bundle_hashes["baseline"],
            "candidate_sha256": bundle_hashes["candidate"],
        }
        gate = _apply_gates(report, args)
        serialized = json.dumps(report, indent=2, allow_nan=False) + "\n"
        _write_text_fsync(gen_dir / pointer_target.name, serialized)
        _write_text_fsync(pointer_tmp, serialized)
        # Single atomic commit point: once we enter the pointer switch, never
        # delete gen_dir unless we positively confirm the pointer still points
        # elsewhere (and never delete on BaseException interrupts such as
        # KeyboardInterrupt where the switch may already have succeeded).
        pointer_switch_attempted = True
        os.replace(pointer_tmp, pointer_target)
    except BaseException as exc:
        pointer_tmp.unlink(missing_ok=True)
        if not pointer_switch_attempted or (
            isinstance(exc, Exception)
            and not _pointer_references_run(pointer_target, run_id)
        ):
            shutil.rmtree(gen_dir, ignore_errors=True)
        raise
    _print_summary(report, gate)
    return EXIT_OK if gate["status"] == "passed" else EXIT_GATE


def _legacy_flat_bundle_names(published: PublishedRun) -> frozenset[str]:
    """Return normalized legacy flat ``run --out <dir>`` bundle filenames."""
    labels = set(PRECISION_ALIASES) | {
        published.baseline_precision,
        published.candidate_precision,
    }
    names = {
        os.path.normcase(published.baseline_path.name),
        os.path.normcase(published.candidate_path.name),
    }
    for label in labels:
        names.add(os.path.normcase(f"baseline_{label}.npz"))
        names.add(os.path.normcase(f"candidate_{label}.npz"))
    return frozenset(names)


def _check_stale_legacy_bundle_paths(
    baseline_path: Path, candidate_path: Path
) -> None:
    """Refuse legacy flat ``run`` bundle paths beside a newer pointer-based ``report.json``."""
    published_by_dir: dict[
        Path, tuple[PublishedRun, frozenset[str], frozenset[Path]] | None
    ] = {}
    for raw_path in (baseline_path, candidate_path):
        bundle_path = raw_path.resolve()
        parent = bundle_path.parent
        if parent not in published_by_dir:
            pointer = parent / "report.json"
            if not pointer.is_file():
                published_by_dir[parent] = None
            else:
                try:
                    published = resolve_published_run(pointer)
                except (ContractError, OSError):
                    published_by_dir[parent] = None
                else:
                    published_by_dir[parent] = (
                        published,
                        _legacy_flat_bundle_names(published),
                        frozenset(
                            {
                                published.baseline_path.resolve(),
                                published.candidate_path.resolve(),
                            }
                        ),
                    )
        entry = published_by_dir[parent]
        if entry is None:
            continue
        published, legacy_names, published_paths = entry
        if (
            os.path.normcase(bundle_path.name) in legacy_names
            and bundle_path not in published_paths
        ):
            raise ContractError(
                f"ambiguous upgraded output directory {parent}: {bundle_path.name!r} "
                f"is a legacy flat bundle path beside pointer {published.pointer_path} "
                f"(current run_id={published.run_id!r} lives under "
                f"{published.generation_dir}); migrate to `compare --run {parent}` "
                "for the current published run, or pass explicit paths under "
                "runs/<run_id>/ for historical comparisons"
            )


def _finish(report: dict, args: argparse.Namespace) -> int:
    gate = _apply_gates(report, args)
    out = Path(args.out)
    write_report(report, out / "report.json" if out.suffix != ".json" else out)
    _print_summary(report, gate)
    return EXIT_OK if gate["status"] == "passed" else EXIT_GATE


def cmd_compare(args: argparse.Namespace) -> int:
    bad_mae = _validate_max_prefix_mae(args.max_prefix_mae, "compare")
    if bad_mae is not None:
        return bad_mae
    run_source = getattr(args, "run", None)
    if run_source is not None:
        if args.baseline is not None or args.candidate is not None:
            print(
                "compare: --run cannot be combined with --baseline or --candidate",
                file=sys.stderr,
            )
            return EXIT_CONTRACT
    elif args.baseline is None or args.candidate is None:
        print(
            "compare: provide either --run <dir-or-report.json> or both "
            "--baseline and --candidate",
            file=sys.stderr,
        )
        return EXIT_CONTRACT

    try:
        out_path = Path(args.out)
        report_target = (
            out_path / "report.json" if out_path.suffix != ".json" else out_path
        ).resolve()
        if run_source is not None:
            published = resolve_published_run(run_source)
            protected_inputs = {
                published.pointer_path.resolve(),
                published.report_path.resolve(),
                published.baseline_path.resolve(),
                published.candidate_path.resolve(),
            }
            if report_target in protected_inputs:
                raise ContractError(
                    f"compare --out destination {report_target} would overwrite "
                    f"published run input {published.pointer_path}; pass a separate "
                    "--out directory or filename"
                )
            baseline_path: str | Path = published.baseline_path
            candidate_path: str | Path = published.candidate_path
            baseline_label = args.baseline_precision or published.baseline_precision
            candidate_label = args.candidate_precision or published.candidate_precision
        else:
            published = None
            baseline_path = Path(args.baseline)
            candidate_path = Path(args.candidate)
            if report_target in {baseline_path.resolve(), candidate_path.resolve()}:
                raise ContractError(
                    f"compare --out destination {report_target} would overwrite an "
                    "input bundle; pass a separate --out directory or filename"
                )
            _check_stale_legacy_bundle_paths(baseline_path, candidate_path)
            baseline_label = args.baseline_precision or "bf16"
            candidate_label = args.candidate_precision or "int8_dynamic"
        contract = _contract_from(
            args, baseline=baseline_label, candidate=candidate_label
        )
        baseline = load_bundle(baseline_path)
        candidate = load_bundle(candidate_path)
        if published is not None:
            for side, records in (("baseline", baseline), ("candidate", candidate)):
                for record in records:
                    if record.hashes.get("run_id") != published.run_id:
                        raise ContractError(
                            f"published {side} sample {record.sample_id!r} run_id "
                            f"{record.hashes.get('run_id')!r} disagrees with pointer "
                            f"run_id {published.run_id!r}"
                        )
        report = compare_outputs(baseline, candidate, contract)
    except (
        ContractError,
        ValueError,
        KeyError,
        OSError,
        EOFError,
        zipfile.BadZipFile,
    ) as error:
        print(f"compare: {error}", file=sys.stderr)
        return EXIT_CONTRACT
    report["environment"] = environment_manifest([baseline_path, candidate_path])
    if published is not None:
        report["source_run"] = {
            "run_id": published.run_id,
            "pointer_path": str(published.pointer_path),
            "baseline_path": str(published.baseline_path),
            "candidate_path": str(published.candidate_path),
            "report_path": str(published.report_path),
        }
    return _finish(report, args)


def _payload(observation: dict) -> dict:
    return {
        key: (
            value.item()
            if isinstance(value, np.ndarray)
            and value.ndim == 0
            and value.dtype.kind == "U"
            else value
        )
        for key, value in observation.items()
    }


def _git_head(path: Path) -> str | None:
    if not (path / ".git").exists():
        return None
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=path,
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _cuda_device_index(device: str | None) -> int:
    if not device or not device.startswith("cuda"):
        return 0
    parts = device.split(":", 1)
    if len(parts) == 2 and parts[1].isdigit():
        return int(parts[1])
    return 0


def _runtime_manifest(device: str | None = None) -> dict:
    device_index = _cuda_device_index(device)
    manifest = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": None,
        "cuda_runtime": None,
        "gpu": None,
        "apxinf_py": None,
        "repo_head": _git_head(Path(__file__).resolve().parents[1]),
        "apxinf_submodule_head": _git_head(
            Path(__file__).resolve().parents[1] / "apxinf"
        ),
    }
    try:
        import torch

        manifest["torch"] = torch.__version__
        manifest["cuda_runtime"] = torch.version.cuda
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info(device_index)
            manifest["gpu"] = {
                "device_index": device_index,
                "name": torch.cuda.get_device_name(device_index),
                "compute_capability": list(torch.cuda.get_device_capability(device_index)),
                "memory_free_bytes": int(free),
                "memory_total_bytes": int(total),
            }
    except Exception as error:  # noqa: BLE001 - torch is not required by the engine
        manifest["torch_error"] = repr(error)
    if manifest["gpu"] is None:
        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,compute_cap,memory.total,memory.free,driver_version",
                    "--format=csv,noheader,nounits",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            manifest["gpu"] = {"nvidia_smi": result.stdout.strip()}
        except (OSError, subprocess.CalledProcessError) as error:
            manifest["gpu_error"] = repr(error)
    try:
        import apxinf_py

        package_dir = Path(apxinf_py.__file__).resolve().parent
        extensions = sorted(
            [*package_dir.glob("apxinf_py*.so"), *package_dir.glob("apxinf_py*.pyd")]
        )
        extension = extensions[0] if extensions else None
        try:
            ext_version = importlib.metadata.version("apxinf-py")
        except importlib.metadata.PackageNotFoundError:
            ext_version = getattr(apxinf_py, "__version__", None)
        manifest["apxinf_py"] = {
            "version": ext_version,
            "module": apxinf_py.__file__,
            "extension": str(extension) if extension is not None else None,
            "extension_sha256": sha256_file(extension)
            if extension is not None
            else None,
        }
    except Exception as error:  # noqa: BLE001 - recorded, never guessed
        manifest["apxinf_py_error"] = repr(error)
    return manifest


def _release_gpu_memory() -> None:
    """Release policy references and cached CUDA memory before loading the next precision."""
    gc.collect()
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        cuda = getattr(torch_mod, "cuda", None)
        is_available = getattr(cuda, "is_available", None)
        empty_cache = getattr(cuda, "empty_cache", None)
        if callable(is_available) and callable(empty_cache) and is_available():
            empty_cache()


def _file_audit_entry(path: str | Path, *, source: str) -> dict:
    candidate = Path(path)
    if candidate.is_file():
        return {
            "source": source,
            "path": str(candidate.resolve()),
            "bytes": candidate.stat().st_size,
            "sha256": sha256_file(candidate),
        }
    return {
        "source": source,
        "path": str(path),
        "bytes": None,
        "sha256": None,
    }


def _resolve_role_assets(
    *,
    model_dir: str | Path,
    checkpoint: str | Path | None,
    device: str,
    report_label: str,
    explicit_calibration: str | None,
    explicit_tactics: str | None,
    policy_metadata: Mapping[str, object],
) -> dict:
    """Record the calibration and tactics files actually resolved for one precision."""
    model_root = Path(model_dir)
    ckpt_root = (
        Path(checkpoint).parent
        if checkpoint is not None and Path(checkpoint).is_file()
        else model_root
    )

    calibration_asset: dict | None = None
    meta_cal = policy_metadata.get("calibration")
    if isinstance(meta_cal, (str, Path)) and str(meta_cal):
        calibration_asset = _file_audit_entry(meta_cal, source="policy_metadata")
    elif explicit_calibration is not None:
        calibration_asset = _file_audit_entry(explicit_calibration, source="explicit")
    elif report_label == "fp8_static":
        for candidate in (
            ckpt_root / "calibration.json",
            model_root / "calibration.json",
        ):
            if candidate.is_file():
                calibration_asset = _file_audit_entry(
                    candidate, source="checkpoint_dir"
                )
                break

    tactics_asset: dict | None = None
    meta_tactics = policy_metadata.get("tactics")
    if isinstance(meta_tactics, (str, Path)) and str(meta_tactics):
        tactics_asset = _file_audit_entry(meta_tactics, source="policy_metadata")
    elif explicit_tactics is not None:
        tactics_asset = _file_audit_entry(explicit_tactics, source="explicit")
    elif (model_root / "tactics.json").is_file():
        tactics_asset = _file_audit_entry(
            model_root / "tactics.json", source="checkpoint_dir"
        )
    else:
        try:
            from apxinf_robo.engine import resolve_tactics

            resolved = resolve_tactics(
                device,
                report_label,
                model_dir=model_root,
                allow_missing=True,
            )
            if resolved is not None:
                tactics_asset = _file_audit_entry(resolved, source="default_device")
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            tactics_asset = {
                "source": "unresolved",
                "path": None,
                "bytes": None,
                "sha256": None,
                "error": repr(exc),
            }

    return {
        "precision": report_label,
        "calibration": calibration_asset,
        "tactics": tactics_asset,
    }


def _run_precision_pass(
    *,
    loader,
    args: argparse.Namespace,
    convention,
    contract: ComparisonContract,
    samples: Sequence[_pc.PairedSample],
    label: str,
    engine_label: str,
    tokenizer: str,
    norm_stats_arg: str | None,
    checkpoint: str,
    run_id: str,
) -> tuple[int, list[SampleRecord] | None, dict | None]:
    """Load one precision in an isolated frame, infer every sample, then release it."""
    policy = None
    try:
        try:
            policy = loader(
                args.model_dir,
                precision=engine_label,
                model_type=args.model_type,
                device=args.device,
                action_dim=contract.valid_action_dim,
                image_keys=convention.image_keys,
                state_key=convention.state_key,
                prompt_key=convention.prompt_key,
                tokenizer_path=tokenizer,
                norm_stats=norm_stats_arg,
                norm_key=args.norm_key,
                checkpoint=checkpoint,
                calibration=args.calibration,
                tactics=args.tactics,
                action_horizon=contract.horizon,
                num_views=args.num_views,
                num_flow_steps=args.num_flow_steps,
                flow_start_time=args.flow_start_time,
                discrete_state=False,
                seed=args.seed,
            )
        except Exception as error:  # noqa: BLE001
            print(f"run: cannot load {label}: {error}", file=sys.stderr)
            return EXIT_INFER, None, None

        metadata = dict(getattr(policy, "metadata", {}))
        records: list[SampleRecord] = []
        try:
            validate_policy_metadata(
                metadata,
                report_label=label,
                contract=contract,
            )
            for sample in samples:
                supplied = sample.noise.copy()
                result = policy.infer(_payload(sample.observation), noise=supplied)
                arrays = arrays_from_result(result, contract)
                noise_echo = verify_noise_echo(result, supplied)
                records.append(
                    SampleRecord(
                        sample_id=sample.sample_id,
                        precision=label,
                        arrays=arrays,
                        hashes={
                            "observation": sample.observation_sha256,
                            "noise": sample.noise_sha256,
                            "noise_echo": noise_echo,
                            "run_id": run_id,
                        },
                        executed_steps=sample.executed_steps,
                    )
                )
        except ContractError as error:
            print(
                f"run: contract validation failed at {label}: {error}",
                file=sys.stderr,
            )
            return EXIT_CONTRACT, None, None
        except Exception as error:  # noqa: BLE001
            print(f"run: inference failed at {label}: {error}", file=sys.stderr)
            return EXIT_INFER, None, None

        role_assets = _resolve_role_assets(
            model_dir=args.model_dir,
            checkpoint=checkpoint,
            device=args.device,
            report_label=label,
            explicit_calibration=args.calibration,
            explicit_tactics=args.tactics,
            policy_metadata=metadata,
        )
        return EXIT_OK, records, role_assets
    finally:
        if policy is not None:
            close = getattr(policy, "close", None)
            if callable(close):
                close()
            del close
        del policy


def cmd_run(args: argparse.Namespace) -> int:
    if args.model_type != "pi05":
        print(
            f"run: unsupported --model-type {args.model_type!r}; paired v1 supports 'pi05' only",
            file=sys.stderr,
        )
        return EXIT_CONTRACT
    labels = [piece.strip() for piece in args.precisions.split(",") if piece.strip()]
    if len(labels) != 2:
        print("run: --precisions needs exactly two labels", file=sys.stderr)
        return EXIT_CONTRACT
    try:
        engine_labels = [engine_precision(label) for label in labels]
    except ContractError as error:
        print(f"run: {error}", file=sys.stderr)
        return EXIT_CONTRACT
    if labels[0] == labels[1] and args.repeatability_max_abs is None:
        print(
            "run: same-precision repeatability requires a predeclared "
            "--repeatability-max-abs",
            file=sys.stderr,
        )
        return EXIT_CONTRACT
    if labels[0] != labels[1] and args.repeatability_max_abs is not None:
        print(
            "run: --repeatability-max-abs applies only to same-precision runs "
            "(for example --precisions bf16,bf16)",
            file=sys.stderr,
        )
        return EXIT_CONTRACT
    if args.repeatability_max_abs is not None and (
        not math.isfinite(args.repeatability_max_abs) or args.repeatability_max_abs < 0
    ):
        print(
            "run: --repeatability-max-abs must be a finite non-negative number",
            file=sys.stderr,
        )
        return EXIT_CONTRACT
    bad_mae = _validate_max_prefix_mae(args.max_prefix_mae, "run")
    if bad_mae is not None:
        return bad_mae
    if args.flow_start_time is not None and (
        not math.isfinite(args.flow_start_time)
        or args.flow_start_time <= 0.0
        or args.flow_start_time > 1.0
    ):
        print(
            "run: --flow-start-time must be finite and in (0, 1]",
            file=sys.stderr,
        )
        return EXIT_CONTRACT

    try:
        contract = _contract_from(args, baseline=labels[0], candidate=labels[1])
    except ContractError as error:
        print(f"run: invalid contract: {error}", file=sys.stderr)
        return EXIT_CONTRACT
    sample_ids = [
        piece.strip() for piece in args.sample_ids.split(",") if piece.strip()
    ]
    try:
        from apxinf_robo.cli.eval_libero import (
            libero_convention,
            load_pi05_libero_policy,
        )

        convention = libero_convention()
        if args.num_views != len(convention.image_keys):
            raise ContractError(
                f"LIBERO v1 requires --num-views {len(convention.image_keys)}, "
                f"got {args.num_views}"
            )
        samples = load_paired_samples(
            args.observations,
            args.noise,
            sample_ids,
            image_keys=convention.image_keys,
            state_key=convention.state_key,
            prompt_key=convention.prompt_key,
            state_dim=args.state_dim,
            horizon=contract.horizon,
            model_action_dim=contract.full_action_dim,
            executed_prefix=contract.executed_prefix,
        )
        assets = checkpoint_manifest(
            args.model_dir,
            checkpoint=args.checkpoint,
            tokenizer_path=args.tokenizer,
            norm_stats=args.norm_stats,
            norm_key=args.norm_key,
            discrete_state=False,
            horizon=contract.horizon,
            model_action_dim=contract.full_action_dim,
            valid_action_dim=contract.valid_action_dim,
        )
    except Exception as error:  # noqa: BLE001 - preflight is a contract failure
        print(f"run: preflight failed: {error}", file=sys.stderr)
        return EXIT_CONTRACT

    tokenizer = assets["files"]["tokenizer"]["path"]
    norm_stats_arg = assets.get("norm_stats_path")
    checkpoint = assets["files"]["checkpoint"]["path"]
    run_id = uuid.uuid4().hex
    loaded_records: list[list[SampleRecord]] = []
    resolved_assets: dict[str, dict] = {}
    try:
        for role, label, engine_label in zip(
            ("baseline", "candidate"), labels, engine_labels
        ):
            exit_code, records, role_assets = _run_precision_pass(
                loader=load_pi05_libero_policy,
                args=args,
                convention=convention,
                contract=contract,
                samples=samples,
                label=label,
                engine_label=engine_label,
                tokenizer=tokenizer,
                norm_stats_arg=norm_stats_arg,
                checkpoint=checkpoint,
                run_id=run_id,
            )
            _release_gpu_memory()
            if exit_code != EXIT_OK or records is None or role_assets is None:
                return exit_code
            loaded_records.append(records)
            resolved_assets[role] = role_assets
    except Exception as error:  # noqa: BLE001 - bundle/report plumbing failure
        print(f"run: paired execution failed: {error}", file=sys.stderr)
        return EXIT_INFER

    try:
        report = compare_outputs(loaded_records[0], loaded_records[1], contract)
        if labels[0] == labels[1]:
            report["repeatability"] = repeatability_block(
                loaded_records[0], loaded_records[1], contract
            )
    except ContractError as error:
        print(f"run: comparison contract failed: {error}", file=sys.stderr)
        return EXIT_CONTRACT

    shortened_chunks = [
        {
            "sample_id": sample.sample_id,
            "executed_steps": sample.executed_steps,
            "executed_prefix": contract.executed_prefix,
        }
        for sample in samples
        if sample.executed_steps is not None
        and sample.executed_steps < contract.executed_prefix
    ]
    report["pairing"] = {
        "schema": "pi05_real_checkpoint_pairing_v1",
        "run_id": run_id,
        "sample_ids": sample_ids,
        "samples": [
            {
                "sample_id": sample.sample_id,
                "observation_path": str(sample.path.resolve()),
                "observation_sha256": sample.observation_sha256,
                "noise_sha256": sample.noise_sha256,
                "noise_shape": list(sample.noise.shape),
                "noise_dtype": str(sample.noise.dtype),
                "executed_steps": sample.executed_steps,
                "replan_steps": sample.replan_steps,
            }
            for sample in samples
        ],
        "shortened_chunks": shortened_chunks,
        "report_precisions": labels,
        "engine_precisions": engine_labels,
        "checkpoint": assets,
        "resolved_assets": resolved_assets,
        "policy_options": {
            "model_type": args.model_type,
            "device": args.device,
            "action_dim": contract.valid_action_dim,
            "state_dim": args.state_dim,
            "image_keys": list(convention.image_keys),
            "state_key": convention.state_key,
            "prompt_key": convention.prompt_key,
            "tokenizer_path": tokenizer,
            "norm_stats": norm_stats_arg,
            "norm_key": args.norm_key,
            "checkpoint": checkpoint,
            "calibration": args.calibration,
            "tactics": args.tactics,
            "action_horizon": contract.horizon,
            "num_views": args.num_views,
            "num_flow_steps": args.num_flow_steps,
            "flow_start_time": args.flow_start_time,
            "seed": args.seed,
            "discrete_state": False,
        },
        "environment": _runtime_manifest(args.device),
    }

    try:
        return _publish_generation(
            report=report,
            args=args,
            labels=labels,
            loaded_records=loaded_records,
            run_id=run_id,
        )
    except Exception as error:  # noqa: BLE001 - bundle/report publication failure
        print(f"run: failed to publish paired outputs: {error}", file=sys.stderr)
        return EXIT_INFER


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    precision_choices = ", ".join(sorted(PRECISION_ALIASES))

    def common(p: argparse.ArgumentParser, *, out_help: str) -> None:
        p.add_argument("--out", required=True, help=out_help)
        p.add_argument(
            "--horizon",
            type=int,
            default=50,
            help="action chunk length H to validate and compare (default: 50)",
        )
        p.add_argument(
            "--executed-prefix",
            type=int,
            default=5,
            help="number of leading actions R executed per replan (default: 5)",
        )
        p.add_argument(
            "--full-action-dim",
            type=int,
            default=32,
            help="padded model action width in normalized_model domain (default: 32)",
        )
        p.add_argument(
            "--valid-action-dim",
            type=int,
            default=7,
            help="unpadded deployable action width in policy_actions domain (default: 7)",
        )
        p.add_argument(
            "--gripper-dim",
            type=int,
            default=6,
            help="0-based action index checked for gripper sign flips (default: 6)",
        )
        p.add_argument(
            "--gripper-domain",
            default="policy_actions",
            choices=DOMAINS,
            help="action domain used for gripper sign-flip tracking (default: policy_actions)",
        )
        p.add_argument(
            "--max-prefix-mae",
            type=float,
            default=None,
            help="fail gate (exit 3) if executed_prefix MAE exceeds this finite non-negative threshold",
        )
        p.add_argument(
            "--fail-on-gripper-flip",
            action="store_true",
            help="fail gate (exit 3) on any executed_prefix gripper sign disagreement",
        )
        p.add_argument(
            "--gate-domain",
            default=None,
            choices=DOMAINS,
            help="action domain evaluated by --max-prefix-mae (default: report metric_domain)",
        )

    compare = sub.add_parser("compare", help="compare two exported .npz bundles or a published run")
    compare.add_argument(
        "--run",
        default=None,
        help="path to a published run directory or report.json pointer from `run` (resolved once)",
    )
    compare.add_argument(
        "--baseline",
        default=None,
        help="path to baseline .npz action bundle (required unless --run is passed)",
    )
    compare.add_argument(
        "--candidate",
        default=None,
        help="path to candidate .npz action bundle (required unless --run is passed)",
    )
    compare.add_argument(
        "--baseline-precision",
        default=None,
        help="precision label recorded in baseline bundle (default: pointer value for --run, else bf16)",
    )
    compare.add_argument(
        "--candidate-precision",
        default=None,
        help="precision label recorded in candidate bundle (default: pointer value for --run, else int8_dynamic)",
    )
    common(
        compare,
        out_help="output directory (writes report.json) or explicit .json report path",
    )
    compare.set_defaults(handler=cmd_compare)

    run = sub.add_parser("run", help="strict real-checkpoint paired inference")
    run.add_argument(
        "--model-dir", required=True, help="checkpoint directory containing weights and config"
    )
    run.add_argument(
        "--model-type",
        default="pi05",
        help="model type for paired inference (v1 supports 'pi05', default: pi05)",
    )
    run.add_argument(
        "--device", default="cuda:0", help="CUDA device for policy loading (default: cuda:0)"
    )
    run.add_argument(
        "--checkpoint",
        default=None,
        help="explicit weights file path (default: <model-dir>/model.safetensors)",
    )
    run.add_argument(
        "--calibration", default=None, help="optional FP8 calibration JSON path"
    )
    run.add_argument(
        "--tactics", default=None, help="optional engine kernel tactics file path"
    )
    run.add_argument(
        "--observations",
        required=True,
        help="directory containing <sample_id>.npz observations from capture-libero or eval-libero --dump-observations",
    )
    run.add_argument(
        "--sample-ids",
        required=True,
        help="comma-separated list of explicit sample ids to evaluate (no duplicates)",
    )
    run.add_argument(
        "--noise",
        required=True,
        help="saved .npz noise bank produced by eval-libero --dump-noise-bank",
    )
    run.add_argument(
        "--tokenizer",
        default=None,
        help="optional tokenizer file override (default: resolved from --model-dir)",
    )
    run.add_argument(
        "--norm-stats",
        default=None,
        help="optional OpenPI norm_stats.json override (omit to use checkpoint/LeRobot normalization)",
    )
    run.add_argument(
        "--norm-key",
        default="actions",
        help="action normalization entry key in norm_stats.json (default: actions)",
    )
    run.add_argument(
        "--precisions",
        default="bf16,int8_dynamic",
        help=f"two comma-separated report precision labels from {{{precision_choices}}} (mapped to bf16/int8/fp8; discrete_state is locked to False)",
    )
    run.add_argument(
        "--state-dim",
        type=int,
        default=7,
        help="expected observation/state vector length (default: 7)",
    )
    run.add_argument(
        "--num-views",
        type=int,
        default=2,
        help="number of camera views loaded by PI0.5 (default: 2)",
    )
    run.add_argument(
        "--num-flow-steps",
        type=int,
        default=None,
        help="optional override for flow-matching inference step count",
    )
    run.add_argument(
        "--flow-start-time",
        type=float,
        default=None,
        help="optional override for reverse-flow start time",
    )
    run.add_argument(
        "--seed",
        type=int,
        default=0,
        help="seed passed to policy initialization (default: 0)",
    )
    run.add_argument(
        "--repeatability-max-abs",
        type=float,
        default=None,
        help="required predeclared max-abs error threshold for same-precision repeatability (e.g. bf16,bf16)",
    )
    common(
        run,
        out_help="output directory (writes report.json and per-precision .npz bundles) or explicit .json report path",
    )
    run.set_defaults(handler=cmd_run)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
