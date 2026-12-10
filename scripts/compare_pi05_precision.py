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
import importlib.metadata
import json
import math
import platform
import subprocess
import sys
import zipfile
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
ComparisonContract = _pc.ComparisonContract
ContractError = _pc.ContractError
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


def _finish(report: dict, args: argparse.Namespace) -> int:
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
    out = Path(args.out)
    write_report(report, out / "report.json" if out.suffix != ".json" else out)
    prefix = report["domains"].get(report["metric_domain"]) or {}
    mae = prefix.get("slices", {}).get("executed_prefix", {}).get("mae")
    gripper = (report.get("gripper") or {}).get("slices", {}).get("executed_prefix", {})
    print(
        json.dumps(
            {
                "status": report["status"],
                "metric_domain": report["metric_domain"],
                "prefix_mae": mae,
                "gripper_disagreement_rate": gripper.get("disagreement_rate"),
                "gate": gate,
            },
            sort_keys=True,
        )
    )
    return EXIT_OK if gate["status"] == "passed" else EXIT_GATE


def cmd_compare(args: argparse.Namespace) -> int:
    bad_mae = _validate_max_prefix_mae(args.max_prefix_mae, "compare")
    if bad_mae is not None:
        return bad_mae
    try:
        contract = _contract_from(args)
        baseline = load_bundle(args.baseline)
        candidate = load_bundle(args.candidate)
        report = compare_outputs(baseline, candidate, contract)
    except (ContractError, ValueError, KeyError, OSError, zipfile.BadZipFile) as error:
        print(f"compare: {error}", file=sys.stderr)
        return EXIT_CONTRACT
    report["environment"] = environment_manifest([args.baseline, args.candidate])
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
        )
        assets = checkpoint_manifest(
            args.model_dir,
            checkpoint=args.checkpoint,
            tokenizer_path=args.tokenizer,
            norm_stats=args.norm_stats,
            norm_key=args.norm_key,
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
    out = Path(args.out)
    bundle_dir = out.parent if out.suffix == ".json" else out
    bundles: list[Path] = []
    loaded_records: list[list[SampleRecord]] = []
    try:
        for role, label, engine_label in zip(
            ("baseline", "candidate"), labels, engine_labels
        ):
            try:
                policy = load_pi05_libero_policy(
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
                return EXIT_INFER
            records = []
            try:
                validate_policy_metadata(
                    dict(getattr(policy, "metadata", {})),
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
                            },
                        )
                    )
            except ContractError as error:
                print(
                    f"run: contract validation failed at {label}: {error}",
                    file=sys.stderr,
                )
                return EXIT_CONTRACT
            except Exception as error:  # noqa: BLE001
                print(f"run: inference failed at {label}: {error}", file=sys.stderr)
                return EXIT_INFER
            finally:
                close = getattr(policy, "close", None)
                if callable(close):
                    close()
            bundle = bundle_dir / f"{role}_{label}.npz"
            save_bundle(bundle, records)
            bundles.append(bundle)
            loaded_records.append(records)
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
    report["pairing"] = {
        "schema": "pi05_real_checkpoint_pairing_v1",
        "sample_ids": sample_ids,
        "samples": [
            {
                "sample_id": sample.sample_id,
                "observation_path": str(sample.path.resolve()),
                "observation_sha256": sample.observation_sha256,
                "noise_sha256": sample.noise_sha256,
                "noise_shape": list(sample.noise.shape),
                "noise_dtype": str(sample.noise.dtype),
            }
            for sample in samples
        ],
        "report_precisions": labels,
        "engine_precisions": engine_labels,
        "checkpoint": assets,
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
    report["environment"] = environment_manifest(bundles)
    return _finish(report, args)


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

    compare = sub.add_parser("compare", help="compare two exported .npz bundles")
    compare.add_argument(
        "--baseline", required=True, help="path to baseline .npz action bundle"
    )
    compare.add_argument(
        "--candidate", required=True, help="path to candidate .npz action bundle"
    )
    compare.add_argument(
        "--baseline-precision",
        default="bf16",
        help="precision label recorded in baseline bundle (default: bf16)",
    )
    compare.add_argument(
        "--candidate-precision",
        default="int8_dynamic",
        help="precision label recorded in candidate bundle (default: int8_dynamic)",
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
