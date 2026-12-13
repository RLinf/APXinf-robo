"""Backend-agnostic fixed-input action comparison for APXinf-robo.

Two aligned bundles -- same observations, same saved noise -- are compared
action-domain by action-domain, then by horizon slice. Comparison, gate, and
bundle helpers never import torch, lerobot, or apxinf, so offline comparisons
run on a CPU-only checkout and apply to any pair of backends
(``bf16``/``int8_dynamic``, ``bf16``/``fp8_static``, ``bf16``/``w4a16``, ...).
Only :func:`checkpoint_manifest` lazily loads ``apxinf.checkpoints`` when
performing real-checkpoint preflight.

Report axes
-----------
* action **domains** are the outer axis and come from the model, not from the clock:
  ``normalized_model`` ``[H, 32]`` (``valid_action_dim`` values followed by padding),
  ``policy_actions`` ``[H, 7]`` and ``env_step_actions`` ``[H, 7]``. A domain the
  bundles do not carry is reported as ``null``.
* horizon **slices** are the inner axis: ``executed_prefix`` ``[0, R)``,
  ``unused_suffix`` ``[R, H)`` and ``full_horizon`` ``[0, H)``.

Sign classes are neutral -- ``neg`` / ``zero`` / ``pos`` -- because gripper polarity is
a property of the controller, not of this comparison.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import zipfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA_VERSION = "pi05_cross_precision_v1"
PUBLISHED_RUN_SCHEMA = "pi05_published_run_v1"

#: Action domains, outer axis of every report.
DOMAINS: tuple[str, ...] = ("normalized_model", "policy_actions", "env_step_actions")

#: Horizon slices, inner axis of every report.
SLICES: tuple[str, ...] = ("executed_prefix", "unused_suffix", "full_horizon")

#: Neutral sign classes. ``-0.0`` and ``+0.0`` both land in ``zero``.
SIGN_LABELS: tuple[str, ...] = ("neg", "zero", "pos")


PRECISION_ALIASES: dict[str, str] = {
    "bf16": "bf16",
    "int8_dynamic": "int8",
    "fp8_static": "fp8",
}


def engine_precision(label: str) -> str:
    """Map a report label to the public precision accepted by load_policy."""
    try:
        return PRECISION_ALIASES[label]
    except KeyError as exc:
        raise ContractError(
            f"unsupported precision label {label!r}; expected one of "
            f"{sorted(PRECISION_ALIASES)}"
        ) from exc


@dataclass(frozen=True)
class PublishedRun:
    """One atomically published paired run resolved from a single pointer read."""

    run_id: str
    pointer_path: Path
    generation_dir: Path
    baseline_path: Path
    candidate_path: Path
    report_path: Path
    baseline_precision: str
    candidate_precision: str
    report: Mapping[str, Any]


def resolve_published_run(path: str | Path) -> PublishedRun:
    """Resolve one complete published run from a single pointer read.

    ``path`` may be either an output directory (containing ``report.json``) or
    an explicit pointer JSON file produced by ``compare_pi05_precision.py run``.
    Validates that the archived report and both bundles exist, match their
    recorded SHA-256 digests, and belong to the same ``run_id``.
    """
    target = Path(path)
    pointer = target / "report.json" if target.is_dir() else target
    if not pointer.is_file():
        raise ContractError(f"published run pointer not found: {pointer}")
    try:
        raw_bytes = pointer.read_bytes()
        document = json.loads(raw_bytes.decode("utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise ContractError(
            f"cannot read published run pointer {pointer}: {exc}"
        ) from exc
    if not isinstance(document, dict):
        raise ContractError(f"published run pointer {pointer} must be a JSON object")
    published = document.get("published_run")
    if not isinstance(published, Mapping):
        raise ContractError(
            f"published run pointer {pointer} is missing 'published_run' metadata"
        )
    if published.get("schema") != PUBLISHED_RUN_SCHEMA:
        raise ContractError(
            f"published run pointer {pointer} has schema {published.get('schema')!r}, "
            f"expected {PUBLISHED_RUN_SCHEMA!r}"
        )
    run_id = published.get("run_id")
    if not isinstance(run_id, str) or not run_id:
        raise ContractError(f"published run pointer {pointer} has invalid run_id {run_id!r}")

    base_dir = pointer.parent.resolve()

    def _resolve_rel(field: str) -> Path:
        raw = published.get(field)
        if not isinstance(raw, str) or not raw:
            raise ContractError(
                f"published run pointer {pointer} is missing {field!r}"
            )
        rel = Path(raw)
        resolved = (rel if rel.is_absolute() else (base_dir / rel)).resolve()
        if not resolved.is_relative_to(base_dir):
            raise ContractError(
                f"published run {field!r} path {raw!r} escapes {base_dir}"
            )
        return resolved

    generation_dir = _resolve_rel("generation_dir")
    baseline_path = _resolve_rel("baseline")
    candidate_path = _resolve_rel("candidate")
    report_path = _resolve_rel("report")

    for label, artifact, sha_field in (
        ("baseline bundle", baseline_path, "baseline_sha256"),
        ("candidate bundle", candidate_path, "candidate_sha256"),
    ):
        if not artifact.is_file():
            raise ContractError(f"published {label} not found: {artifact}")
        expected_sha = published.get(sha_field)
        if not isinstance(expected_sha, str) or not expected_sha:
            raise ContractError(
                f"published run pointer {pointer} is missing {sha_field!r}"
            )
        actual_sha = sha256_file(artifact)
        if actual_sha != expected_sha:
            raise ContractError(
                f"published {label} {artifact} sha256 {actual_sha} disagrees with "
                f"pointer {expected_sha}"
            )

    if not report_path.is_file():
        raise ContractError(f"published archived report not found: {report_path}")
    if report_path.read_bytes() != raw_bytes:
        raise ContractError(
            f"published pointer {pointer} disagrees with archived report {report_path}"
        )

    baseline_precision = published.get("baseline_precision")
    candidate_precision = published.get("candidate_precision")
    if not isinstance(baseline_precision, str) or not baseline_precision:
        raise ContractError(
            f"published run pointer {pointer} has invalid baseline_precision "
            f"{baseline_precision!r}"
        )
    if not isinstance(candidate_precision, str) or not candidate_precision:
        raise ContractError(
            f"published run pointer {pointer} has invalid candidate_precision "
            f"{candidate_precision!r}"
        )

    return PublishedRun(
        run_id=run_id,
        pointer_path=pointer.resolve(),
        generation_dir=generation_dir,
        baseline_path=baseline_path,
        candidate_path=candidate_path,
        report_path=report_path,
        baseline_precision=baseline_precision,
        candidate_precision=candidate_precision,
        report=document,
    )


@dataclass(frozen=True)
class PairedSample:
    """One explicitly selected observation and its one-and-only saved noise."""

    sample_id: str
    path: Path
    observation: Mapping[str, Any]
    noise: np.ndarray
    observation_sha256: str
    noise_sha256: str
    executed_steps: int | None = None
    replan_steps: int | None = None


def validate_noise(
    noise: np.ndarray,
    *,
    horizon: int,
    model_action_dim: int,
) -> np.ndarray:
    """Validate the exact latent contract and return a contiguous float32 view."""
    array = np.asarray(noise)
    expected = (int(horizon), int(model_action_dim))
    if array.shape != expected:
        raise ContractError(f"noise shape {array.shape}, expected {expected}")
    if array.dtype != np.dtype(np.float32):
        raise ContractError(f"noise dtype {array.dtype}, expected float32")
    if not np.isfinite(array).all():
        raise ContractError("noise contains NaN or Inf")
    return np.ascontiguousarray(array)


def _open_npz(path: Path, *, label: str) -> np.lib.npyio.NpzFile:
    if not path.is_file():
        raise ContractError(f"{label} file not found: {path}")
    try:
        loaded = np.load(path, allow_pickle=False)
    except (OSError, ValueError, EOFError, zipfile.BadZipFile) as exc:
        raise ContractError(f"cannot read {label} archive {path}: {exc}") from exc
    if not isinstance(loaded, np.lib.npyio.NpzFile):
        raise ContractError(f"{label} {path} must be an .npz archive, not a single array")
    return loaded


def _load_capture_manifest(manifest_path: Path) -> dict[str, dict[str, Any]]:
    """Parse ``manifest.jsonl`` written by ``eval-libero --dump-observations``."""
    entries: dict[str, dict[str, Any]] = {}
    try:
        lines = manifest_path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ContractError(f"cannot read capture manifest {manifest_path}: {exc}") from exc
    for line_no, raw in enumerate(lines, 1):
        if not raw.strip():
            continue
        try:
            item = json.loads(raw)
        except ValueError as exc:
            raise ContractError(
                f"invalid JSON in capture manifest {manifest_path} line {line_no}: {exc}"
            ) from exc
        if not isinstance(item, dict):
            raise ContractError(
                f"capture manifest {manifest_path} line {line_no} must be a JSON object"
            )
        sample_id = item.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id:
            raise ContractError(
                f"capture manifest {manifest_path} line {line_no} has invalid sample_id {sample_id!r}"
            )
        previous = entries.get(sample_id)
        if previous is not None and previous != item:
            raise ContractError(
                f"capture manifest {manifest_path} has conflicting entries for {sample_id!r}"
            )
        entries[sample_id] = item
    return entries


def _validate_positive_int_field(
    value: Any, *, field_name: str, context: str
) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ContractError(
            f"{context} field {field_name!r} must be a positive integer, got {value!r}"
        )
    return value


def _optional_int(
    mapping: Mapping[str, Any], keys: Sequence[str], default: int, field_name: str
) -> int:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            value = mapping[key]
            if isinstance(value, bool) or not isinstance(value, int):
                raise ContractError(
                    f"checkpoint config field {field_name} ({key!r}) must be an integer, "
                    f"got {value!r}"
                )
            return value
    return default


def load_paired_samples(
    observation_dir: str | Path,
    noise_path: str | Path,
    sample_ids: Sequence[str],
    *,
    image_keys: Sequence[str],
    state_key: str,
    prompt_key: str,
    state_dim: int,
    horizon: int,
    model_action_dim: int,
    executed_prefix: int | None = None,
) -> list[PairedSample]:
    """Load explicit sample ids; never choose, broadcast, or regenerate noise."""
    names = list(sample_ids)
    if not names:
        raise ContractError("at least one --sample-ids entry is required")
    if len(names) != len(set(names)):
        raise ContractError("--sample-ids contains duplicates")
    for name in names:
        if not name or Path(name).name != name or name in {".", ".."}:
            raise ContractError(f"unsafe sample id {name!r}")

    if len(image_keys) != 2:
        raise ContractError("LIBERO v1 requires exactly two image keys")

    root = Path(observation_dir)
    bank_path = Path(noise_path)
    manifest_path = root / "manifest.jsonl"
    manifest_entries = (
        _load_capture_manifest(manifest_path) if manifest_path.is_file() else None
    )
    selected_keys: list[str] = []
    samples: list[PairedSample] = []
    with _open_npz(bank_path, label="noise bank") as bank:
        bank_files = set(bank.files)
        mapping: dict[str, str] = {}
        if "__meta_json__" in bank_files:
            try:
                document = json.loads(str(bank["__meta_json__"]))
                if isinstance(document, list):
                    entries = document
                elif isinstance(document, dict):
                    entries = [
                        {"sample_id": key, "key": value}
                        for key, value in document.items()
                    ]
                else:
                    raise TypeError("noise bank __meta_json__ must be a list or dict")
                for item in entries:
                    if not isinstance(item, dict) or "sample_id" not in item or "key" not in item:
                        raise TypeError("each __meta_json__ entry needs sample_id and key")
                    sample_id = str(item["sample_id"])
                    key = str(item["key"])
                    if sample_id in mapping:
                        raise ContractError(
                            f"noise bank repeats sample_id {sample_id!r}"
                        )
                    mapping[sample_id] = key
            except ContractError:
                raise
            except (ValueError, TypeError, KeyError) as exc:
                raise ContractError(
                    f"invalid __meta_json__ in noise bank {bank_path}: {exc}"
                ) from exc

        for name in names:
            key = name if name in bank_files else mapping.get(name)
            if key is None or key not in bank_files:
                raise ContractError(f"noise bank has no entry for sample_id {name!r}")
            if key in selected_keys:
                raise ContractError(
                    f"noise key {key!r} is reused by multiple sample ids"
                )
            selected_keys.append(key)
            try:
                raw_noise = np.array(bank[key])
            except (OSError, ValueError, EOFError, zipfile.BadZipFile) as exc:
                raise ContractError(
                    f"cannot read noise entry {key!r} from {bank_path}: {exc}"
                ) from exc
            noise = validate_noise(
                raw_noise, horizon=horizon, model_action_dim=model_action_dim
            )
            observation_path = root / f"{name}.npz"
            if not observation_path.is_file():
                raise ContractError(f"missing observation file {observation_path}")
            with _open_npz(observation_path, label=f"observation {name!r}") as data:
                try:
                    observation = {k: np.array(data[k]) for k in data.files}
                except (OSError, ValueError, EOFError, zipfile.BadZipFile) as exc:
                    raise ContractError(
                        f"cannot read observation {name!r} array data: {exc}"
                    ) from exc
            required = [*image_keys, state_key, prompt_key]
            missing = [k for k in required if k not in observation]
            if missing:
                raise ContractError(
                    f"observation {name!r} is missing LIBERO fields {missing}; "
                    f"expected {required}"
                )
            for image_key in image_keys:
                image = observation[image_key]
                if (
                    image.dtype != np.uint8
                    or image.ndim != 3
                    or image.shape[0] <= 0
                    or image.shape[1] <= 0
                    or image.shape[-1] != 3
                ):
                    raise ContractError(
                        f"observation {name!r} field {image_key!r} must be non-empty uint8 HWC3, "
                        f"got {image.dtype} {image.shape}"
                    )
            state = observation[state_key]
            if state.shape != (int(state_dim),) or state.dtype.kind != "f":
                raise ContractError(
                    f"observation {name!r} state must be float [{state_dim}], "
                    f"got {state.dtype} {state.shape}"
                )
            if not np.isfinite(state).all():
                raise ContractError(f"observation {name!r} state contains NaN or Inf")
            prompt = observation[prompt_key]
            if prompt.shape != () or not isinstance(prompt.item(), str):
                raise ContractError(
                    f"observation {name!r} prompt must be a scalar string"
                )
            obs_sha256 = sha256_file(observation_path)
            noise_sha256 = sha256_array(noise)
            executed_steps: int | None = None
            replan_steps: int | None = None
            if manifest_entries is not None:
                entry = manifest_entries.get(name)
                if entry is None:
                    raise ContractError(
                        f"sample_id {name!r} is missing from capture manifest {manifest_path}"
                    )
                recorded_path = entry.get("path")
                if recorded_path is not None and str(recorded_path) != observation_path.name:
                    raise ContractError(
                        f"capture manifest {manifest_path} maps {name!r} to {recorded_path!r}, "
                        f"expected {observation_path.name!r}"
                    )
                recorded_obs_sha = entry.get("sha256")
                if not isinstance(recorded_obs_sha, str) or recorded_obs_sha != obs_sha256:
                    raise ContractError(
                        f"observation {name!r} sha256 {obs_sha256} disagrees with capture "
                        f"manifest {manifest_path} ({recorded_obs_sha!r})"
                    )
                recorded_noise_sha = entry.get("noise_sha256")
                if recorded_noise_sha is not None and (
                    not isinstance(recorded_noise_sha, str)
                    or recorded_noise_sha != noise_sha256
                ):
                    raise ContractError(
                        f"noise for {name!r} sha256 {noise_sha256} disagrees with capture "
                        f"manifest {manifest_path} ({recorded_noise_sha!r})"
                    )
                if entry.get("replan_steps") is not None:
                    replan_steps = _validate_positive_int_field(
                        entry["replan_steps"],
                        field_name="replan_steps",
                        context=f"capture manifest sample {name!r}",
                    )
                if entry.get("executed_steps") is not None:
                    executed_steps = _validate_positive_int_field(
                        entry["executed_steps"],
                        field_name="executed_steps",
                        context=f"capture manifest sample {name!r}",
                    )
                    if replan_steps is not None and executed_steps > replan_steps:
                        raise ContractError(
                            f"capture manifest sample {name!r} executed_steps ({executed_steps}) "
                            f"exceeds replan_steps ({replan_steps})"
                        )
                    if executed_steps > int(horizon):
                        raise ContractError(
                            f"capture manifest sample {name!r} executed_steps ({executed_steps}) "
                            f"exceeds horizon ({horizon})"
                        )
                    if executed_prefix is not None and executed_steps > int(executed_prefix):
                        raise ContractError(
                            f"sample {name!r} executed {executed_steps} simulator steps, "
                            f"exceeding --executed-prefix {executed_prefix}; pass "
                            f"--executed-prefix {executed_steps} (or larger) so executed "
                            "actions are not omitted"
                        )
            samples.append(
                PairedSample(
                    sample_id=name,
                    path=observation_path,
                    observation=observation,
                    noise=noise,
                    observation_sha256=obs_sha256,
                    noise_sha256=noise_sha256,
                    executed_steps=executed_steps,
                    replan_steps=replan_steps,
                )
            )
    return samples


def arrays_from_result(
    result: Mapping[str, Any], contract: ComparisonContract
) -> dict[str, np.ndarray]:
    """Require both raw model output and unnormalized LIBERO actions."""
    if "actions" not in result or "normalized_actions" not in result:
        raise ContractError("policy result must contain actions and normalized_actions")
    if result["actions"] is None or result["normalized_actions"] is None:
        raise ContractError("policy result actions and normalized_actions cannot be None")
    raw_actions = np.asarray(result["actions"])
    raw_normalized = np.asarray(result["normalized_actions"])
    if raw_actions.dtype.kind != "f":
        raise ContractError(
            f"policy_actions must have floating-point dtype, got {raw_actions.dtype}"
        )
    if raw_normalized.dtype.kind != "f":
        raise ContractError(
            f"normalized_model must have floating-point dtype, got {raw_normalized.dtype}"
        )
    actions = raw_actions.astype(np.float32, copy=False)
    normalized = raw_normalized.astype(np.float32, copy=False)
    if actions.shape != (contract.horizon, contract.valid_action_dim):
        raise ContractError(
            f"policy_actions shape {actions.shape}, expected "
            f"{(contract.horizon, contract.valid_action_dim)}"
        )
    if normalized.shape != (contract.horizon, contract.full_action_dim):
        raise ContractError(
            f"normalized_model shape {normalized.shape}, expected "
            f"{(contract.horizon, contract.full_action_dim)}"
        )
    return {
        "normalized_model": np.ascontiguousarray(normalized),
        "policy_actions": np.ascontiguousarray(actions),
    }


def verify_noise_echo(result: Mapping[str, Any], noise: np.ndarray) -> str:
    """Verify the latent that reached the locked Pi05Policy inference path."""
    if "noise" not in result:
        raise ContractError("policy result does not echo the explicit noise")
    echoed = validate_noise(
        np.asarray(result["noise"]),
        horizon=noise.shape[0],
        model_action_dim=noise.shape[1],
    )
    if not np.array_equal(echoed, noise):
        raise ContractError("policy result noise differs from the supplied noise")
    return sha256_array(echoed)


def checkpoint_manifest(
    model_dir: str | Path,
    *,
    checkpoint: str | Path | None = None,
    tokenizer_path: str | Path | None = None,
    norm_stats: str | Path | None = None,
    norm_key: str = "actions",
    discrete_state: bool = False,
    state_norm_key: str = "state",
    horizon: int = 50,
    model_action_dim: int = 32,
    valid_action_dim: int = 7,
) -> dict[str, Any]:
    """Fail-closed, weight-free checkpoint/tokenizer/normalization preflight.

    Mirrors :meth:`apxinf.policies.impls.pi05.Pi05Policy.from_pretrained` for
    declared layouts (``openpi_pytorch`` / ``lerobot``) and flat native
    directories so preflight accepts every configuration the pinned loader
    accepts while refusing identity-passthrough action normalization.
    """
    from .engine import require_apxinf

    require_apxinf()
    from apxinf.checkpoints import (
        OPENPI_PYTORCH,
        CheckpointError,
        OpenPINormalizationError,
        detect_checkpoint,
        has_layout_metadata,
        load_normalization_plan,
        resolve_tokenizer,
    )
    from apxinf.checkpoints.descriptor import (
        IDENTITY,
        RESOLVED,
    )

    root = Path(model_dir)
    if not root.is_dir():
        raise ContractError(f"checkpoint directory {root} does not exist")
    effective_state_key = state_norm_key if discrete_state else None
    layout = None
    if has_layout_metadata(root):
        try:
            layout = detect_checkpoint(
                root,
                norm_stats=norm_stats,
                norm_key=norm_key,
                state_norm_key=effective_state_key,
            )
        except CheckpointError as exc:
            raise ContractError(str(exc)) from exc

    weights = (
        Path(checkpoint)
        if checkpoint is not None
        else ((layout.weights if layout is not None else None) or root / "model.safetensors")
    )
    config_path = (
        weights.parent / "config.json"
        if checkpoint is not None and (weights.parent / "config.json").is_file()
        else root / "config.json"
    )
    if layout is not None and layout.format == OPENPI_PYTORCH:
        actual_horizon = _optional_int(
            layout.arch, ("action_horizon",), 50, "action_horizon"
        )
        actual_model_dim = _optional_int(
            layout.arch, ("action_dim",), 32, "model_action_dim"
        )
    else:
        config: dict[str, Any] = {}
        if config_path.is_file():
            try:
                loaded_cfg = json.loads(config_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise ContractError(
                    f"cannot parse checkpoint config {config_path}: {exc}"
                ) from exc
            if not isinstance(loaded_cfg, dict):
                raise ContractError(
                    f"checkpoint config {config_path} must be a JSON object"
                )
            config = loaded_cfg
        layout_arch = layout.arch if layout is not None else {}
        actual_horizon = _optional_int(
            config,
            ("chunk_size", "action_horizon"),
            _optional_int(layout_arch, ("action_horizon",), 50, "action_horizon"),
            "action_horizon",
        )
        actual_model_dim = _optional_int(
            config,
            ("max_action_dim", "action_dim"),
            _optional_int(layout_arch, ("action_dim",), 32, "model_action_dim"),
            "model_action_dim",
        )
    if actual_horizon < 1 or int(horizon) < 1 or int(horizon) > actual_horizon:
        raise ContractError(
            f"requested horizon {horizon} incompatible with checkpoint horizon {actual_horizon}"
        )
    if actual_model_dim != int(model_action_dim):
        raise ContractError(
            f"checkpoint model_action_dim {actual_model_dim}, expected {model_action_dim}"
        )

    plan = layout.normalization if layout is not None else None
    flat_stats_path: Path | None = None
    if plan is None:
        stats_path = (
            Path(norm_stats)
            if norm_stats is not None
            else root / "norm_stats.json"
        )
        if stats_path.is_file():
            try:
                plan = load_normalization_plan(
                    stats_path,
                    action_key=norm_key,
                    state_key=effective_state_key,
                )
            except OpenPINormalizationError as exc:
                raise ContractError(str(exc)) from exc
            flat_stats_path = stats_path
        elif norm_stats is not None:
            raise ContractError(f"norm_stats path {stats_path} does not exist")

    spec = None if plan is None else plan.action
    if spec is None or spec.mode == IDENTITY or spec.status != RESOLVED:
        raise ContractError(
            "checkpoint has no resolved action normalization statistics; "
            "identity passthrough is not accepted as policy_actions"
        )
    if int(valid_action_dim) <= 0 or int(valid_action_dim) > spec.width:
        raise ContractError(
            f"action normalization width {spec.width} cannot satisfy "
            f"valid_action_dim {valid_action_dim}"
        )

    try:
        tokenizer = resolve_tokenizer(root, tokenizer_path)
    except CheckpointError as exc:
        raise ContractError(str(exc)) from exc
    norm_stats_path: str | None
    if norm_stats is not None:
        normalization_source = Path(norm_stats)
        norm_stats_path = str(normalization_source.resolve())
    elif layout is not None and layout.norm_stats is not None:
        normalization_source = Path(layout.norm_stats)
        norm_stats_path = str(normalization_source.resolve())
    elif flat_stats_path is not None:
        normalization_source = flat_stats_path
        norm_stats_path = str(normalization_source.resolve())
    else:
        # LeRobot processor sidecar (.safetensors): hash the sidecar file for audit,
        # but pass norm_stats=None to load_policy so detect_checkpoint keeps the
        # LeRobot processor plan instead of parsing .safetensors as OpenPI JSON.
        if not spec.source:
            raise ContractError(
                "action normalization resolved without a source file path"
            )
        source_path = Path(spec.source)
        normalization_source = (
            source_path if source_path.is_absolute() else (root / source_path)
        )
        norm_stats_path = None
    if not normalization_source.is_file():
        raise ContractError(
            f"normalization source {normalization_source} is not a file"
        )

    if not weights.is_file():
        raise ContractError(f"checkpoint weights not found: {weights}")

    layout_format = layout.format if layout is not None else "native"
    files: dict[str, dict[str, Any]] = {}
    audit_files = [
        ("checkpoint", weights),
        ("metadata", root / "metadata.pt"),
        ("policy_preprocessor", root / "policy_preprocessor.json"),
        ("policy_postprocessor", root / "policy_postprocessor.json"),
        ("normalization", normalization_source),
        ("tokenizer", tokenizer),
    ]
    if layout_format != OPENPI_PYTORCH:
        audit_files.insert(1, ("config", config_path))
    for label, file_path in audit_files:
        if file_path.is_file():
            files[label] = {
                "path": str(file_path.resolve()),
                "bytes": file_path.stat().st_size,
                "sha256": sha256_file(file_path),
            }
    return {
        "model_dir": str(root.resolve()),
        "layout": layout_format,
        "action_horizon": actual_horizon,
        "model_action_dim": actual_model_dim,
        "valid_action_dim": int(valid_action_dim),
        "action_stats_width": int(spec.width),
        "normalization_mode": spec.mode,
        "normalization_status": spec.status,
        "norm_stats_path": norm_stats_path,
        "norm_key": norm_key,
        "files": files,
    }


def validate_policy_metadata(
    metadata: Mapping[str, Any],
    *,
    report_label: str,
    contract: ComparisonContract,
) -> None:
    """Check the loaded policy still serves the exact paired-inference contract."""
    if report_label not in PRECISION_ALIASES:
        raise ContractError(
            f"unsupported report precision label {report_label!r}; "
            f"expected one of {sorted(PRECISION_ALIASES)}"
        )
    expected_variant = report_label
    checks = {
        "model_type": "pi05",
        "action_horizon": contract.horizon,
        "model_action_dim": contract.full_action_dim,
        "action_dim": contract.valid_action_dim,
        "model_variant": expected_variant,
    }
    for key, expected in checks.items():
        actual = metadata.get(key)
        if actual != expected:
            raise ContractError(
                f"loaded policy metadata {key}={actual!r}, expected {expected!r}"
            )
    normalization = metadata.get("normalization")
    if not isinstance(normalization, Mapping):
        raise ContractError(
            f"loaded policy metadata normalization must be a mapping, got {normalization!r}"
        )
    action = str(normalization.get("action", ""))
    if not action.endswith("/resolved") or action.startswith("identity"):
        raise ContractError(
            f"loaded policy action normalization is not resolved: {action!r}"
        )


def repeatability_block(
    baseline: Sequence[SampleRecord],
    candidate: Sequence[SampleRecord],
    contract: ComparisonContract,
) -> dict[str, Any]:
    """Per-sample and overall same-precision error, including max absolute error."""
    validate_contract(baseline, candidate, contract)
    samples = []
    overall_max: float | None = None
    any_non_finite = False
    for base, cand in zip(baseline, candidate):
        domain_stats = {}
        for domain in sorted(base.arrays):
            diff = np.asarray(cand.arrays[domain], dtype=np.float64) - np.asarray(
                base.arrays[domain], dtype=np.float64
            )
            domain_stats[domain] = _stats(diff)
        sample_non_finite = sum(
            stats["non_finite"] for stats in domain_stats.values()
        )
        if sample_non_finite > 0:
            any_non_finite = True
            sample_max = None
        else:
            finite_maxima = [
                stats["max_abs"]
                for stats in domain_stats.values()
                if stats["max_abs"] is not None and np.isfinite(stats["max_abs"])
            ]
            sample_max = max(finite_maxima) if finite_maxima else None
            if sample_max is not None and not any_non_finite:
                overall_max = (
                    sample_max
                    if overall_max is None
                    else max(overall_max, sample_max)
                )
        samples.append(
            {
                "sample_id": base.sample_id,
                "domains": domain_stats,
                "max_abs": sample_max,
                "non_finite": sample_non_finite,
            }
        )
    if any_non_finite:
        overall_max = None
    return {"samples": samples, "max_abs": overall_max}


#: Control-semantics grouping of the first seven action dimensions. The names follow
#: the command decomposition the LIBERO evaluator and the robot presets already use.
CONTROL_GROUPS: tuple[tuple[str, int, int], ...] = (
    ("translation_command", 0, 3),
    ("rotation_command", 3, 6),
    ("gripper_command", 6, 7),
)


class ContractError(ValueError):
    """The two bundles are not a valid pair for this contract."""


@dataclass(frozen=True)
class ComparisonContract:
    """What both bundles promised to produce."""

    horizon: int = 50
    executed_prefix: int = 5
    full_action_dim: int = 32
    valid_action_dim: int = 7
    gripper_dim: int = 6
    gripper_domain: str = "policy_actions"
    baseline_precision: str = "bf16"
    candidate_precision: str = "int8_dynamic"

    def __post_init__(self) -> None:
        if self.horizon < 1 or self.executed_prefix < 1:
            raise ContractError("horizon and executed_prefix must be positive")
        if self.executed_prefix > self.horizon:
            raise ContractError("executed_prefix cannot exceed the horizon")
        if self.full_action_dim < 1 or self.valid_action_dim < 1:
            raise ContractError("action dimensions must be positive")
        if self.full_action_dim < self.valid_action_dim:
            raise ContractError(
                "full_action_dim cannot be smaller than valid_action_dim"
            )
        if not 0 <= self.gripper_dim < self.valid_action_dim:
            raise ContractError("gripper_dim must index a valid action dimension")
        if self.gripper_domain not in DOMAINS:
            raise ContractError(f"unknown gripper domain {self.gripper_domain!r}")

    def domain_width(self, domain: str) -> int:
        """Widths differ per domain: only the model domain carries padding."""
        return (
            self.full_action_dim
            if domain == "normalized_model"
            else self.valid_action_dim
        )

    def slices(self) -> dict[str, tuple[int, int]]:
        return {
            "executed_prefix": (0, self.executed_prefix),
            "unused_suffix": (self.executed_prefix, self.horizon),
            "full_horizon": (0, self.horizon),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "horizon": self.horizon,
            "executed_prefix": self.executed_prefix,
            "full_action_dim": self.full_action_dim,
            "valid_action_dim": self.valid_action_dim,
            "gripper_dim": self.gripper_dim,
            "gripper_domain": self.gripper_domain,
            "baseline_precision": self.baseline_precision,
            "candidate_precision": self.candidate_precision,
        }


@dataclass
class SampleRecord:
    """One observation's actions from one backend.

    ``arrays`` maps an action domain to ``[horizon, width]`` float actions;
    ``hashes`` carries whatever inputs the producer can vouch for
    (``observation`` / ``noise`` / ``state`` / ``run_id``), so a pair that did
    not see the same inputs or same paired run is rejected instead of being
    silently compared. ``executed_steps`` records how many steps the simulator
    actually executed from this chunk when known from the capture manifest.
    """

    sample_id: str
    precision: str
    arrays: Mapping[str, np.ndarray]
    hashes: Mapping[str, str] = field(default_factory=dict)
    executed_steps: int | None = None


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_array(array: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(f"{contiguous.dtype.str}:{contiguous.shape}:".encode())
    digest.update(contiguous.tobytes())
    return digest.hexdigest()


def validate_contract(
    baseline: Sequence[SampleRecord],
    candidate: Sequence[SampleRecord],
    contract: ComparisonContract,
) -> None:
    """Reject anything that would make the comparison mean something else."""
    expected = {
        "baseline": (baseline, contract.baseline_precision),
        "candidate": (candidate, contract.candidate_precision),
    }
    for side, (records, precision) in expected.items():
        if not records:
            raise ContractError(f"{side} bundle is empty")
        seen = set()
        expected_domains: set[str] | None = None
        for record in records:
            if record.sample_id in seen:
                raise ContractError(
                    f"{side} bundle repeats sample_id {record.sample_id!r}"
                )
            seen.add(record.sample_id)
            if record.precision != precision:
                raise ContractError(
                    f"{side} sample {record.sample_id!r} is labelled {record.precision!r}, "
                    f"expected {precision!r}"
                )
            if not record.arrays:
                raise ContractError(
                    f"{side} sample {record.sample_id!r} carries no action domain"
                )
            record_domains = set(record.arrays)
            if expected_domains is None:
                expected_domains = record_domains
            elif record_domains != expected_domains:
                raise ContractError(
                    f"{side} bundle has inconsistent action domains on sample "
                    f"{record.sample_id!r}: {sorted(record_domains)} vs "
                    f"{sorted(expected_domains)}"
                )
            for domain, array in record.arrays.items():
                if domain not in DOMAINS:
                    raise ContractError(f"unknown action domain {domain!r}")
                values = np.asarray(array)
                if values.dtype.kind != "f":
                    raise ContractError(
                        f"{side} sample {record.sample_id!r} domain {domain!r} has "
                        f"non-float dtype {values.dtype}"
                    )
                width = contract.domain_width(domain)
                if values.shape != (contract.horizon, width):
                    raise ContractError(
                        f"{side} sample {record.sample_id!r} domain {domain!r} has shape "
                        f"{values.shape}, expected {(contract.horizon, width)}"
                    )

            if record.executed_steps is not None:
                steps = _validate_positive_int_field(
                    record.executed_steps,
                    field_name="executed_steps",
                    context=f"{side} sample {record.sample_id!r}",
                )
                if steps > contract.horizon:
                    raise ContractError(
                        f"{side} sample {record.sample_id!r} executed_steps ({steps}) "
                        f"exceeds horizon ({contract.horizon})"
                    )
                if steps > contract.executed_prefix:
                    raise ContractError(
                        f"{side} sample {record.sample_id!r} executed {steps} simulator "
                        f"steps, exceeding executed_prefix ({contract.executed_prefix}); "
                        f"pass --executed-prefix {steps} (or larger) so executed actions "
                        "are not omitted"
                    )

    if [r.sample_id for r in baseline] != [r.sample_id for r in candidate]:
        raise ContractError("sample order differs between the two bundles")
    for base, cand in zip(baseline, candidate):
        if set(base.arrays) != set(cand.arrays):
            raise ContractError(
                f"sample {base.sample_id!r} carries different domains: "
                f"{sorted(base.arrays)} vs {sorted(cand.arrays)}"
            )
        if base.executed_steps != cand.executed_steps:
            raise ContractError(
                f"sample {base.sample_id!r} executed_steps differ: "
                f"{base.executed_steps!r} vs {cand.executed_steps!r}"
            )
        if base.hashes.get("run_id") != cand.hashes.get("run_id"):
            raise ContractError(
                f"sample {base.sample_id!r} run_id differs "
                f"({base.hashes.get('run_id')!r} vs {cand.hashes.get('run_id')!r}); "
                "the two bundles were not produced by the same paired run"
            )
        if dict(base.hashes) != dict(cand.hashes):
            raise ContractError(
                f"sample {base.sample_id!r} input hashes differ; the pair did not see "
                "the same observation/noise"
            )


def sign_class(values: np.ndarray) -> np.ndarray:
    """Map values to ``-1``/``0``/``+1``. ``-0.0`` and ``+0.0`` are both zero."""
    array = np.asarray(values, dtype=np.float64)
    return np.where(array > 0.0, 1, np.where(array < 0.0, -1, 0)).astype(np.int8)


def _class_counts(classes: np.ndarray) -> dict[str, int]:
    return {
        label: int((classes == value).sum())
        for value, label in zip((-1, 0, 1), SIGN_LABELS)
    }


def _stats(diff: np.ndarray) -> dict[str, Any]:
    finite = np.isfinite(diff)
    good = int(finite.sum())
    non_finite = int(diff.size) - good
    if good == 0 or non_finite > 0:
        return {
            "n": good,
            "non_finite": non_finite,
            "mae": None,
            "rmse": None,
            "max_abs": None,
            "bias": None,
        }
    values = diff[finite]
    magnitude = np.abs(values)
    max_abs = float(magnitude.max())
    if max_abs == 0.0:
        mae = 0.0
        rmse = 0.0
        bias = 0.0
    else:
        scaled_abs = magnitude / max_abs
        scaled_signed = values / max_abs
        mae = float(max_abs * float(np.mean(scaled_abs)))
        rmse = float(max_abs * float(np.sqrt(np.mean(scaled_abs * scaled_abs))))
        bias = float(max_abs * float(np.mean(scaled_signed)))
    if not all(math.isfinite(metric) for metric in (mae, rmse, max_abs, bias)):
        return {
            "n": good,
            "non_finite": int(diff.size),
            "mae": None,
            "rmse": None,
            "max_abs": None,
            "bias": None,
        }
    return {
        "n": good,
        "non_finite": 0,
        "mae": mae,
        "rmse": rmse,
        "max_abs": max_abs,
        "bias": bias,
    }


def _per_dim_mae(window: np.ndarray) -> list[float | None]:
    mae: list[float | None] = []
    for index in range(window.shape[-1]):
        column = window[..., index]
        if column.size == 0 or not np.isfinite(column).all():
            mae.append(None)
            continue
        abs_col = np.abs(column)
        col_max = float(abs_col.max())
        value = (
            0.0
            if col_max == 0.0
            else float(col_max * float(np.mean(abs_col / col_max)))
        )
        mae.append(value if math.isfinite(value) else None)
    return mae


def _control_groups(
    window: np.ndarray, contract: ComparisonContract
) -> dict[str, Any] | None:
    """Group MAE/RMSE over command semantics aligned with ``contract.gripper_dim``.

    Uses the standard 7-DoF Franka/LIBERO split (translation/rotation/gripper)
    when ``valid_action_dim == 7`` and ``gripper_dim == 6``. For custom action
    layouts or custom ``gripper_dim``, derives ``gripper_command`` directly from
    ``contract.gripper_dim`` and groups the remaining dimensions under
    ``non_gripper_command`` so group diagnostics always match the sign check.
    """
    width = window.shape[-1]
    if width < 1 or not 0 <= contract.gripper_dim < width:
        return None
    if contract.valid_action_dim == 7 and contract.gripper_dim == 6 and width == 7:
        groups = {}
        for name, low, high in CONTROL_GROUPS:
            stats = _stats(window[..., low:high])
            groups[name] = {
                "dims": [low, high],
                **{
                    key: stats[key]
                    for key in ("n", "non_finite", "mae", "rmse", "max_abs")
                },
            }
        return groups

    groups: dict[str, Any] = {}
    gripper_idx = contract.gripper_dim
    non_gripper = [idx for idx in range(width) if idx != gripper_idx]
    if non_gripper:
        non_gripper_stats = _stats(window[..., non_gripper])
        groups["non_gripper_command"] = {
            "indices": non_gripper,
            **{
                key: non_gripper_stats[key]
                for key in ("n", "non_finite", "mae", "rmse", "max_abs")
            },
        }
    gripper_stats = _stats(window[..., gripper_idx : gripper_idx + 1])
    groups["gripper_command"] = {
        "dims": [gripper_idx, gripper_idx + 1],
        **{
            key: gripper_stats[key]
            for key in ("n", "non_finite", "mae", "rmse", "max_abs")
        },
    }
    return groups


def _effective_executed_steps(
    record: SampleRecord, contract: ComparisonContract
) -> int:
    return (
        contract.executed_prefix
        if record.executed_steps is None
        else int(record.executed_steps)
    )


def _slice_bounds_for_lengths(
    lengths: Sequence[int], horizon: int
) -> dict[str, list[tuple[int, int]]]:
    return {
        "executed_prefix": [(0, length) for length in lengths],
        "unused_suffix": [(length, horizon) for length in lengths],
        "full_horizon": [(0, horizon) for _ in lengths],
    }


def _domain_block(
    base: np.ndarray,
    cand: np.ndarray,
    contract: ComparisonContract,
    *,
    executed_lengths: Sequence[int] | None = None,
) -> dict[str, Any]:
    valid = min(contract.valid_action_dim, base.shape[-1])
    with np.errstate(over="ignore", invalid="ignore"):
        diff = cand.astype(np.float64) - base.astype(np.float64)
    lengths = (
        [contract.executed_prefix] * diff.shape[0]
        if executed_lengths is None
        else [int(length) for length in executed_lengths]
    )
    uniform_lengths = len(set(lengths)) == 1
    slices = {}
    for name, bounds in _slice_bounds_for_lengths(lengths, contract.horizon).items():
        chunks = [diff[i, low:high, :valid] for i, (low, high) in enumerate(bounds)]
        window = (
            np.concatenate(chunks, axis=0)
            if chunks
            else np.empty((0, valid), dtype=np.float64)
        )
        summary_rows = (
            [bounds[0][0], bounds[0][1]]
            if uniform_lengths
            else [min(low for low, _ in bounds), max(high for _, high in bounds)]
        )
        slice_entry: dict[str, Any] = {
            "rows": summary_rows,
            **_stats(window),
            "groups": _control_groups(window, contract),
            "per_dim_mae": _per_dim_mae(window),
        }
        if not uniform_lengths:
            slice_entry["per_sample_rows"] = [[low, high] for low, high in bounds]
        slices[name] = slice_entry

    padding = None
    if diff.shape[-1] > valid:
        pad = diff[:, :, valid:]
        finite = np.isfinite(pad)
        pad_non_finite = int(pad.size - finite.sum())
        padding = {
            "dims": [valid, diff.shape[-1]],
            "count": int(diff.shape[-1] - valid),
            "max_abs": (
                float(np.abs(pad).max())
                if pad_non_finite == 0 and pad.size > 0
                else None
            ),
            "non_finite": pad_non_finite,
        }
    return {
        "width": int(diff.shape[-1]),
        "valid_dims": valid,
        "slices": slices,
        "padding": padding,
    }


def _gripper_block(
    baseline: Sequence[SampleRecord],
    candidate: Sequence[SampleRecord],
    contract: ComparisonContract,
) -> dict[str, Any] | None:
    domain = contract.gripper_domain
    if not all(domain in record.arrays for record in baseline):
        return None
    lengths = [_effective_executed_steps(record, contract) for record in baseline]
    slices = {}
    for name, bounds in _slice_bounds_for_lengths(lengths, contract.horizon).items():
        base_chunks = [
            np.asarray(record.arrays[domain])[low:high, contract.gripper_dim]
            for record, (low, high) in zip(baseline, bounds)
        ]
        cand_chunks = [
            np.asarray(record.arrays[domain])[low:high, contract.gripper_dim]
            for record, (low, high) in zip(candidate, bounds)
        ]
        base = (
            np.concatenate(base_chunks, axis=0).astype(np.float64)
            if base_chunks
            else np.empty((0,), dtype=np.float64)
        )
        cand = (
            np.concatenate(cand_chunks, axis=0).astype(np.float64)
            if cand_chunks
            else np.empty((0,), dtype=np.float64)
        )
        usable = np.isfinite(base) & np.isfinite(cand)
        base_class = sign_class(base)
        cand_class = sign_class(cand)
        pairs = int(usable.sum())
        disagreements = int(((base_class != cand_class) & usable).sum())
        slices[name] = {
            "pairs": pairs,
            "disagreements": disagreements,
            "disagreement_rate": (disagreements / pairs) if pairs else None,
            "non_finite": int(base.size - pairs),
            "class_counts": {
                "baseline": _class_counts(base_class[usable]),
                "candidate": _class_counts(cand_class[usable]),
            },
        }
    return {"domain": domain, "dim": contract.gripper_dim, "slices": slices}


def compare_outputs(
    baseline: Sequence[SampleRecord],
    candidate: Sequence[SampleRecord],
    contract: ComparisonContract,
) -> dict[str, Any]:
    """Compare two validated bundles and return the strict report."""
    validate_contract(baseline, candidate, contract)

    executed_lengths = [_effective_executed_steps(r, contract) for r in baseline]
    available = [
        domain for domain in DOMAINS if all(domain in r.arrays for r in baseline)
    ]
    domains: dict[str, Any] = {}
    for domain in DOMAINS:
        if domain not in available:
            domains[domain] = None
            continue
        base = np.stack([np.asarray(r.arrays[domain]) for r in baseline])
        cand = np.stack([np.asarray(r.arrays[domain]) for r in candidate])
        domains[domain] = _domain_block(
            base, cand, contract, executed_lengths=executed_lengths
        )

    metric_domain = next(
        (
            domain
            for domain in ("policy_actions", "env_step_actions", "normalized_model")
            if domain in available
        ),
        available[0],
    )

    samples = []
    for base, cand, sample_executed in zip(baseline, candidate, executed_lengths):
        finite = True
        for domain in base.arrays:
            base_arr = np.asarray(base.arrays[domain], dtype=np.float64)
            cand_arr = np.asarray(cand.arrays[domain], dtype=np.float64)
            with np.errstate(over="ignore", invalid="ignore"):
                diff_arr = cand_arr - base_arr
            if (
                not np.isfinite(base_arr).all()
                or not np.isfinite(cand_arr).all()
                or not np.isfinite(diff_arr).all()
            ):
                finite = False
                break
        sample_domains = {
            domain: _domain_block(
                np.asarray(base.arrays[domain])[None, ...],
                np.asarray(cand.arrays[domain])[None, ...],
                contract,
                executed_lengths=[sample_executed],
            )
            for domain in sorted(base.arrays)
        }
        samples.append(
            {
                "sample_id": base.sample_id,
                "status": "ok" if finite else "non_finite",
                "executed_steps": base.executed_steps,
                "mae_executed_prefix": sample_domains[metric_domain]["slices"][
                    "executed_prefix"
                ]["mae"],
                "domains": sample_domains,
                "gripper": _gripper_block([base], [cand], contract),
            }
        )

    status = "failed" if any(s["status"] != "ok" for s in samples) else "ok"

    return {
        "schema": SCHEMA_VERSION,
        "status": status,
        "contract": contract.to_dict(),
        "metric_domain": metric_domain,
        "domains": domains,
        "gripper": _gripper_block(baseline, candidate, contract),
        "samples": samples,
    }


def evaluate_gates(
    report: Mapping[str, Any],
    *,
    max_prefix_mae: float | None = None,
    fail_on_gripper_flip: bool = False,
    domain: str | None = None,
) -> dict[str, Any]:
    """CI gate. A report that is not ``ok`` fails closed even if its metrics are finite."""
    reasons: list[str] = []
    if report.get("status", "failed") != "ok":
        reasons.append("report_not_ok")

    metric_domain = domain or report.get("metric_domain")
    raw_block = (report.get("domains") or {}).get(metric_domain)
    if domain is not None and raw_block is None:
        reasons.append("missing_gate_domain")
    block = raw_block or {}
    prefix = block.get("slices", {}).get("executed_prefix", {})
    mae = prefix.get("mae")
    if max_prefix_mae is not None:
        if (
            isinstance(max_prefix_mae, bool)
            or not isinstance(max_prefix_mae, (int, float))
            or not math.isfinite(float(max_prefix_mae))
            or float(max_prefix_mae) < 0.0
        ):
            reasons.append("invalid_max_prefix_mae")
        elif not isinstance(mae, (int, float)) or not np.isfinite(mae):
            reasons.append("missing_prefix_mae")
        elif float(mae) > float(max_prefix_mae):
            reasons.append("prefix_mae_exceeds")

    if fail_on_gripper_flip:
        gripper = (
            (report.get("gripper") or {}).get("slices", {}).get("executed_prefix", {})
        )
        rate = gripper.get("disagreement_rate")
        if not isinstance(rate, (int, float)) or not np.isfinite(rate):
            reasons.append("missing_gripper_rate")
        elif float(rate) > 0.0:
            reasons.append("gripper_flip")

    safe_max_mae = (
        float(max_prefix_mae)
        if not isinstance(max_prefix_mae, bool)
        and isinstance(max_prefix_mae, (int, float))
        and math.isfinite(float(max_prefix_mae))
        and float(max_prefix_mae) >= 0.0
        else None
    )
    return {
        "status": "failed" if reasons else "passed",
        "reasons": reasons,
        "domain": metric_domain,
        "max_prefix_mae": safe_max_mae,
        "fail_on_gripper_flip": fail_on_gripper_flip,
    }


def write_report(report: Mapping[str, Any], path: str | Path) -> None:
    """Strict JSON: unmeasured metrics are ``null`` and NaN can never be serialised."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            handle.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def save_bundle(
    path: str | Path,
    records: Sequence[SampleRecord],
    *,
    run_id: str | None = None,
) -> None:
    """One ``.npz`` per precision: ``<sample_id>|<domain>`` plus a JSON ``meta``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if run_id is not None and (not isinstance(run_id, str) or not run_id):
        raise ContractError(f"bundle run_id must be a non-empty string, got {run_id!r}")
    inferred_run_ids = {
        record.hashes["run_id"]
        for record in records
        if isinstance(record.hashes.get("run_id"), str) and record.hashes["run_id"]
    }
    if run_id is None and len(inferred_run_ids) == 1 and all(
        "run_id" in record.hashes for record in records
    ):
        run_id = next(iter(inferred_run_ids))

    payload: dict[str, np.ndarray] = {}
    meta: dict[str, Any] = {"schema": SCHEMA_VERSION, "records": []}
    if run_id is not None:
        meta["run_id"] = run_id
    for record in records:
        hashes = dict(record.hashes)
        if run_id is not None:
            existing = hashes.get("run_id")
            if existing is not None and existing != run_id:
                raise ContractError(
                    f"record {record.sample_id!r} run_id {existing!r} conflicts with bundle run_id {run_id!r}"
                )
            hashes["run_id"] = run_id
        entry: dict[str, Any] = {
            "sample_id": record.sample_id,
            "precision": record.precision,
            "hashes": hashes,
            "domains": sorted(record.arrays),
        }
        if record.executed_steps is not None:
            entry["executed_steps"] = _validate_positive_int_field(
                record.executed_steps,
                field_name="executed_steps",
                context=f"record {record.sample_id!r}",
            )
        meta["records"].append(entry)
        for domain, array in record.arrays.items():
            payload[f"{record.sample_id}|{domain}"] = np.ascontiguousarray(array)
    payload["meta"] = np.asarray(json.dumps(meta, sort_keys=True, allow_nan=False))
    temporary = target.with_name(target.name + ".tmp")
    try:
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, **payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def load_bundle(path: str | Path) -> list[SampleRecord]:
    bundle_path = Path(path)
    with _open_npz(bundle_path, label="bundle") as data:
        if "meta" not in data.files:
            raise ContractError(f"bundle {path} is missing metadata")
        try:
            meta = json.loads(str(data["meta"]))
        except (OSError, ValueError, EOFError, zipfile.BadZipFile) as exc:
            raise ContractError(f"bundle {path} has invalid JSON metadata: {exc}") from exc
        if not isinstance(meta, dict):
            raise ContractError(f"bundle {path} metadata must be a JSON object")
        if meta.get("schema") != SCHEMA_VERSION:
            raise ContractError(
                f"bundle {path} has schema {meta.get('schema')!r}, "
                f"expected {SCHEMA_VERSION!r}"
            )
        bundle_run_id = meta.get("run_id")
        if bundle_run_id is not None and (
            not isinstance(bundle_run_id, str) or not bundle_run_id
        ):
            raise ContractError(
                f"bundle {path} has invalid run_id {bundle_run_id!r}"
            )
        raw_records = meta.get("records")
        if not isinstance(raw_records, list):
            raise ContractError(f"bundle {path} metadata 'records' must be a list")
        data_files = set(data.files)
        records = []
        for idx, item in enumerate(raw_records):
            if not isinstance(item, dict):
                raise ContractError(f"bundle {path} record[{idx}] must be a JSON object")
            sample_id = item.get("sample_id")
            precision = item.get("precision")
            domains = item.get("domains")
            hashes = item.get("hashes")
            raw_executed_steps = item.get("executed_steps")
            if not isinstance(sample_id, str) or not sample_id:
                raise ContractError(
                    f"bundle {path} record[{idx}] has invalid sample_id {sample_id!r}"
                )
            if not isinstance(precision, str) or not precision:
                raise ContractError(
                    f"bundle {path} record[{idx}] has invalid precision {precision!r}"
                )
            if not isinstance(domains, list) or not all(
                isinstance(d, str) for d in domains
            ):
                raise ContractError(
                    f"bundle {path} record[{idx}] has invalid domains {domains!r}"
                )
            if hashes is not None and not isinstance(hashes, Mapping):
                raise ContractError(
                    f"bundle {path} record[{idx}] hashes must be a mapping"
                )
            parsed_hashes = dict(hashes) if hashes is not None else {}
            if bundle_run_id is not None:
                record_run_id = parsed_hashes.get("run_id")
                if record_run_id is not None and record_run_id != bundle_run_id:
                    raise ContractError(
                        f"bundle {path} record[{idx}] run_id {record_run_id!r} disagrees "
                        f"with bundle run_id {bundle_run_id!r}"
                    )
                parsed_hashes["run_id"] = bundle_run_id
            executed_steps = (
                None
                if raw_executed_steps is None
                else _validate_positive_int_field(
                    raw_executed_steps,
                    field_name="executed_steps",
                    context=f"bundle {path} record[{idx}]",
                )
            )
            arrays = {}
            for domain in domains:
                key = f"{sample_id}|{domain}"
                if key not in data_files:
                    raise ContractError(
                        f"bundle {path} is missing array {key!r} declared in metadata"
                    )
                try:
                    arrays[domain] = np.array(data[key])
                except (OSError, ValueError, EOFError, zipfile.BadZipFile) as exc:
                    raise ContractError(
                        f"bundle {path} cannot read array {key!r}: {exc}"
                    ) from exc
            records.append(
                SampleRecord(
                    sample_id=sample_id,
                    precision=precision,
                    arrays=arrays,
                    hashes=parsed_hashes,
                    executed_steps=executed_steps,
                )
            )
    return records


def environment_manifest(files: Iterable[str | Path] = ()) -> dict[str, Any]:
    """Identity of the interpreter and of the files a comparison trusts."""
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "files": {
            str(Path(path)): sha256_file(path) for path in files if Path(path).is_file()
        },
    }
