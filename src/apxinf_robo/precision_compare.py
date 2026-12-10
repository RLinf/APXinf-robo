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
class PairedSample:
    """One explicitly selected observation and its one-and-only saved noise."""

    sample_id: str
    path: Path
    observation: Mapping[str, Any]
    noise: np.ndarray
    observation_sha256: str
    noise_sha256: str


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
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        raise ContractError(f"cannot read {label} archive {path}: {exc}") from exc
    if not isinstance(loaded, np.lib.npyio.NpzFile):
        raise ContractError(f"{label} {path} must be an .npz archive, not a single array")
    return loaded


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
            noise = validate_noise(
                np.array(bank[key]), horizon=horizon, model_action_dim=model_action_dim
            )
            observation_path = root / f"{name}.npz"
            if not observation_path.is_file():
                raise ContractError(f"missing observation file {observation_path}")
            with _open_npz(observation_path, label=f"observation {name!r}") as data:
                observation = {k: np.array(data[k]) for k in data.files}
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
            samples.append(
                PairedSample(
                    sample_id=name,
                    path=observation_path,
                    observation=observation,
                    noise=noise,
                    observation_sha256=sha256_file(observation_path),
                    noise_sha256=sha256_array(noise),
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
    horizon: int = 50,
    model_action_dim: int = 32,
    valid_action_dim: int = 7,
) -> dict[str, Any]:
    """Fail-closed, weight-free checkpoint/tokenizer/normalization preflight."""
    from .engine import require_apxinf

    require_apxinf()
    from apxinf.checkpoints import (
        OPENPI_PYTORCH,
        CheckpointError,
        detect_checkpoint,
        resolve_tokenizer,
    )
    from apxinf.checkpoints.descriptor import (
        IDENTITY,
        RESOLVED,
    )

    root = Path(model_dir)
    if not root.is_dir():
        raise ContractError(f"checkpoint directory {root} does not exist")
    try:
        layout = detect_checkpoint(root, norm_stats=norm_stats, norm_key=norm_key)
    except CheckpointError as exc:
        raise ContractError(str(exc)) from exc

    config_path = root / "config.json"
    if layout.format == OPENPI_PYTORCH:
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
        actual_horizon = _optional_int(
            config,
            ("chunk_size", "action_horizon"),
            _optional_int(layout.arch, ("action_horizon",), 50, "action_horizon"),
            "action_horizon",
        )
        actual_model_dim = _optional_int(
            config,
            ("max_action_dim", "action_dim"),
            _optional_int(layout.arch, ("action_dim",), 32, "model_action_dim"),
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

    plan = layout.normalization
    spec = None if plan is None else plan.action
    if spec is None or spec.mode == IDENTITY or spec.status != RESOLVED:
        raise ContractError(
            "checkpoint has no resolved action normalization statistics; "
            "identity passthrough is not accepted as policy_actions"
        )
    if spec.width != int(valid_action_dim):
        raise ContractError(
            f"action normalization width {spec.width}, expected {valid_action_dim}"
        )

    try:
        tokenizer = resolve_tokenizer(root, tokenizer_path)
    except CheckpointError as exc:
        raise ContractError(str(exc)) from exc
    norm_stats_path: str | None
    if norm_stats is not None:
        normalization_source = Path(norm_stats)
        norm_stats_path = str(normalization_source.resolve())
    elif layout.norm_stats is not None:
        normalization_source = Path(layout.norm_stats)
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

    weights = (
        Path(checkpoint)
        if checkpoint is not None
        else (layout.weights or root / "model.safetensors")
    )
    if not weights.is_file():
        raise ContractError(f"checkpoint weights not found: {weights}")

    files: dict[str, dict[str, Any]] = {}
    audit_files = [
        ("checkpoint", weights),
        ("metadata", root / "metadata.pt"),
        ("policy_preprocessor", root / "policy_preprocessor.json"),
        ("policy_postprocessor", root / "policy_postprocessor.json"),
        ("normalization", normalization_source),
        ("tokenizer", tokenizer),
    ]
    if layout.format != OPENPI_PYTORCH:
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
        "layout": layout.format,
        "action_horizon": actual_horizon,
        "model_action_dim": actual_model_dim,
        "valid_action_dim": spec.width,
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
    (``observation`` / ``noise`` / ``state``), so a pair that did not see the same
    inputs is rejected instead of being silently compared.
    """

    sample_id: str
    precision: str
    arrays: Mapping[str, np.ndarray]
    hashes: Mapping[str, str] = field(default_factory=dict)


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

    if [r.sample_id for r in baseline] != [r.sample_id for r in candidate]:
        raise ContractError("sample order differs between the two bundles")
    for base, cand in zip(baseline, candidate):
        if set(base.arrays) != set(cand.arrays):
            raise ContractError(
                f"sample {base.sample_id!r} carries different domains: "
                f"{sorted(base.arrays)} vs {sorted(cand.arrays)}"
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
    if good == 0:
        return {
            "n": 0,
            "non_finite": int(diff.size),
            "mae": None,
            "rmse": None,
            "max_abs": None,
            "bias": None,
        }
    values = diff[finite]
    magnitude = np.abs(values)
    return {
        "n": good,
        "non_finite": int(diff.size) - good,
        "mae": float(magnitude.mean()),
        "rmse": float(np.sqrt(np.mean(values * values))),
        "max_abs": float(magnitude.max()),
        "bias": float(values.mean()),
    }


def _per_dim_mae(window: np.ndarray) -> list[float | None]:
    mae = []
    for index in range(window.shape[-1]):
        column = window[:, :, index]
        finite = np.isfinite(column)
        mae.append(float(np.abs(column[finite]).mean()) if finite.any() else None)
    return mae


def _control_groups(window: np.ndarray) -> dict[str, Any] | None:
    """Group MAE/RMSE over the command semantics, when the width covers all three."""
    if window.shape[-1] < CONTROL_GROUPS[-1][2]:
        return None
    groups = {}
    for name, low, high in CONTROL_GROUPS:
        stats = _stats(window[:, :, low:high])
        groups[name] = {
            "dims": [low, high],
            **{
                key: stats[key] for key in ("n", "non_finite", "mae", "rmse", "max_abs")
            },
        }
    return groups


def _domain_block(
    base: np.ndarray, cand: np.ndarray, contract: ComparisonContract
) -> dict[str, Any]:
    valid = min(contract.valid_action_dim, base.shape[-1])
    diff = cand.astype(np.float64) - base.astype(np.float64)
    slices = {}
    for name, (low, high) in contract.slices().items():
        window = diff[:, low:high, :valid]
        slices[name] = {
            "rows": [low, high],
            **_stats(window),
            "groups": _control_groups(window),
            "per_dim_mae": _per_dim_mae(window),
        }

    padding = None
    if diff.shape[-1] > valid:
        pad = diff[:, :, valid:]
        finite = np.isfinite(pad)
        padding = {
            "dims": [valid, diff.shape[-1]],
            "count": int(diff.shape[-1] - valid),
            "max_abs": float(np.abs(pad[finite]).max()) if finite.any() else None,
            "non_finite": int(pad.size - finite.sum()),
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
    slices = {}
    for name, (low, high) in contract.slices().items():
        base = np.stack(
            [
                np.asarray(r.arrays[domain])[low:high, contract.gripper_dim]
                for r in baseline
            ]
        )
        cand = np.stack(
            [
                np.asarray(r.arrays[domain])[low:high, contract.gripper_dim]
                for r in candidate
            ]
        )
        base = base.astype(np.float64)
        cand = cand.astype(np.float64)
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
        domains[domain] = _domain_block(base, cand, contract)

    metric_domain = next(
        (
            domain
            for domain in ("policy_actions", "env_step_actions", "normalized_model")
            if domain in available
        ),
        available[0],
    )

    samples = []
    for base, cand in zip(baseline, candidate):
        finite = all(
            np.isfinite(np.asarray(v)).all()
            for r in (base, cand)
            for v in r.arrays.values()
        )
        sample_domains = {
            domain: _domain_block(
                np.asarray(base.arrays[domain])[None, ...],
                np.asarray(cand.arrays[domain])[None, ...],
                contract,
            )
            for domain in sorted(base.arrays)
        }
        samples.append(
            {
                "sample_id": base.sample_id,
                "status": "ok" if finite else "non_finite",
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
        temporary.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        os.replace(temporary, target)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def save_bundle(path: str | Path, records: Sequence[SampleRecord]) -> None:
    """One ``.npz`` per precision: ``<sample_id>|<domain>`` plus a JSON ``meta``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {}
    meta = {"schema": SCHEMA_VERSION, "records": []}
    for record in records:
        meta["records"].append(
            {
                "sample_id": record.sample_id,
                "precision": record.precision,
                "hashes": dict(record.hashes),
                "domains": sorted(record.arrays),
            }
        )
        for domain, array in record.arrays.items():
            payload[f"{record.sample_id}|{domain}"] = np.ascontiguousarray(array)
    payload["meta"] = np.asarray(json.dumps(meta, sort_keys=True, allow_nan=False))
    temporary = target.with_name(target.name + ".tmp")
    try:
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, **payload)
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
        except ValueError as exc:
            raise ContractError(f"bundle {path} has invalid JSON metadata: {exc}") from exc
        if not isinstance(meta, dict):
            raise ContractError(f"bundle {path} metadata must be a JSON object")
        if meta.get("schema") != SCHEMA_VERSION:
            raise ContractError(
                f"bundle {path} has schema {meta.get('schema')!r}, "
                f"expected {SCHEMA_VERSION!r}"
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
            arrays = {}
            for domain in domains:
                key = f"{sample_id}|{domain}"
                if key not in data_files:
                    raise ContractError(
                        f"bundle {path} is missing array {key!r} declared in metadata"
                    )
                arrays[domain] = np.array(data[key])
            records.append(
                SampleRecord(
                    sample_id=sample_id,
                    precision=precision,
                    arrays=arrays,
                    hashes=dict(hashes) if hashes is not None else {},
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
