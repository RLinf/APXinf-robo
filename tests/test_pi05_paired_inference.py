"""CPU contract tests for real-checkpoint PI0.5 pairing.

The policy loader and policy object are fakes here. These tests verify argument
routing, fail-closed asset checks, exact sample/noise identity and report shape;
they do not claim real-checkpoint or CUDA execution.
"""

from __future__ import annotations

import gc
import hashlib
import importlib.util
import json
import pickle
import struct
import sys
import weakref
import zipfile
from pathlib import Path

import numpy as np
import pytest
from _require import needs_apxinf

from apxinf_robo.cli import eval_libero
from apxinf_robo.precision_compare import (
    ComparisonContract,
    ContractError,
    SampleRecord,
    arrays_from_result,
    checkpoint_manifest,
    compare_outputs,
    engine_precision,
    load_paired_samples,
    repeatability_block,
    resolve_published_run,
    validate_noise,
    verify_noise_echo,
)


def contract() -> ComparisonContract:
    return ComparisonContract()


def _write_assets(root: Path) -> tuple[Path, Path, Path, Path]:
    model = root / "model"
    model.mkdir()
    config = {
        "type": "pi05",
        "chunk_size": 50,
        "max_action_dim": 32,
        "output_features": {"action": {"shape": [7]}},
    }
    (model / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (model / "model.safetensors").write_bytes(b"tiny-checkpoint")
    tokenizer = model / "tokenizer.model"
    tokenizer.write_bytes(b"tiny-tokenizer")
    stats = model / "norm_stats.json"
    stats.write_text(
        json.dumps(
            {
                "norm_stats": {
                    "actions": {
                        "q01": [-1.0] * 7,
                        "q99": [1.0] * 7,
                        "mean": [0.0] * 7,
                        "std": [1.0] * 7,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    return model, model / "model.safetensors", tokenizer, stats


def _write_pair(root: Path) -> tuple[Path, Path]:
    observations = root / "observations"
    observations.mkdir(parents=True)
    noise = {}
    for index, sample_id in enumerate(("s0", "s1", "s2")):
        np.savez(
            observations / f"{sample_id}.npz",
            **{
                "observation/image": np.full((8, 8, 3), index, dtype=np.uint8),
                "observation/wrist_image": np.full(
                    (8, 8, 3), index + 1, dtype=np.uint8
                ),
                "observation/state": np.arange(7, dtype=np.float32),
                "prompt": np.asarray("pick up the bowl"),
            },
        )
        noise[sample_id] = np.full((50, 32), index + 1, dtype=np.float32)
    bank = root / "noise.npz"
    np.savez(bank, **noise)
    return observations, bank


def _load_pair(root: Path):
    observations, bank = _write_pair(root)
    return load_paired_samples(
        observations,
        bank,
        ["s0", "s1", "s2"],
        image_keys=("observation/image", "observation/wrist_image"),
        state_key="observation/state",
        prompt_key="prompt",
        state_dim=7,
        horizon=50,
        model_action_dim=32,
    )


def test_precision_aliases() -> None:
    assert engine_precision("bf16") == "bf16"
    assert engine_precision("int8_dynamic") == "int8"
    assert engine_precision("fp8_static") == "fp8"
    with pytest.raises(ContractError, match="unsupported precision"):
        engine_precision("int8_dynamic_wrong")


def test_libero_observation_contract(tmp_path: Path) -> None:
    samples = _load_pair(tmp_path)
    assert [sample.sample_id for sample in samples] == ["s0", "s1", "s2"]
    assert set(samples[0].observation) == {
        "observation/image",
        "observation/wrist_image",
        "observation/state",
        "prompt",
    }


def test_checkpoint_loading_arguments(tmp_path: Path, monkeypatch) -> None:
    model, checkpoint, tokenizer, stats = _write_assets(tmp_path)
    captured = {}

    def fake_load(model_dir, **kwargs):
        captured.update(model_dir=model_dir, **kwargs)
        return object()

    monkeypatch.setattr("apxinf_robo.engine.load_policy", fake_load)
    eval_libero.load_pi05_libero_policy(
        model,
        precision="int8",
        tokenizer_path=tokenizer,
        norm_stats=stats,
        checkpoint=checkpoint,
        seed=11,
    )
    assert captured["precision"] == "int8"
    assert captured["action_dim"] == 7
    assert captured["image_keys"] == (
        "observation/image",
        "observation/wrist_image",
    )
    assert captured["state_key"] == "observation/state"
    assert captured["prompt_key"] == "prompt"
    assert captured["tokenizer_path"] == tokenizer
    assert captured["norm_stats"] == stats
    assert captured["seed"] == 11
    for omitted in (
        "norm_key",
        "action_horizon",
        "num_views",
        "discrete_state",
        "calibration",
        "tactics",
        "num_flow_steps",
        "flow_start_time",
    ):
        assert omitted not in captured

    captured.clear()
    eval_libero.load_pi05_libero_policy(
        model,
        precision="bf16",
        action_dim=0,
        norm_key="actions",
        action_horizon=50,
        num_views=2,
        discrete_state=False,
    )
    assert captured["action_dim"] is None
    assert captured["norm_key"] == "actions"
    assert captured["action_horizon"] == 50
    assert captured["num_views"] == 2
    assert captured["discrete_state"] is False


@needs_apxinf
def test_normalization_fail_closed(tmp_path: Path) -> None:
    model, _, _, stats = _write_assets(tmp_path)
    stats.unlink()
    with pytest.raises(ContractError, match="identity passthrough"):
        checkpoint_manifest(model)


@needs_apxinf
def test_tokenizer_identity(tmp_path: Path) -> None:
    model, _, tokenizer, _ = _write_assets(tmp_path)
    manifest = checkpoint_manifest(model)
    assert manifest["norm_stats_path"] == str((model / "norm_stats.json").resolve())
    assert manifest["files"]["tokenizer"]["path"] == str(tokenizer.resolve())
    assert (
        manifest["files"]["tokenizer"]["sha256"]
        == hashlib.sha256(tokenizer.read_bytes()).hexdigest()
    )


def _write_safetensors(path: Path, tensors: dict[str, list[float]]) -> Path:
    header: dict[str, object] = {}
    chunks: list[bytes] = []
    offset = 0
    for name, values in tensors.items():
        array = np.asarray(values, dtype=np.float32)
        raw = array.tobytes()
        header[name] = {
            "dtype": "F32",
            "shape": list(array.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    header_bytes = json.dumps(header).encode("utf-8")
    path.write_bytes(
        struct.pack("<Q", len(header_bytes)) + header_bytes + b"".join(chunks)
    )
    return path


def _write_metadata_pt(path: Path, payload: dict) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("metadata/data.pkl", pickle.dumps(payload, protocol=2))
        archive.writestr("metadata/version", "3\n")
    return path


@needs_apxinf
def test_lerobot_sidecar_normalization_keeps_norm_stats_path_none(
    tmp_path: Path,
) -> None:
    """Real LeRobot processor dir (omitting max_action_dim) passes preflight with norm_stats_path=None."""
    model = tmp_path / "lerobot_model"
    model.mkdir()
    (model / "model.safetensors").write_bytes(b"tiny-checkpoint")
    (model / "tokenizer.model").write_bytes(b"tiny-tokenizer")
    # Real LeRobot configs frequently omit max_action_dim (Rust Pi05Config defaults to 32).
    (model / "config.json").write_text(
        json.dumps(
            {
                "type": "pi05",
                "chunk_size": 50,
                "input_features": {
                    "observation.images.image": {"type": "VISUAL", "shape": [3, 256, 256]},
                    "observation.state": {"type": "STATE", "shape": [7]},
                },
                "output_features": {"action": {"type": "ACTION", "shape": [7]}},
            }
        ),
        encoding="utf-8",
    )
    norm_map = {"VISUAL": "IDENTITY", "STATE": "MEAN_STD", "ACTION": "MEAN_STD"}
    pre_file = "policy_preprocessor_step_2_normalizer_processor.safetensors"
    post_file = "policy_postprocessor_step_0_unnormalizer_processor.safetensors"
    (model / "policy_preprocessor.json").write_text(
        json.dumps(
            {
                "name": "policy_preprocessor",
                "steps": [
                    {
                        "registry_name": "normalizer_processor",
                        "state_file": pre_file,
                        "config": {
                            "eps": 1e-8,
                            "features": {
                                "observation.state": {"type": "STATE", "shape": [7]},
                                "action": {"type": "ACTION", "shape": [7]},
                            },
                            "norm_map": norm_map,
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (model / "policy_postprocessor.json").write_text(
        json.dumps(
            {
                "name": "policy_postprocessor",
                "steps": [
                    {
                        "registry_name": "unnormalizer_processor",
                        "state_file": post_file,
                        "config": {
                            "eps": 1e-8,
                            "features": {"action": {"type": "ACTION", "shape": [7]}},
                            "norm_map": norm_map,
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    _write_safetensors(
        model / pre_file,
        {
            "observation.state.mean": [0.0] * 7,
            "observation.state.std": [1.0] * 7,
            "action.mean": [0.0] * 7,
            "action.std": [1.0] * 7,
        },
    )
    sidecar = _write_safetensors(
        model / post_file,
        {"action.mean": [0.0] * 7, "action.std": [1.0] * 7},
    )

    manifest = checkpoint_manifest(model)
    assert manifest["model_action_dim"] == 32
    assert manifest["action_horizon"] == 50
    assert manifest["norm_stats_path"] is None
    assert manifest["files"]["normalization"]["path"] == str(sidecar.resolve())
    assert (
        manifest["files"]["normalization"]["sha256"]
        == hashlib.sha256(sidecar.read_bytes()).hexdigest()
    )


@needs_apxinf
def test_openpi_pytorch_manifest_ignores_stray_config_and_missing_tokenizer_raises_contract_error(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.delenv("APXINF_TOKENIZER", raising=False)
    model = tmp_path / "openpi_model"
    model.mkdir()
    (model / "model.safetensors").write_bytes(b"tiny-openpi")
    (model / "tokenizer.model").write_bytes(b"tiny-tokenizer")
    # Stray invalid config.json must be ignored when metadata.pt defines OPENPI_PYTORCH.
    (model / "config.json").write_text("{not valid json", encoding="utf-8")
    _write_metadata_pt(
        model / "metadata.pt",
        {
            "config": {
                "model": {"action_dim": 32, "action_horizon": 50, "pi05": True},
                "data": {"assets": {"asset_id": "libero-asset"}},
            }
        },
    )
    stats = model / "assets" / "libero-asset" / "norm_stats.json"
    stats.parent.mkdir(parents=True)
    stats.write_text(
        json.dumps(
            {
                "norm_stats": {
                    "actions": {
                        "q01": [-1.0] * 7,
                        "q99": [1.0] * 7,
                        "mean": [0.0] * 7,
                        "std": [1.0] * 7,
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    manifest = checkpoint_manifest(model)
    assert manifest["layout"] == "openpi_pytorch"
    assert manifest["norm_stats_path"] == str(stats.resolve())
    assert "config" not in manifest["files"]

    # Missing tokenizer raises ContractError (not raw CheckpointError).
    (model / "tokenizer.model").unlink()
    with pytest.raises(ContractError, match="tokenizer"):
        checkpoint_manifest(model)


def test_noise_shape() -> None:
    with pytest.raises(ContractError, match="noise shape"):
        validate_noise(
            np.zeros((50, 7), dtype=np.float32), horizon=50, model_action_dim=32
        )


def test_noise_finite_values() -> None:
    noise = np.zeros((50, 32), dtype=np.float32)
    noise[0, 0] = np.inf
    with pytest.raises(ContractError, match="NaN or Inf"):
        validate_noise(noise, horizon=50, model_action_dim=32)


def test_sample_id_alignment(tmp_path: Path) -> None:
    observations, bank = _write_pair(tmp_path)
    with pytest.raises(ContractError, match="duplicates"):
        load_paired_samples(
            observations,
            bank,
            ["s0", "s0"],
            image_keys=("observation/image", "observation/wrist_image"),
            state_key="observation/state",
            prompt_key="prompt",
            state_dim=7,
            horizon=50,
            model_action_dim=32,
        )


def test_observation_hash_alignment(tmp_path: Path) -> None:
    first = _load_pair(tmp_path / "first")[0]
    second = _load_pair(tmp_path / "second")[0]
    assert first.observation_sha256 == second.observation_sha256


def test_noise_hash_alignment(tmp_path: Path) -> None:
    first = _load_pair(tmp_path / "first")[0]
    second = _load_pair(tmp_path / "second")[0]
    assert first.noise_sha256 == second.noise_sha256


def test_same_precision_repeatability() -> None:
    actions = np.zeros((50, 7), dtype=np.float32)
    normalized = np.zeros((50, 32), dtype=np.float32)
    base = [
        SampleRecord(
            "s0",
            "bf16",
            arrays_from_result(
                {"actions": actions, "normalized_actions": normalized}, contract()
            ),
            hashes={"observation": "o", "noise": "n"},
        )
    ]
    candidate = [
        SampleRecord(
            "s0",
            "bf16",
            arrays_from_result(
                {"actions": actions, "normalized_actions": normalized}, contract()
            ),
            hashes={"observation": "o", "noise": "n"},
        )
    ]
    block = repeatability_block(
        base,
        candidate,
        ComparisonContract(baseline_precision="bf16", candidate_precision="bf16"),
    )
    assert block["max_abs"] == 0.0
    assert block["samples"][0]["domains"]["policy_actions"]["mae"] == 0.0
    assert block["samples"][0]["domains"]["normalized_model"]["rmse"] == 0.0


def test_all_nan_repeatability_fails_closed(tmp_path: Path) -> None:
    actions = np.full((50, 7), np.nan, dtype=np.float32)
    normalized = np.full((50, 32), np.nan, dtype=np.float32)
    arrays = arrays_from_result(
        {"actions": actions, "normalized_actions": normalized}, contract()
    )
    base = [
        SampleRecord("s0", "bf16", arrays, hashes={"observation": "o", "noise": "n"})
    ]
    candidate = [
        SampleRecord("s0", "bf16", arrays, hashes={"observation": "o", "noise": "n"})
    ]
    same = ComparisonContract(baseline_precision="bf16", candidate_precision="bf16")
    block = repeatability_block(base, candidate, same)
    assert block["max_abs"] is None
    assert block["samples"][0]["max_abs"] is None

    report = compare_outputs(base, candidate, same)
    report["repeatability"] = block
    cli = _compare_cli()
    args = cli.build_parser().parse_args(
        [
            "run",
            "--model-dir",
            "unused",
            "--observations",
            "unused",
            "--sample-ids",
            "s0",
            "--noise",
            "unused.npz",
            "--precisions",
            "bf16,bf16",
            "--repeatability-max-abs",
            "1e-5",
            "--out",
            str(tmp_path / "report"),
        ]
    )
    assert not hasattr(args, "action_horizon")
    assert cli._finish(report, args) == cli.EXIT_GATE
    gates = json.loads((tmp_path / "report" / "report.json").read_text())["gates"]
    assert "missing_repeatability_max_abs" in gates["reasons"]


def test_baseline_candidate_outputs() -> None:
    base_actions = np.zeros((50, 7), dtype=np.float32)
    cand_actions = base_actions.copy()
    cand_actions[:5, :3] = 0.25
    normalized = np.zeros((50, 32), dtype=np.float32)
    base = [
        SampleRecord(
            "s0",
            "bf16",
            arrays_from_result(
                {"actions": base_actions, "normalized_actions": normalized}, contract()
            ),
            hashes={"observation": "o", "noise": "n"},
        )
    ]
    candidate = [
        SampleRecord(
            "s0",
            "int8_dynamic",
            arrays_from_result(
                {"actions": cand_actions, "normalized_actions": normalized}, contract()
            ),
            hashes={"observation": "o", "noise": "n"},
        )
    ]
    report = compare_outputs(base, candidate, contract())
    sample = report["samples"][0]
    prefix = sample["domains"]["policy_actions"]["slices"]["executed_prefix"]
    suffix = sample["domains"]["policy_actions"]["slices"]["unused_suffix"]
    assert prefix["mae"] == pytest.approx(3.0 / 7.0 * 0.25)
    assert prefix["rmse"] == pytest.approx((3.0 / 7.0) ** 0.5 * 0.25)
    assert prefix["max_abs"] == pytest.approx(0.25)
    assert suffix["mae"] == 0.0
    assert (
        len(
            sample["domains"]["policy_actions"]["slices"]["full_horizon"]["per_dim_mae"]
        )
        == 7
    )
    assert sample["gripper"]["slices"]["executed_prefix"]["disagreement_rate"] == 0.0


def test_action_domain_shapes() -> None:
    result = {
        "actions": np.zeros((50, 7), dtype=np.float32),
        "normalized_actions": np.zeros((50, 32), dtype=np.float32),
    }
    arrays = arrays_from_result(result, contract())
    assert arrays["policy_actions"].shape == (50, 7)
    assert arrays["normalized_model"].shape == (50, 32)
    with pytest.raises(ContractError, match="normalized_model shape"):
        arrays_from_result(
            {
                "actions": result["actions"],
                "normalized_actions": np.zeros((50, 7), dtype=np.float32),
            },
            contract(),
        )


def test_noise_echo_is_checked() -> None:
    noise = np.zeros((50, 32), dtype=np.float32)
    assert verify_noise_echo({"noise": noise.copy()}, noise)
    changed = noise.copy()
    changed[0, 0] = 1.0
    with pytest.raises(ContractError, match="differs"):
        verify_noise_echo({"noise": changed}, noise)


def _compare_cli():
    if "compare_cli" in sys.modules:
        return sys.modules["compare_cli"]
    repo = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "compare_cli", repo / "scripts" / "compare_pi05_precision.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["compare_cli"] = module
    spec.loader.exec_module(module)
    return module


@needs_apxinf
def test_run_command_pairs_fake_policies(tmp_path: Path, monkeypatch) -> None:
    cli = _compare_cli()
    model, _, tokenizer, stats = _write_assets(tmp_path)
    observations, bank = _write_pair(tmp_path)

    class FakePolicy:
        def __init__(self, label, *, bad_metadata: bool = False):
            self.label = label
            self.metadata = {
                "model_type": "pi05",
                "action_horizon": 50,
                "model_action_dim": 32,
                "action_dim": 7,
                "model_variant": "wrong_variant" if bad_metadata else label,
                "normalization": {"action": "mean_std/resolved"},
            }

        def infer(self, observation, noise=None):
            actions = np.zeros((50, 7), dtype=np.float32)
            if self.label == "int8_dynamic":
                actions[:5, :3] = 0.125
            return {
                "actions": actions,
                "normalized_actions": np.zeros((50, 32), dtype=np.float32),
                "noise": noise.copy(),
            }

        def close(self):
            pass

    def fake_load(model_dir, **kwargs):
        label = {"int8": "int8_dynamic", "bf16": "bf16"}[kwargs["precision"]]
        return FakePolicy(label)

    monkeypatch.setattr(eval_libero, "load_pi05_libero_policy", fake_load)
    monkeypatch.setattr(
        cli, "_runtime_manifest", lambda *_args, **_kwargs: {"python": "test"}
    )
    parser = cli.build_parser()
    common = [
        "run",
        "--model-dir",
        str(model),
        "--observations",
        str(observations),
        "--sample-ids",
        "s0,s1,s2",
        "--noise",
        str(bank),
        "--tokenizer",
        str(tokenizer),
        "--norm-stats",
        str(stats),
    ]
    paired = parser.parse_args(
        [
            *common,
            "--precisions",
            "bf16,int8_dynamic",
            "--out",
            str(tmp_path / "paired"),
        ]
    )
    assert cli.cmd_run(paired) == cli.EXIT_OK
    report = json.loads((tmp_path / "paired" / "report.json").read_text())
    assert report["pairing"]["engine_precisions"] == ["bf16", "int8"]
    assert report["pairing"]["samples"][0]["noise_shape"] == [50, 32]
    assert report["samples"][0]["domains"]["policy_actions"]["slices"][
        "executed_prefix"
    ]["mae"] == pytest.approx(3.0 / 7.0 * 0.125)

    # Passing a .json file path to --out publishes generation bundles under its parent
    # runs/<run_id>/ directory and commits the explicit .json path as the atomic pointer.
    json_out = tmp_path / "json_target" / "custom_report.json"
    paired_json = parser.parse_args(
        [
            *common,
            "--precisions",
            "bf16,int8_dynamic",
            "--out",
            str(json_out),
        ]
    )
    assert cli.cmd_run(paired_json) == cli.EXIT_OK
    assert json_out.is_file()
    published_json = resolve_published_run(json_out)
    assert published_json.baseline_path.is_file()
    assert published_json.candidate_path.is_file()
    assert published_json.report_path.is_file()

    repeated = parser.parse_args(
        [
            *common,
            "--precisions",
            "bf16,bf16",
            "--repeatability-max-abs",
            "0",
            "--out",
            str(tmp_path / "repeated"),
        ]
    )
    assert cli.cmd_run(repeated) == cli.EXIT_OK
    repeated_report = json.loads((tmp_path / "repeated" / "report.json").read_text())
    assert repeated_report["repeatability"]["max_abs"] == 0.0

    # Non-finite repeatability bound, cross-precision repeatability flag, and invalid
    # --max-prefix-mae are all rejected in preflight with EXIT_CONTRACT (1).
    nan_repeat = parser.parse_args(
        [
            *common,
            "--precisions",
            "bf16,bf16",
            "--repeatability-max-abs",
            "nan",
            "--out",
            str(tmp_path / "nan_repeat"),
        ]
    )
    assert cli.cmd_run(nan_repeat) == cli.EXIT_CONTRACT

    cross_repeat = parser.parse_args(
        [
            *common,
            "--precisions",
            "bf16,int8_dynamic",
            "--repeatability-max-abs",
            "1e-4",
            "--out",
            str(tmp_path / "cross_repeat"),
        ]
    )
    assert cli.cmd_run(cross_repeat) == cli.EXIT_CONTRACT

    bad_mae_run = parser.parse_args(
        [
            *common,
            "--precisions",
            "bf16,int8_dynamic",
            "--max-prefix-mae",
            "-0.1",
            "--out",
            str(tmp_path / "bad_mae_run"),
        ]
    )
    assert cli.cmd_run(bad_mae_run) == cli.EXIT_CONTRACT

    # Inference exception returns EXIT_INFER (2) and closes the policy cleanly.
    closed_flags: list[bool] = []

    class FailingPolicy(FakePolicy):
        def infer(self, observation, noise=None):
            raise RuntimeError("synthetic gpu failure")

        def close(self):
            closed_flags.append(True)

    monkeypatch.setattr(
        eval_libero,
        "load_pi05_libero_policy",
        lambda model_dir, **kwargs: FailingPolicy("bf16"),
    )
    infer_fail = parser.parse_args(
        [
            *common,
            "--precisions",
            "bf16,int8_dynamic",
            "--out",
            str(tmp_path / "infer_fail"),
        ]
    )
    assert cli.cmd_run(infer_fail) == cli.EXIT_INFER
    assert closed_flags == [True]

    # Metadata contract mismatch during inference returns EXIT_CONTRACT, not EXIT_INFER.
    monkeypatch.setattr(
        eval_libero,
        "load_pi05_libero_policy",
        lambda model_dir, **kwargs: FakePolicy("bf16", bad_metadata=True),
    )
    bad_meta = parser.parse_args(
        [
            *common,
            "--precisions",
            "bf16,int8_dynamic",
            "--out",
            str(tmp_path / "bad_meta"),
        ]
    )
    assert cli.cmd_run(bad_meta) == cli.EXIT_CONTRACT


def test_mid_dump_uses_model_action_dim() -> None:
    metadata = {"action_horizon": 50, "action_dim": 7, "model_action_dim": 32}
    assert eval_libero._dump_noise_shape(metadata) == (50, 32)
    with pytest.raises(ValueError, match="model_action_dim"):
        eval_libero._dump_noise_shape({"action_horizon": 50, "action_dim": 7})


@needs_apxinf
def test_checkpoint_manifest_supports_native_flat_mean_std_state_and_sliced_32d_actions(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.delenv("APXINF_TOKENIZER", raising=False)
    # 1) Native flat directory (no config.json, no metadata.pt),
    # 2) mean/std-only state stats (valid when discrete_state=False),
    # 3) 32-dim action stats sliced to valid_action_dim=7.
    flat = tmp_path / "native_flat"
    flat.mkdir()
    (flat / "model.safetensors").write_bytes(b"weights")
    (flat / "tokenizer.model").write_bytes(b"tokenizer")
    (flat / "norm_stats.json").write_text(
        json.dumps(
            {
                "norm_stats": {
                    "state": {"mean": [0.0] * 8, "std": [1.0] * 8},
                    "actions": {
                        "q01": [-1.0] * 32,
                        "q99": [1.0] * 32,
                        "mean": [0.0] * 32,
                        "std": [1.0] * 32,
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    manifest = checkpoint_manifest(flat, discrete_state=False, valid_action_dim=7)
    assert manifest["layout"] == "native"
    assert manifest["action_horizon"] == 50
    assert manifest["model_action_dim"] == 32
    assert manifest["valid_action_dim"] == 7
    assert manifest["action_stats_width"] == 32

    # Native directory with architecture-only config.json also passes.
    (flat / "config.json").write_text(
        json.dumps(
            {
                "action_dim": 32,
                "action_horizon": 50,
                "paligemma_variant": "gemma_2b",
            }
        ),
        encoding="utf-8",
    )
    native_cfg = checkpoint_manifest(flat, discrete_state=False, valid_action_dim=7)
    assert native_cfg["layout"] == "native"
    assert "config" in native_cfg["files"]

    # External --checkpoint resolves config.json from the external checkpoint directory.
    ext_ckpt_dir = tmp_path / "external_ckpt"
    ext_ckpt_dir.mkdir()
    (ext_ckpt_dir / "model.safetensors").write_bytes(b"external-weights")
    (ext_ckpt_dir / "config.json").write_text(
        json.dumps(
            {
                "action_dim": 32,
                "action_horizon": 10,
                "paligemma_variant": "gemma_2b",
            }
        ),
        encoding="utf-8",
    )
    ext_manifest = checkpoint_manifest(
        flat,
        checkpoint=ext_ckpt_dir / "model.safetensors",
        discrete_state=False,
        horizon=10,
        valid_action_dim=7,
    )
    assert ext_manifest["action_horizon"] == 10
    assert ext_manifest["files"]["config"]["path"] == str(
        (ext_ckpt_dir / "config.json").resolve()
    )

    # Too-narrow action stats (< valid_action_dim) still fail closed.
    narrow = tmp_path / "narrow"
    narrow.mkdir()
    (narrow / "model.safetensors").write_bytes(b"weights")
    (narrow / "tokenizer.model").write_bytes(b"tokenizer")
    (narrow / "norm_stats.json").write_text(
        json.dumps(
            {
                "norm_stats": {
                    "actions": {"q01": [-1.0] * 6, "q99": [1.0] * 6},
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ContractError, match="action normalization width 6"):
        checkpoint_manifest(narrow, discrete_state=False, valid_action_dim=7)


def test_load_paired_samples_checks_manifest_hashes_and_executed_steps(
    tmp_path: Path,
) -> None:
    obs_dir = tmp_path / "captured"
    bank_path = tmp_path / "noise.npz"
    recorder = eval_libero.ObservationRecorder(
        obs_dir,
        skip=0,
        every=1,
        max_total=4,
        noise_bank=bank_path,
        noise_shape=(50, 32),
        seed=7,
    )
    images = (
        np.zeros((8, 8, 3), dtype=np.uint8),
        np.ones((8, 8, 3), dtype=np.uint8),
    )
    state = np.arange(7, dtype=np.float32)
    recorder.record(
        images=images,
        state=state,
        prompt="pick up the bowl",
        suite="libero_10",
        task_id=0,
        trial_id=0,
        replan=0,
        action_step=0,
        replan_steps=10,
        executed_steps=10,
    )
    recorder.record(
        images=images,
        state=state,
        prompt="pick up the bowl",
        suite="libero_10",
        task_id=0,
        trial_id=0,
        replan=1,
        action_step=10,
        replan_steps=10,
        executed_steps=3,
    )
    recorder.close()
    s0 = "mid-libero_10-task0-trial0-replan0000"
    s1 = "mid-libero_10-task0-trial0-replan0001"
    common = {
        "image_keys": ("observation/image", "observation/wrist_image"),
        "state_key": "observation/state",
        "prompt_key": "prompt",
        "state_dim": 7,
        "horizon": 50,
        "model_action_dim": 32,
    }

    # executed_prefix=5 rejects sample executed for 10 steps so steps 6-10 cannot be hidden.
    with pytest.raises(ContractError, match="exceeding --executed-prefix 5"):
        load_paired_samples(obs_dir, bank_path, [s0], executed_prefix=5, **common)

    # Matching executed_prefix=10 succeeds and carries executed_steps metadata.
    loaded = load_paired_samples(obs_dir, bank_path, [s0, s1], executed_prefix=10, **common)
    assert [(item.executed_steps, item.replan_steps) for item in loaded] == [
        (10, 10),
        (3, 10),
    ]

    # Tampering noise bank entry fails against manifest noise_sha256.
    bad_bank = tmp_path / "tampered_noise.npz"
    with np.load(bank_path, allow_pickle=False) as orig:
        payload = {k: np.array(orig[k]) for k in orig.files}
    payload[s0] = payload[s0] + np.float32(1.0)
    np.savez(bad_bank, **payload)
    with pytest.raises(ContractError, match="disagrees with capture manifest"):
        load_paired_samples(obs_dir, bad_bank, [s0], executed_prefix=10, **common)

    # Tampering observation file fails against manifest sha256.
    np.savez(
        obs_dir / f"{s0}.npz",
        **{
            "observation/image": np.full((8, 8, 3), 9, dtype=np.uint8),
            "observation/wrist_image": np.ones((8, 8, 3), dtype=np.uint8),
            "observation/state": state,
            "prompt": np.asarray("pick up the bowl"),
        },
    )
    with pytest.raises(ContractError, match="disagrees with capture manifest"):
        load_paired_samples(obs_dir, bank_path, [s0], executed_prefix=10, **common)


@needs_apxinf
def test_interrupted_rerun_preserves_prior_bundles_and_releases_baseline_before_candidate(
    tmp_path: Path, monkeypatch
) -> None:
    cli = _compare_cli()
    model, _, tokenizer, stats = _write_assets(tmp_path)
    observations, bank = _write_pair(tmp_path)
    cal_file = model / "calibration.json"
    cal_file.write_text('{"schema": "test-cal"}\n', encoding="utf-8")
    tactics_file = model / "tactics.json"
    tactics_file.write_text('{"schema": "test-tactics"}\n', encoding="utf-8")

    baseline_refs: list[weakref.ReferenceType] = []
    baseline_alive_at_candidate_load: list[bool] = []
    state = {"phase": "run1"}

    class TrackedPolicy:
        def __init__(self, label: str, action_value: float):
            self.label = label
            self.action_value = action_value
            self.metadata = {
                "model_type": "pi05",
                "action_horizon": 50,
                "model_action_dim": 32,
                "action_dim": 7,
                "model_variant": label,
                "normalization": {"action": "quantile/resolved"},
            }

        def infer(self, observation, noise=None):
            actions = np.full((50, 7), self.action_value, dtype=np.float32)
            return {
                "actions": actions,
                "normalized_actions": np.zeros((50, 32), dtype=np.float32),
                "noise": noise.copy(),
            }

        def close(self):
            pass

    def fake_load(model_dir, **kwargs):
        precision = kwargs["precision"]
        if precision == "bf16":
            value = 0.0 if state["phase"] == "run1" else 1.0
            policy = TrackedPolicy("bf16", value)
            baseline_refs.append(weakref.ref(policy))
            return policy
        gc.collect()
        baseline_alive_at_candidate_load.append(baseline_refs[-1]() is not None)
        if state["phase"] == "run2_fail_candidate":
            raise RuntimeError("simulated candidate OOM")
        label = {"int8": "int8_dynamic", "fp8": "fp8_static"}[precision]
        return TrackedPolicy(label, 1.0)

    monkeypatch.setattr(eval_libero, "load_pi05_libero_policy", fake_load)
    monkeypatch.setattr(
        cli, "_runtime_manifest", lambda *_args, **_kwargs: {"python": "test"}
    )

    out_dir = tmp_path / "paired_out"
    run_argv = [
        "run",
        "--model-dir",
        str(model),
        "--observations",
        str(observations),
        "--sample-ids",
        "s0",
        "--noise",
        str(bank),
        "--tokenizer",
        str(tokenizer),
        "--norm-stats",
        str(stats),
        "--precisions",
        "bf16,fp8_static",
        "--max-prefix-mae",
        "0.0",
        "--out",
        str(out_dir),
    ]
    # Run 1: baseline=0, candidate=1 -> fails gate with exit 3, releases baseline before candidate load.
    assert cli.main(run_argv) == cli.EXIT_GATE
    assert baseline_alive_at_candidate_load == [False]
    report1 = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    run1_id = report1["pairing"]["run_id"]
    assert run1_id
    # Auto-discovered calibration.json (for fp8_static) and tactics.json carry SHA-256 digests.
    resolved = report1["pairing"]["resolved_assets"]
    assert resolved["baseline"]["calibration"] is None
    assert resolved["candidate"]["calibration"]["source"] == "checkpoint_dir"
    assert (
        resolved["candidate"]["calibration"]["sha256"]
        == hashlib.sha256(cal_file.read_bytes()).hexdigest()
    )
    assert resolved["candidate"]["tactics"]["source"] == "checkpoint_dir"
    assert (
        resolved["candidate"]["tactics"]["sha256"]
        == hashlib.sha256(tactics_file.read_bytes()).hexdigest()
    )

    # Run 2 (same --out): baseline changes to 1.0, candidate fails to load -> exit 2.
    # Prior published generation MUST remain intact, so offline compare --run still exits 3.
    gen1 = resolve_published_run(out_dir)
    assert gen1.run_id == run1_id
    state["phase"] = "run2_fail_candidate"
    assert cli.main(run_argv) == cli.EXIT_INFER
    assert baseline_alive_at_candidate_load == [False, False]
    assert resolve_published_run(out_dir).run_id == run1_id
    offline_exit = cli.main(
        [
            "compare",
            "--run",
            str(out_dir),
            "--max-prefix-mae",
            "0.0",
            "--out",
            str(tmp_path / "offline_after_fail"),
        ]
    )
    assert offline_exit == cli.EXIT_GATE

    # Run 3 to a separate directory with explicit --calibration / --tactics produces
    # a new run_id and hashes the explicit assets; mixing bundles across runs fails with exit 1.
    explicit_cal = tmp_path / "explicit_cal.json"
    explicit_cal.write_text('{"schema": "explicit-cal"}\n', encoding="utf-8")
    explicit_tactics = tmp_path / "explicit_tactics.json"
    explicit_tactics.write_text('{"schema": "explicit-tactics"}\n', encoding="utf-8")
    state["phase"] = "run3"
    out_dir3 = tmp_path / "paired_out3"
    assert (
        cli.main(
            [
                *run_argv[:-1],
                str(out_dir3),
                "--calibration",
                str(explicit_cal),
                "--tactics",
                str(explicit_tactics),
            ]
        )
        == cli.EXIT_OK
    )
    gen3 = resolve_published_run(out_dir3)
    report3 = json.loads((out_dir3 / "report.json").read_text(encoding="utf-8"))
    resolved3 = report3["pairing"]["resolved_assets"]["candidate"]
    assert resolved3["calibration"]["source"] == "explicit"
    assert (
        resolved3["calibration"]["sha256"]
        == hashlib.sha256(explicit_cal.read_bytes()).hexdigest()
    )
    assert resolved3["tactics"]["source"] == "explicit"
    assert (
        resolved3["tactics"]["sha256"]
        == hashlib.sha256(explicit_tactics.read_bytes()).hexdigest()
    )
    assert (
        cli.main(
            [
                "compare",
                "--baseline",
                str(gen3.baseline_path),
                "--candidate",
                str(gen1.candidate_path),
                "--baseline-precision",
                "bf16",
                "--candidate-precision",
                "fp8_static",
                "--max-prefix-mae",
                "0.0",
                "--out",
                str(tmp_path / "mixed_runs"),
            ]
        )
        == cli.EXIT_CONTRACT
    )


@needs_apxinf
def test_atomic_run_publication_fault_injection_at_every_step(
    tmp_path: Path, monkeypatch
) -> None:
    import os as os_mod

    cli = _compare_cli()
    model, _, tokenizer, stats = _write_assets(tmp_path)
    observations, bank = _write_pair(tmp_path)
    state = {"baseline_value": 0.0, "candidate_value": 1.0}

    class PairPolicy:
        def __init__(self, label: str, value: float):
            self.value = value
            self.metadata = {
                "model_type": "pi05",
                "action_horizon": 50,
                "model_action_dim": 32,
                "action_dim": 7,
                "model_variant": label,
                "normalization": {"action": "quantile/resolved"},
            }

        def infer(self, observation, noise=None):
            return {
                "actions": np.full((50, 7), self.value, dtype=np.float32),
                "normalized_actions": np.zeros((50, 32), dtype=np.float32),
                "noise": noise.copy(),
            }

        def close(self):
            pass

    def fake_load(model_dir, **kwargs):
        if kwargs["precision"] == "bf16":
            return PairPolicy("bf16", state["baseline_value"])
        return PairPolicy("int8_dynamic", state["candidate_value"])

    monkeypatch.setattr(eval_libero, "load_pi05_libero_policy", fake_load)
    monkeypatch.setattr(
        cli, "_runtime_manifest", lambda *_args, **_kwargs: {"python": "test"}
    )

    out_dir = tmp_path / "atomic_pub"
    run_argv = [
        "run",
        "--model-dir",
        str(model),
        "--observations",
        str(observations),
        "--sample-ids",
        "s0",
        "--noise",
        str(bank),
        "--tokenizer",
        str(tokenizer),
        "--norm-stats",
        str(stats),
        "--precisions",
        "bf16,int8_dynamic",
        "--max-prefix-mae",
        "0.0",
        "--out",
        str(out_dir),
    ]

    # Generation 1: failing pair (MAE=1.0 > 0.0 -> EXIT_GATE).
    assert cli.main(run_argv) == cli.EXIT_GATE
    gen1 = resolve_published_run(out_dir)
    assert gen1.report["gates"]["status"] == "failed"
    assert (
        cli.main(
            [
                "compare",
                "--run",
                str(out_dir),
                "--max-prefix-mae",
                "0.0",
                "--out",
                str(tmp_path / "cmp_gen1"),
            ]
        )
        == cli.EXIT_GATE
    )

    # Switch to a passing pair (MAE=0.0) and inject a failure at each publication step.
    state["baseline_value"] = 1.0
    state["candidate_value"] = 1.0

    def assert_reader_sees_complete_gen1(tag: str) -> None:
        published = resolve_published_run(out_dir)
        assert published.run_id == gen1.run_id
        assert published.report["gates"]["status"] == "failed"
        assert (
            cli.main(
                [
                    "compare",
                    "--run",
                    str(out_dir),
                    "--max-prefix-mae",
                    "0.0",
                    "--out",
                    str(tmp_path / f"cmp_after_{tag}"),
                ]
            )
            == cli.EXIT_GATE
        )
        # No partial orphan generation directory left behind.
        assert sorted(p.name for p in (out_dir / "runs").iterdir()) == [gen1.run_id]

    real_save_bundle = cli.save_bundle
    real_write_text = cli._write_text_fsync
    real_replace = os_mod.replace

    # Step 1 & Step 2: fail 1st save_bundle (baseline), then 2nd save_bundle (candidate).
    for target_call in (1, 2):
        count = {"n": 0}

        def fail_save_bundle(*args, _target=target_call, _count=count, **kwargs):
            _count["n"] += 1
            if _count["n"] == _target:
                raise OSError(f"injected save_bundle failure #{_target}")
            return real_save_bundle(*args, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(cli, "save_bundle", fail_save_bundle)
            assert cli.main(run_argv) == cli.EXIT_INFER
        assert_reader_sees_complete_gen1(f"save_bundle_{target_call}")

    # Step 3 & Step 4: fail archived report write, then pointer temp write.
    for target_call in (1, 2):
        count = {"n": 0}

        def fail_write_text(*args, _target=target_call, _count=count, **kwargs):
            _count["n"] += 1
            if _count["n"] == _target:
                raise OSError(f"injected report write failure #{_target}")
            return real_write_text(*args, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(cli, "_write_text_fsync", fail_write_text)
            assert cli.main(run_argv) == cli.EXIT_INFER
        assert_reader_sees_complete_gen1(f"write_text_{target_call}")

    # Step 5: fail final atomic pointer os.replace(pointer_tmp, report.json).
    def fail_pointer_replace(src, dst):
        if Path(dst) == out_dir / "report.json":
            raise OSError("injected pointer replace failure")
        return real_replace(src, dst)

    with monkeypatch.context() as mp:
        mp.setattr(cli.os, "replace", fail_pointer_replace)
        assert cli.main(run_argv) == cli.EXIT_INFER
    assert_reader_sees_complete_gen1("pointer_replace")

    # Unfaulted rerun commits Generation 2 atomically: report and compare --run both pass.
    assert cli.main(run_argv) == cli.EXIT_OK
    gen2 = resolve_published_run(out_dir)
    assert gen2.run_id != gen1.run_id
    assert gen2.report["gates"]["status"] == "passed"
    assert (
        cli.main(
            [
                "compare",
                "--run",
                str(out_dir),
                "--max-prefix-mae",
                "0.0",
                "--out",
                str(tmp_path / "cmp_gen2"),
            ]
        )
        == cli.EXIT_OK
    )
