"""CPU-only contract tests for the cross-precision comparator.

Everything here runs in a couple of seconds with NumPy alone: the comparator's whole
job is arithmetic over two aligned arrays, so the interesting cases are shape/identity
mistakes, non-finite values, the executed-prefix versus suffix split, padding
isolation, and the sign-class boundaries of the gripper command -- not model weights.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from apxinf_robo.precision_compare import (
    ComparisonContract,
    ContractError,
    SampleRecord,
    arrays_from_result,
    compare_outputs,
    evaluate_gates,
    load_bundle,
    repeatability_block,
    resolve_published_run,
    save_bundle,
    sign_class,
    validate_contract,
    validate_policy_metadata,
    write_report,
)

REPO = Path(__file__).resolve().parents[1]


def contract(**overrides) -> ComparisonContract:
    values = {"horizon": 4, "executed_prefix": 2, "full_action_dim": 10, "valid_action_dim": 7, "gripper_dim": 6}
    values.update(overrides)
    return ComparisonContract(**values)


def record(sample_id: str, precision: str, actions: np.ndarray, **hashes) -> SampleRecord:
    return SampleRecord(sample_id=sample_id, precision=precision, arrays={"policy_actions": actions}, hashes=hashes)


def pair(actions: np.ndarray, candidate: np.ndarray | None = None, **kwargs):
    base = [record("s0", "bf16", actions, observation="o", noise="n")]
    cand = [record("s0", "int8_dynamic", actions if candidate is None else candidate, observation="o", noise="n")]
    return compare_outputs(base, cand, contract(**kwargs))


def test_identical_actions_pass_with_zero_error() -> None:
    actions = np.arange(4 * 7, dtype=np.float32).reshape(4, 7) * 1e-3
    report = pair(actions)
    assert report["status"] == "ok"
    assert report["metric_domain"] == "policy_actions"
    assert report["domains"]["policy_actions"]["slices"]["executed_prefix"]["mae"] == 0.0
    assert evaluate_gates(report, max_prefix_mae=0.0)["status"] == "passed"


def test_prefix_and_suffix_are_reported_separately() -> None:
    actions = np.zeros((4, 7), dtype=np.float32)
    candidate = actions.copy()
    candidate[2:, :] = 0.5
    report = pair(actions, candidate)
    slices = report["domains"]["policy_actions"]["slices"]
    assert slices["executed_prefix"]["mae"] == 0.0
    assert slices["unused_suffix"]["mae"] == pytest.approx(0.5)
    assert slices["full_horizon"]["mae"] == pytest.approx(0.25)


def test_control_groups_split_translation_rotation_gripper() -> None:
    base = np.zeros((4, 7), dtype=np.float32)
    cand = base.copy()
    cand[:, 0:3] = 1.0
    cand[:, 3:6] = 0.5
    cand[:, 6] = 0.25
    report = pair(base, cand)
    groups = report["domains"]["policy_actions"]["slices"]["executed_prefix"]["groups"]
    assert groups["translation_command"]["dims"] == [0, 3]
    assert groups["translation_command"]["mae"] == pytest.approx(1.0)
    assert groups["rotation_command"]["mae"] == pytest.approx(0.5)
    assert groups["gripper_command"]["mae"] == pytest.approx(0.25)
    assert set(groups) == {"translation_command", "rotation_command", "gripper_command"}


def test_real_horizon_and_padding_width() -> None:
    """The shapes a real PI0.5 chunk uses: H=50, 32-wide model space, 7 valid dims."""
    rng = np.random.default_rng(0)
    base = rng.standard_normal((50, 32)).astype(np.float32) * 0.01
    cand = base.copy()
    cand[0:5, 0:3] += 0.2  # executed prefix, translation
    cand[:, 7:] += 5.0  # padding only
    report = compare_outputs(
        [SampleRecord("s0", "bf16", {"normalized_model": base})],
        [SampleRecord("s0", "int8_dynamic", {"normalized_model": cand})],
        ComparisonContract(horizon=50, executed_prefix=5, full_action_dim=32, valid_action_dim=7),
    )
    block = report["domains"]["normalized_model"]
    assert block["slices"]["executed_prefix"]["rows"] == [0, 5]
    assert block["slices"]["unused_suffix"]["rows"] == [5, 50]
    assert block["slices"]["full_horizon"]["rows"] == [0, 50]
    assert block["slices"]["executed_prefix"]["groups"]["translation_command"]["mae"] == pytest.approx(
        0.2, rel=1e-6
    )
    assert block["slices"]["unused_suffix"]["groups"]["translation_command"]["mae"] == pytest.approx(0.0)
    assert block["padding"]["count"] == 25
    assert block["padding"]["max_abs"] == pytest.approx(5.0)
    assert len(block["slices"]["full_horizon"]["per_dim_mae"]) == 7


def test_padding_differences_never_leak_into_valid_metrics() -> None:
    base = np.zeros((4, 10), dtype=np.float32)
    cand = base.copy()
    cand[:, 7:] = 9.0
    report = compare_outputs(
        [SampleRecord("s0", "bf16", {"normalized_model": base})],
        [SampleRecord("s0", "int8_dynamic", {"normalized_model": cand})],
        contract(),
    )
    block = report["domains"]["normalized_model"]
    assert block["slices"]["executed_prefix"]["mae"] == 0.0
    assert block["padding"] == {"dims": [7, 10], "count": 3, "max_abs": 9.0, "non_finite": 0}
    assert report["domains"]["policy_actions"] is None


def test_missing_domain_is_null_not_zero() -> None:
    report = pair(np.zeros((4, 7), dtype=np.float32))
    assert report["domains"]["normalized_model"] is None
    assert report["domains"]["env_step_actions"] is None


def test_non_finite_candidate_fails_closed_even_with_finite_metrics() -> None:
    base = np.zeros((4, 7), dtype=np.float32)
    cand = base.copy()
    cand[3, 0] = np.nan
    report = pair(base, cand)
    assert report["status"] == "failed"
    assert report["samples"][0]["status"] == "non_finite"
    gate = evaluate_gates(report, max_prefix_mae=1.0)
    assert gate["status"] == "failed"
    assert gate["reasons"] == ["report_not_ok"]


def test_unmeasured_metrics_serialise_as_null_not_nan(tmp_path: Path) -> None:
    base = np.zeros((4, 7), dtype=np.float32)
    cand = np.full((4, 7), np.nan, dtype=np.float32)
    report = pair(base, cand)
    prefix = report["domains"]["policy_actions"]["slices"]["executed_prefix"]
    assert prefix["n"] == 0
    assert prefix["non_finite"] == 2 * 7
    assert prefix["mae"] is None
    write_report(report, tmp_path / "report.json")
    loaded = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert loaded["domains"]["policy_actions"]["slices"]["executed_prefix"]["mae"] is None
    with pytest.raises(ValueError):
        write_report({"bad": float("nan")}, tmp_path / "bad.json")


@pytest.mark.parametrize(
    "base_value,cand_value,disagrees",
    [
        (-0.01, 0.01, True),
        (0.01, -0.01, True),
        (0.0, -0.0, False),
        (-0.0, 0.0, False),
        (0.0, 1e-9, True),
        (0.5, 0.25, False),
    ],
)
def test_gripper_sign_classes(base_value: float, cand_value: float, disagrees: bool) -> None:
    base = np.zeros((4, 7), dtype=np.float32)
    cand = base.copy()
    base[:, 6] = base_value
    cand[:, 6] = cand_value
    report = pair(base, cand)
    rate = report["gripper"]["slices"]["executed_prefix"]["disagreement_rate"]
    assert rate == (1.0 if disagrees else 0.0)


def test_gripper_classes_are_neutral_labels() -> None:
    base = np.zeros((4, 7), dtype=np.float32)
    cand = base.copy()
    base[:, 6] = [-1.0, 0.0, 1.0, 0.0]
    cand[:, 6] = [1.0, -0.0, 1.0, -1.0]
    report = pair(base, cand)
    counts = report["gripper"]["slices"]["full_horizon"]["class_counts"]
    assert counts["baseline"] == {"neg": 1, "zero": 2, "pos": 1}
    assert counts["candidate"] == {"neg": 1, "zero": 1, "pos": 2}
    assert set(counts["baseline"]) == {"neg", "zero", "pos"}


def test_sign_class_handles_negative_zero() -> None:
    values = np.array([-0.0, 0.0, -1e-9, 1e-9], dtype=np.float64)
    assert sign_class(values).tolist() == [0, 0, -1, 1]


def test_gripper_gate_flags_a_single_flip() -> None:
    base = np.zeros((4, 7), dtype=np.float32)
    cand = base.copy()
    cand[0, 6] = 0.2
    report = pair(base, cand)
    assert evaluate_gates(report, fail_on_gripper_flip=True)["status"] == "failed"
    assert evaluate_gates(report, fail_on_gripper_flip=True)["reasons"] == ["gripper_flip"]


@pytest.mark.parametrize(
    "mutate,message",
    [
        (lambda records: records[0].__setattr__("sample_id", "other"), "sample order"),
        (lambda records: records.append(records[0]), "repeats sample_id"),
        (lambda records: records[0].__setattr__("precision", "fp8_static"), "labelled"),
        (lambda records: records[0].hashes.__setitem__("noise", "different"), "input hashes differ"),
    ],
)
def test_contract_rejects_mismatches(mutate, message: str) -> None:
    base = [record("s0", "bf16", np.zeros((4, 7), dtype=np.float32), observation="o", noise="n")]
    cand = [record("s0", "int8_dynamic", np.zeros((4, 7), dtype=np.float32), observation="o", noise="n")]
    mutate(cand)
    with pytest.raises(ContractError, match=message):
        validate_contract(base, cand, contract())


def test_contract_rejects_wrong_shape_and_integer_input() -> None:
    base = [record("s0", "bf16", np.zeros((4, 6), dtype=np.float32))]
    with pytest.raises(ContractError, match="shape"):
        validate_contract(base, [record("s0", "int8_dynamic", np.zeros((4, 6), dtype=np.float32))], contract())
    ints = [record("s0", "bf16", np.zeros((4, 7), dtype=np.int32))]
    with pytest.raises(ContractError, match="dtype"):
        validate_contract(ints, ints, contract())


def test_backend_labels_are_free_form() -> None:
    base = [record("s0", "fp8_static", np.zeros((4, 7), dtype=np.float32))]
    cand = [record("s0", "w4a16", np.zeros((4, 7), dtype=np.float32))]
    report = compare_outputs(base, cand, contract(baseline_precision="fp8_static", candidate_precision="w4a16"))
    assert report["contract"]["baseline_precision"] == "fp8_static"
    assert report["contract"]["candidate_precision"] == "w4a16"


def test_bundle_round_trip(tmp_path: Path) -> None:
    actions = np.arange(4 * 7, dtype=np.float32).reshape(4, 7)
    records = [record("a", "bf16", actions, observation="o", noise="n")]
    path = tmp_path / "bundle.npz"
    save_bundle(path, records)
    restored = load_bundle(path)
    assert [r.sample_id for r in restored] == ["a"]
    assert restored[0].hashes == {"observation": "o", "noise": "n"}
    np.testing.assert_array_equal(restored[0].arrays["policy_actions"], actions)


def _cli():
    spec = importlib.util.spec_from_file_location("compare_cli", REPO / "scripts" / "compare_pi05_precision.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cli_compare_exit_codes(tmp_path: Path) -> None:
    cli = _cli()
    actions = np.zeros((4, 7), dtype=np.float32)
    save_bundle(tmp_path / "base.npz", [record("s0", "bf16", actions, observation="o", noise="n")])
    save_bundle(tmp_path / "cand.npz", [record("s0", "int8_dynamic", actions, observation="o", noise="n")])
    args = ["--horizon", "4", "--executed-prefix", "2", "--full-action-dim", "10"]
    assert cli.main(["compare", "--baseline", str(tmp_path / "base.npz"), "--candidate", str(tmp_path / "cand.npz"), "--out", str(tmp_path / "ok"), *args]) == 0

    worse = actions.copy()
    worse[:2] = 0.5
    save_bundle(tmp_path / "worse.npz", [record("s0", "int8_dynamic", worse, observation="o", noise="n")])
    assert cli.main(["compare", "--baseline", str(tmp_path / "base.npz"), "--candidate", str(tmp_path / "worse.npz"), "--out", str(tmp_path / "gate"), "--max-prefix-mae", "0.1", *args]) == 3
    assert cli.main(["compare", "--baseline", str(tmp_path / "base.npz"), "--candidate", str(tmp_path / "missing.npz"), "--out", str(tmp_path / "bad"), *args]) == 1


def test_comparator_never_imports_the_engine() -> None:
    script = (
        "import sys, apxinf_robo.precision_compare as m;"
        "assert 'apxinf' not in sys.modules and 'apxinf_py' not in sys.modules;"
        "print(m.SCHEMA_VERSION)"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script], check=False, cwd=REPO, capture_output=True, text=True
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "pi05_cross_precision_v1"


def test_contract_rejects_heterogeneous_domains_across_samples() -> None:
    actions = np.zeros((4, 7), dtype=np.float32)
    normalized = np.zeros((4, 10), dtype=np.float32)
    base = [
        SampleRecord("s0", "bf16", {"policy_actions": actions}),
        SampleRecord("s1", "bf16", {"normalized_model": normalized}),
    ]
    cand = [
        SampleRecord("s0", "int8_dynamic", {"policy_actions": actions}),
        SampleRecord("s1", "int8_dynamic", {"normalized_model": normalized}),
    ]
    with pytest.raises(ContractError, match="inconsistent action domains"):
        validate_contract(base, cand, contract())


def test_evaluate_gates_rejects_nan_negative_and_missing_domain() -> None:
    actions = np.zeros((4, 7), dtype=np.float32)
    report = pair(actions)
    nan_gate = evaluate_gates(report, max_prefix_mae=float("nan"))
    assert nan_gate["status"] == "failed"
    assert "invalid_max_prefix_mae" in nan_gate["reasons"]

    neg_gate = evaluate_gates(report, max_prefix_mae=-0.1)
    assert neg_gate["status"] == "failed"
    assert "invalid_max_prefix_mae" in neg_gate["reasons"]

    missing_domain = evaluate_gates(
        report, max_prefix_mae=0.1, domain="normalized_model"
    )
    assert missing_domain["status"] == "failed"
    assert "missing_gate_domain" in missing_domain["reasons"]


def test_repeatability_partial_nan_returns_null_max_abs() -> None:
    base_actions = np.zeros((4, 7), dtype=np.float32)
    cand_actions = base_actions.copy()
    cand_actions[0, 0] = np.nan
    same = contract(baseline_precision="bf16", candidate_precision="bf16")
    block = repeatability_block(
        [record("s0", "bf16", base_actions)],
        [record("s0", "bf16", cand_actions)],
        same,
    )
    assert block["samples"][0]["non_finite"] == 1
    assert block["samples"][0]["max_abs"] is None
    assert block["max_abs"] is None


def test_validate_policy_metadata_rejects_absent_normalization_and_unknown_label() -> None:
    valid = {
        "model_type": "pi05",
        "action_horizon": 4,
        "model_action_dim": 10,
        "action_dim": 7,
        "model_variant": "bf16",
        "normalization": {"action": "quantile/resolved"},
    }
    validate_policy_metadata(valid, report_label="bf16", contract=contract())

    with pytest.raises(ContractError, match="unsupported report precision label"):
        validate_policy_metadata(valid, report_label="bogus", contract=contract())

    for bad_norm in ("absent", "identity/resolved", "identity", "quantile/unresolved"):
        bad = {**valid, "normalization": {"action": bad_norm}}
        with pytest.raises(ContractError, match="action normalization is not resolved"):
            validate_policy_metadata(bad, report_label="bf16", contract=contract())


def test_arrays_from_result_rejects_missing_or_non_float_actions() -> None:
    normalized = np.zeros((4, 10), dtype=np.float32)
    with pytest.raises(ContractError, match="must contain actions"):
        arrays_from_result({"normalized_actions": normalized}, contract())
    with pytest.raises(ContractError, match="cannot be None"):
        arrays_from_result(
            {"actions": None, "normalized_actions": normalized}, contract()
        )
    with pytest.raises(ContractError, match="floating-point dtype"):
        arrays_from_result(
            {
                "actions": np.zeros((4, 7), dtype=np.int32),
                "normalized_actions": normalized,
            },
            contract(),
        )


def test_load_bundle_rejects_unknown_schema(tmp_path: Path) -> None:
    bad_bundle = tmp_path / "bad_schema.npz"
    np.savez(
        bad_bundle,
        meta=np.asarray(json.dumps({"schema": "other_v0", "records": []})),
    )
    with pytest.raises(ContractError, match="has schema 'other_v0'"):
        load_bundle(bad_bundle)


def test_load_bundle_and_cli_compare_reject_npy_malformed_meta_and_bad_mae(
    tmp_path: Path,
) -> None:
    cli = _cli()
    actions = np.zeros((4, 7), dtype=np.float32)
    base_bundle = tmp_path / "base.npz"
    save_bundle(base_bundle, [record("s0", "bf16", actions)])
    args = ["--horizon", "4", "--executed-prefix", "2", "--full-action-dim", "10"]

    # .npy single-array file is rejected with ContractError and CLI exit 1.
    npy_file = tmp_path / "not_npz.npy"
    np.save(npy_file, actions)
    with pytest.raises(ContractError, match="must be an .npz archive"):
        load_bundle(npy_file)
    assert (
        cli.main(
            [
                "compare",
                "--baseline",
                str(base_bundle),
                "--candidate",
                str(npy_file),
                "--out",
                str(tmp_path / "npy_out"),
                *args,
            ]
        )
        == 1
    )

    # Malformed meta payloads (list, null records, missing array) fail cleanly.
    for name, payload in (
        ("meta_list.npz", json.dumps([])),
        (
            "meta_null_records.npz",
            json.dumps({"schema": "pi05_cross_precision_v1", "records": None}),
        ),
        (
            "meta_missing_array.npz",
            json.dumps(
                {
                    "schema": "pi05_cross_precision_v1",
                    "records": [
                        {
                            "sample_id": "s0",
                            "precision": "int8_dynamic",
                            "domains": ["policy_actions"],
                        }
                    ],
                }
            ),
        ),
    ):
        corrupt = tmp_path / name
        np.savez(corrupt, meta=np.asarray(payload))
        with pytest.raises(ContractError):
            load_bundle(corrupt)
        assert (
            cli.main(
                [
                    "compare",
                    "--baseline",
                    str(base_bundle),
                    "--candidate",
                    str(corrupt),
                    "--out",
                    str(tmp_path / f"out_{name}"),
                    *args,
                ]
            )
            == 1
        )

    # Negative/NaN --max-prefix-mae fails in preflight with EXIT_CONTRACT (1).
    cand_bundle = tmp_path / "cand.npz"
    save_bundle(cand_bundle, [record("s0", "int8_dynamic", actions)])
    for bad_mae in ("-0.1", "nan"):
        assert (
            cli.main(
                [
                    "compare",
                    "--baseline",
                    str(base_bundle),
                    "--candidate",
                    str(cand_bundle),
                    "--max-prefix-mae",
                    bad_mae,
                    "--out",
                    str(tmp_path / f"bad_mae_{bad_mae}"),
                    *args,
                ]
            )
            == 1
        )

    # Empty (0-byte) bundle fails cleanly with ContractError and CLI exit 1.
    empty_bundle = tmp_path / "empty.npz"
    empty_bundle.write_bytes(b"")
    with pytest.raises(ContractError):
        load_bundle(empty_bundle)
    assert (
        cli.main(
            [
                "compare",
                "--baseline",
                str(base_bundle),
                "--candidate",
                str(empty_bundle),
                "--out",
                str(tmp_path / "empty_out"),
                *args,
            ]
        )
        == 1
    )


def test_finite_float64_overflow_fails_closed(tmp_path: Path) -> None:
    cli = _cli()
    base = np.zeros((4, 7), dtype=np.float64)
    cand = np.zeros((4, 7), dtype=np.float64)
    base[0, :] = -1e308
    cand[0, :] = 1e308
    report = pair(base, cand)
    assert report["status"] == "failed"
    assert report["samples"][0]["status"] == "non_finite"
    prefix = report["domains"]["policy_actions"]["slices"]["executed_prefix"]
    assert prefix["non_finite"] == 7
    assert prefix["mae"] is None
    assert prefix["rmse"] is None
    assert prefix["max_abs"] is None
    assert all(v is None for v in prefix["per_dim_mae"])
    gate = evaluate_gates(report, max_prefix_mae=0.0)
    assert gate["status"] == "failed"
    assert "report_not_ok" in gate["reasons"]
    assert "missing_prefix_mae" in gate["reasons"]

    save_bundle(tmp_path / "b.npz", [record("s0", "bf16", base)])
    save_bundle(tmp_path / "c.npz", [record("s0", "int8_dynamic", cand)])
    exit_code = cli.main(
        [
            "compare",
            "--baseline",
            str(tmp_path / "b.npz"),
            "--candidate",
            str(tmp_path / "c.npz"),
            "--horizon",
            "4",
            "--executed-prefix",
            "2",
            "--full-action-dim",
            "10",
            "--max-prefix-mae",
            "0.0",
            "--out",
            str(tmp_path / "overflow_out"),
        ]
    )
    assert exit_code == 3

    # Large finite differences (1e200 and 1e308) must not overflow RMSE or aggregate mean/sum.
    for scale in (1e200, 1e308):
        big_base = np.zeros((4, 7), dtype=np.float64)
        big_cand = np.full((4, 7), scale, dtype=np.float64)
        big_report = pair(big_base, big_cand)
        assert big_report["status"] == "ok"
        big_prefix = big_report["domains"]["policy_actions"]["slices"]["executed_prefix"]
        assert big_prefix["mae"] == pytest.approx(scale)
        assert big_prefix["rmse"] == pytest.approx(scale)
        assert big_prefix["bias"] == pytest.approx(scale)
        assert big_prefix["per_dim_mae"] == [pytest.approx(scale)] * 7


def test_custom_gripper_dim_aligns_group_and_sign_diagnostics() -> None:
    base = np.zeros((5, 8), dtype=np.float32)
    cand = base.copy()
    base[:, 7] = -1.0
    cand[:, 7] = 1.0
    custom = ComparisonContract(
        horizon=5,
        executed_prefix=5,
        full_action_dim=10,
        valid_action_dim=8,
        gripper_dim=7,
    )
    report = compare_outputs(
        [SampleRecord("s0", "bf16", {"policy_actions": base})],
        [SampleRecord("s0", "int8_dynamic", {"policy_actions": cand})],
        custom,
    )
    assert report["gripper"]["dim"] == 7
    assert report["gripper"]["slices"]["executed_prefix"]["disagreements"] == 5
    groups = report["domains"]["policy_actions"]["slices"]["executed_prefix"]["groups"]
    assert groups["gripper_command"]["dims"] == [7, 8]
    assert groups["gripper_command"]["mae"] == pytest.approx(2.0)
    assert groups["non_gripper_command"]["indices"] == [0, 1, 2, 3, 4, 5, 6]
    assert groups["non_gripper_command"]["mae"] == 0.0


def test_bundle_run_id_and_executed_steps_validation(tmp_path: Path) -> None:
    cli = _cli()
    actions = np.zeros((10, 7), dtype=np.float32)
    args = ["--horizon", "10", "--executed-prefix", "5", "--full-action-dim", "10"]

    save_bundle(
        tmp_path / "b_run1.npz",
        [record("s0", "bf16", actions, observation="o", noise="n")],
        run_id="run-1",
    )
    save_bundle(
        tmp_path / "c_run2.npz",
        [record("s0", "int8_dynamic", actions, observation="o", noise="n")],
        run_id="run-2",
    )
    save_bundle(
        tmp_path / "c_run1.npz",
        [record("s0", "int8_dynamic", actions, observation="o", noise="n")],
        run_id="run-1",
    )
    save_bundle(
        tmp_path / "c_no_run.npz",
        [record("s0", "int8_dynamic", actions, observation="o", noise="n")],
    )

    assert (
        cli.main(
            [
                "compare",
                "--baseline",
                str(tmp_path / "b_run1.npz"),
                "--candidate",
                str(tmp_path / "c_run1.npz"),
                "--out",
                str(tmp_path / "same_run"),
                *args,
            ]
        )
        == 0
    )
    assert (
        cli.main(
            [
                "compare",
                "--baseline",
                str(tmp_path / "b_run1.npz"),
                "--candidate",
                str(tmp_path / "c_run2.npz"),
                "--out",
                str(tmp_path / "diff_run"),
                *args,
            ]
        )
        == 1
    )
    assert (
        cli.main(
            [
                "compare",
                "--baseline",
                str(tmp_path / "b_run1.npz"),
                "--candidate",
                str(tmp_path / "c_no_run.npz"),
                "--out",
                str(tmp_path / "missing_run"),
                *args,
            ]
        )
        == 1
    )

    # Executed steps > --executed-prefix fails closed in offline compare.
    cand_shifted = actions.copy()
    cand_shifted[5:10, :] = 1.0
    save_bundle(
        tmp_path / "b_exec10.npz",
        [SampleRecord("s0", "bf16", {"policy_actions": actions}, executed_steps=10)],
        run_id="exec-run",
    )
    save_bundle(
        tmp_path / "c_exec10.npz",
        [
            SampleRecord(
                "s0", "int8_dynamic", {"policy_actions": cand_shifted}, executed_steps=10
            )
        ],
        run_id="exec-run",
    )
    assert (
        cli.main(
            [
                "compare",
                "--baseline",
                str(tmp_path / "b_exec10.npz"),
                "--candidate",
                str(tmp_path / "c_exec10.npz"),
                "--max-prefix-mae",
                "0.0",
                "--out",
                str(tmp_path / "exec_prefix5"),
                *args,
            ]
        )
        == 1
    )
    assert (
        cli.main(
            [
                "compare",
                "--baseline",
                str(tmp_path / "b_exec10.npz"),
                "--candidate",
                str(tmp_path / "c_exec10.npz"),
                "--horizon",
                "10",
                "--executed-prefix",
                "10",
                "--full-action-dim",
                "10",
                "--max-prefix-mae",
                "0.0",
                "--out",
                str(tmp_path / "exec_prefix10"),
            ]
        )
        == 3
    )


def test_cli_summary_reports_selected_gate_domain(tmp_path: Path, capsys) -> None:
    cli = _cli()
    policy_actions = np.zeros((4, 7), dtype=np.float32)
    base_norm = np.zeros((4, 10), dtype=np.float32)
    cand_norm = np.zeros((4, 10), dtype=np.float32)
    cand_norm[:2, :7] = 1.0
    save_bundle(
        tmp_path / "b.npz",
        [
            SampleRecord(
                "s0",
                "bf16",
                {"policy_actions": policy_actions, "normalized_model": base_norm},
            )
        ],
    )
    save_bundle(
        tmp_path / "c.npz",
        [
            SampleRecord(
                "s0",
                "int8_dynamic",
                {"policy_actions": policy_actions, "normalized_model": cand_norm},
            )
        ],
    )
    exit_code = cli.main(
        [
            "compare",
            "--baseline",
            str(tmp_path / "b.npz"),
            "--candidate",
            str(tmp_path / "c.npz"),
            "--horizon",
            "4",
            "--executed-prefix",
            "2",
            "--full-action-dim",
            "10",
            "--gate-domain",
            "normalized_model",
            "--max-prefix-mae",
            "0.0",
            "--out",
            str(tmp_path / "gate_domain_out"),
        ]
    )
    assert exit_code == 3
    summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert summary["metric_domain"] == "normalized_model"
    assert summary["prefix_mae"] == pytest.approx(1.0)
    assert summary["gate"]["status"] == "failed"
    assert summary["gate"]["domain"] == "normalized_model"


def test_prefix_gate_counts_only_per_sample_executed_steps() -> None:
    prefix5 = ComparisonContract(
        horizon=10,
        executed_prefix=5,
        full_action_dim=10,
        valid_action_dim=7,
        gripper_dim=6,
    )

    # Pattern 1: executed_steps=2 with diff=1 on steps 1-2 and diff=0 on steps 3-5.
    # True executed MAE is 1.0 (not diluted to 0.4), so max_prefix_mae=0.5 must fail,
    # and the two-step sample contributes exactly 2 gripper pairs.
    base_a = np.full((10, 7), -0.5, dtype=np.float32)
    cand_a = base_a.copy()
    cand_a[0:2, :] += 1.0  # steps 1-2 differ by 1.0 and flip gripper sign (-0.5 -> +0.5)
    report_a = compare_outputs(
        [SampleRecord("s_short", "bf16", {"policy_actions": base_a}, executed_steps=2)],
        [
            SampleRecord(
                "s_short", "int8_dynamic", {"policy_actions": cand_a}, executed_steps=2
            )
        ],
        prefix5,
    )
    prefix_a = report_a["domains"]["policy_actions"]["slices"]["executed_prefix"]
    assert prefix_a["rows"] == [0, 2]
    assert prefix_a["n"] == 2 * 7
    assert prefix_a["mae"] == pytest.approx(1.0)
    assert evaluate_gates(report_a, max_prefix_mae=0.5)["status"] == "failed"
    grip_a = report_a["gripper"]["slices"]["executed_prefix"]
    assert grip_a["pairs"] == 2
    assert grip_a["disagreements"] == 2
    assert grip_a["disagreement_rate"] == pytest.approx(1.0)

    # Pattern 2: executed_steps=2 with diff confined to unexecuted steps 3-5 (rows 2..4).
    # Executed prefix MAE must be 0.0 and gripper flip on rows 2..4 must not fail the gate.
    cand_unexec = base_a.copy()
    cand_unexec[2:5, :] += 1.0
    report_unexec = compare_outputs(
        [SampleRecord("s_unexec", "bf16", {"policy_actions": base_a}, executed_steps=2)],
        [
            SampleRecord(
                "s_unexec",
                "int8_dynamic",
                {"policy_actions": cand_unexec},
                executed_steps=2,
            )
        ],
        prefix5,
    )
    prefix_u = report_unexec["domains"]["policy_actions"]["slices"]["executed_prefix"]
    suffix_u = report_unexec["domains"]["policy_actions"]["slices"]["unused_suffix"]
    assert prefix_u["n"] == 2 * 7
    assert prefix_u["mae"] == 0.0
    assert suffix_u["rows"] == [2, 10]
    assert suffix_u["mae"] == pytest.approx(3.0 / 8.0)
    assert report_unexec["gripper"]["slices"]["executed_prefix"]["pairs"] == 2
    assert report_unexec["gripper"]["slices"]["executed_prefix"]["disagreements"] == 0
    assert report_unexec["gripper"]["slices"]["unused_suffix"]["disagreements"] == 3
    assert (
        evaluate_gates(
            report_unexec, max_prefix_mae=0.0, fail_on_gripper_flip=True
        )["status"]
        == "passed"
    )

    # Mixed batch: sample 0 has executed_steps=2 (diff=1 on rows 0..1, diff=5 on rows 2..4,
    # 1 gripper flip on row 0), sample 1 has executed_steps=5 (zero diff, 0 gripper flips).
    base_b = np.full((10, 7), -0.5, dtype=np.float32)
    cand_b = base_b.copy()
    cand_a_mixed = base_a.copy()
    cand_a_mixed[0:2, :6] += 1.0
    cand_a_mixed[0, 6] = 0.5  # diff 1.0 + sign flip
    cand_a_mixed[1, 6] = -1.5  # diff 1.0, same negative sign
    cand_a_mixed[2:5, :] += 5.0  # unexecuted steps must be excluded from prefix
    batch = compare_outputs(
        [
            SampleRecord("short", "bf16", {"policy_actions": base_a}, executed_steps=2),
            SampleRecord("full", "bf16", {"policy_actions": base_b}, executed_steps=5),
        ],
        [
            SampleRecord(
                "short",
                "int8_dynamic",
                {"policy_actions": cand_a_mixed},
                executed_steps=2,
            ),
            SampleRecord(
                "full", "int8_dynamic", {"policy_actions": cand_b}, executed_steps=5
            ),
        ],
        prefix5,
    )
    batch_prefix = batch["domains"]["policy_actions"]["slices"]["executed_prefix"]
    assert batch_prefix["n"] == (2 + 5) * 7
    assert batch_prefix["per_sample_rows"] == [[0, 2], [0, 5]]
    assert batch_prefix["mae"] == pytest.approx(2.0 / 7.0)
    assert batch["gripper"]["slices"]["executed_prefix"]["pairs"] == 7
    assert batch["gripper"]["slices"]["executed_prefix"]["disagreements"] == 1
    assert batch["gripper"]["slices"]["executed_prefix"]["disagreement_rate"] == pytest.approx(
        1.0 / 7.0
    )
    assert batch["samples"][0]["executed_steps"] == 2
    assert batch["samples"][0]["gripper"]["slices"]["executed_prefix"]["pairs"] == 2
    assert batch["samples"][1]["executed_steps"] == 5
    assert batch["samples"][1]["gripper"]["slices"]["executed_prefix"]["pairs"] == 5


def _run_compare_cli_subprocess(
    cli_args: list[str],
    *,
    cwd: Path = REPO,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            str(REPO / "scripts" / "compare_pi05_precision.py"),
            "compare",
            *cli_args,
        ],
        check=False,
        cwd=cwd,
        capture_output=True,
        text=True,
    )


def _publish_tiny_generation(
    cli,
    *,
    out_dir: Path,
    run_id: str,
    baseline_value: float,
    candidate_value: float,
    max_prefix_mae: float = 0.0,
) -> int:
    tiny = contract()
    base_actions = np.full((tiny.horizon, tiny.valid_action_dim), baseline_value, dtype=np.float32)
    cand_actions = np.full((tiny.horizon, tiny.valid_action_dim), candidate_value, dtype=np.float32)
    hashes = {"observation": "obs-sha", "noise": "noise-sha", "run_id": run_id}
    base_records = [SampleRecord("s0", "bf16", {"policy_actions": base_actions}, hashes=hashes)]
    cand_records = [
        SampleRecord("s0", "int8_dynamic", {"policy_actions": cand_actions}, hashes=hashes)
    ]
    report = compare_outputs(base_records, cand_records, tiny)
    report["pairing"] = {"schema": "pi05_real_checkpoint_pairing_v1", "run_id": run_id}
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
            "--horizon",
            str(tiny.horizon),
            "--executed-prefix",
            str(tiny.executed_prefix),
            "--full-action-dim",
            str(tiny.full_action_dim),
            "--valid-action-dim",
            str(tiny.valid_action_dim),
            "--gripper-dim",
            str(tiny.gripper_dim),
            "--precisions",
            "bf16,int8_dynamic",
            "--max-prefix-mae",
            str(max_prefix_mae),
            "--out",
            str(out_dir),
        ]
    )
    return cli._publish_generation(
        report=report,
        args=args,
        labels=["bf16", "int8_dynamic"],
        loaded_records=[base_records, cand_records],
        run_id=run_id,
    )


def test_interrupt_after_pointer_switch_preserves_published_generation(
    tmp_path: Path, monkeypatch
) -> None:
    import os as os_mod

    cli = _cli()
    out_dir = tmp_path / "published"
    common_flags = [
        "--horizon",
        "4",
        "--executed-prefix",
        "2",
        "--full-action-dim",
        "10",
        "--max-prefix-mae",
        "0.0",
    ]

    # Generation 1: failing pair (MAE=1.0 > 0.0 -> exit 3).
    assert (
        _publish_tiny_generation(
            cli,
            out_dir=out_dir,
            run_id="gen1-fail",
            baseline_value=0.0,
            candidate_value=1.0,
        )
        == 3
    )

    # Generation 2: passing pair (MAE=0.0). Wrap ONLY the final pointer replacement:
    # call real os.replace first so the new pointer is installed, then raise KeyboardInterrupt.
    real_replace = os_mod.replace
    pointer_path = out_dir / "report.json"

    def replace_then_interrupt(src, dst):
        real_replace(src, dst)
        if Path(dst) == pointer_path:
            raise KeyboardInterrupt("simulated Ctrl+C immediately after pointer switch")

    monkeypatch.setattr(cli.os, "replace", replace_then_interrupt)
    with pytest.raises(KeyboardInterrupt, match="after pointer switch"):
        _publish_tiny_generation(
            cli,
            out_dir=out_dir,
            run_id="gen2-pass",
            baseline_value=1.0,
            candidate_value=1.0,
        )

    # A fresh reader process must open Generation 2 cleanly and reproduce its PASS verdict.
    published = resolve_published_run(out_dir)
    assert published.run_id == "gen2-pass"
    assert published.baseline_path.is_file()
    assert published.candidate_path.is_file()
    assert published.report_path.is_file()
    assert published.report["gates"]["status"] == "passed"

    cmp_out = tmp_path / "fresh_reader_out"
    completed = _run_compare_cli_subprocess(
        ["--run", str(out_dir), "--out", str(cmp_out), *common_flags]
    )
    assert completed.returncode == 0, completed.stderr
    cmp_report = json.loads((cmp_out / "report.json").read_text(encoding="utf-8"))
    assert cmp_report["source_run"]["run_id"] == "gen2-pass"
    assert Path(cmp_report["source_run"]["baseline_path"]).is_file()
    assert Path(cmp_report["source_run"]["candidate_path"]).is_file()
    assert cmp_report["gates"]["status"] == "passed"


def test_compare_run_refuses_colliding_output_paths(tmp_path: Path) -> None:
    cli = _cli()
    out_dir = tmp_path / "published_pass"
    common_flags = [
        "--horizon",
        "4",
        "--executed-prefix",
        "2",
        "--full-action-dim",
        "10",
        "--max-prefix-mae",
        "0.0",
    ]
    assert (
        _publish_tiny_generation(
            cli,
            out_dir=out_dir,
            run_id="gen-pass",
            baseline_value=0.5,
            candidate_value=0.5,
        )
        == 0
    )
    pointer = out_dir / "report.json"
    original_bytes = pointer.read_bytes()
    published = resolve_published_run(out_dir)

    for colliding_out in (out_dir, pointer, published.report_path):
        completed = _run_compare_cli_subprocess(
            ["--run", str(out_dir), "--out", str(colliding_out), *common_flags]
        )
        assert completed.returncode == 1, completed.stdout + completed.stderr
        assert "would overwrite" in completed.stderr
        assert pointer.read_bytes() == original_bytes

    # A subsequent comparison to a separate output still succeeds against the intact pointer.
    separate_out = tmp_path / "separate_cmp"
    ok = _run_compare_cli_subprocess(
        ["--run", str(out_dir), "--out", str(separate_out), *common_flags]
    )
    assert ok.returncode == 0, ok.stderr
    cmp_report = json.loads((separate_out / "report.json").read_text(encoding="utf-8"))
    assert cmp_report["source_run"]["run_id"] == "gen-pass"
    assert cmp_report["gates"]["status"] == "passed"


def test_upgraded_output_dir_detects_stale_legacy_flat_bundles_and_allows_historical_runs(
    tmp_path: Path,
) -> None:
    cli = _cli()
    out_dir = tmp_path / "upgraded_dir"
    out_dir.mkdir()
    common_flags = [
        "--horizon",
        "4",
        "--executed-prefix",
        "2",
        "--full-action-dim",
        "10",
        "--max-prefix-mae",
        "0.0",
    ]

    # Seed legacy flat PASS files (previous README layout directly in out_dir/).
    zeros = np.zeros((4, 7), dtype=np.float32)
    legacy_base = out_dir / "baseline_bf16.npz"
    legacy_cand = out_dir / "candidate_int8_dynamic.npz"
    save_bundle(legacy_base, [record("s0", "bf16", zeros, observation="o", noise="n")])
    save_bundle(
        legacy_cand, [record("s0", "int8_dynamic", zeros, observation="o", noise="n")]
    )
    write_report({"schema": "pi05_cross_precision_v1", "status": "ok"}, out_dir / "report.json")

    # Publish a new-format FAIL generation into the same directory.
    assert (
        _publish_tiny_generation(
            cli,
            out_dir=out_dir,
            run_id="new-fail",
            baseline_value=0.0,
            candidate_value=1.0,
        )
        == 3
    )

    # Current-run public CLI command reports FAIL with the new run_id.
    current_out = tmp_path / "cmp_current"
    current = _run_compare_cli_subprocess(
        ["--run", str(out_dir), "--out", str(current_out), *common_flags]
    )
    assert current.returncode == 3, current.stderr
    current_report = json.loads((current_out / "report.json").read_text(encoding="utf-8"))
    assert current_report["source_run"]["run_id"] == "new-fail"
    assert current_report["gates"]["status"] == "failed"
    assert Path(current_report["source_run"]["baseline_path"]).parent.name == "new-fail"

    # Legacy flat-path invocation MUST NOT silently return the stale PASS (exit 0);
    # it fails with exit 1 and points the caller to `compare --run`.
    stale = _run_compare_cli_subprocess(
        [
            "--baseline",
            str(legacy_base),
            "--candidate",
            str(legacy_cand),
            "--out",
            str(tmp_path / "cmp_legacy"),
            *common_flags,
        ]
    )
    assert stale.returncode == 1, stale.stdout + stale.stderr
    assert "compare --run" in stale.stderr

    # Publish a newer PASS generation and confirm explicit historical comparison of
    # `runs/new-fail/` still works alongside current `compare --run`.
    assert (
        _publish_tiny_generation(
            cli,
            out_dir=out_dir,
            run_id="new-pass",
            baseline_value=1.0,
            candidate_value=1.0,
        )
        == 0
    )
    hist_dir = out_dir / "runs" / "new-fail"
    hist_out = tmp_path / "cmp_historical"
    historical = _run_compare_cli_subprocess(
        [
            "--baseline",
            str(hist_dir / "baseline_bf16.npz"),
            "--candidate",
            str(hist_dir / "candidate_int8_dynamic.npz"),
            "--out",
            str(hist_out),
            *common_flags,
        ]
    )
    assert historical.returncode == 3, historical.stderr
    hist_report = json.loads((hist_out / "report.json").read_text(encoding="utf-8"))
    assert hist_report["gates"]["status"] == "failed"

    cur2_out = tmp_path / "cmp_current_pass"
    cur2 = _run_compare_cli_subprocess(
        ["--run", str(out_dir), "--out", str(cur2_out), *common_flags]
    )
    assert cur2.returncode == 0, cur2.stderr
    cur2_report = json.loads((cur2_out / "report.json").read_text(encoding="utf-8"))
    assert cur2_report["source_run"]["run_id"] == "new-pass"
    assert cur2_report["gates"]["status"] == "passed"


@pytest.mark.parametrize(
    ("published_cand", "independent_cand", "expected_run_rc", "expected_indep_rc"),
    [
        # Published run A FAILS (exit 3), independent run B PASSES (exit 0).
        (1.0, 0.0, 3, 0),
        # Published run A PASSES (exit 0), independent run B FAILS (exit 3).
        (0.0, 0.25, 0, 3),
    ],
)
def test_explicit_compare_of_independent_bundles_beside_published_run_matches_isolated_dir(
    tmp_path: Path,
    published_cand: float,
    independent_cand: float,
    expected_run_rc: int,
    expected_indep_rc: int,
) -> None:
    cli = _cli()
    shared_dir = tmp_path / "published_dir"
    isolated_dir = tmp_path / "isolated_dir"
    shared_dir.mkdir()
    isolated_dir.mkdir()
    common_flags = [
        "--horizon",
        "4",
        "--executed-prefix",
        "2",
        "--full-action-dim",
        "10",
        "--max-prefix-mae",
        "0.0",
    ]

    assert (
        _publish_tiny_generation(
            cli,
            out_dir=shared_dir,
            run_id="run-A",
            baseline_value=0.0,
            candidate_value=published_cand,
        )
        == expected_run_rc
    )

    base_actions = np.zeros((4, 7), dtype=np.float32)
    cand_actions = np.full((4, 7), independent_cand, dtype=np.float32)
    base_records = [
        record("sample-b0", "bf16", base_actions, observation="obs-b", noise="noise-b"),
        record("sample-b1", "bf16", base_actions + 0.5, observation="obs-b1", noise="noise-b1"),
    ]
    cand_records = [
        record(
            "sample-b0",
            "int8_dynamic",
            cand_actions,
            observation="obs-b",
            noise="noise-b",
        ),
        record(
            "sample-b1",
            "int8_dynamic",
            cand_actions + 0.5,
            observation="obs-b1",
            noise="noise-b1",
        ),
    ]

    beside_ref = shared_dir / "independent_reference.npz"
    beside_trial = shared_dir / "independent_trial.npz"
    isolated_ref = isolated_dir / "independent_reference.npz"
    isolated_trial = isolated_dir / "independent_trial.npz"
    for ref_path, trial_path in ((beside_ref, beside_trial), (isolated_ref, isolated_trial)):
        save_bundle(ref_path, base_records, run_id="run-B")
        save_bundle(trial_path, cand_records, run_id="run-B")

    beside_out = tmp_path / "B-result.json"
    isolated_out = tmp_path / "B-isolated.json"
    beside_proc = _run_compare_cli_subprocess(
        [
            "--baseline",
            str(beside_ref),
            "--candidate",
            str(beside_trial),
            "--out",
            str(beside_out),
            *common_flags,
        ]
    )
    isolated_proc = _run_compare_cli_subprocess(
        [
            "--baseline",
            str(isolated_ref),
            "--candidate",
            str(isolated_trial),
            "--out",
            str(isolated_out),
            *common_flags,
        ]
    )

    assert beside_proc.returncode == expected_indep_rc, beside_proc.stderr
    assert isolated_proc.returncode == expected_indep_rc, isolated_proc.stderr
    assert beside_proc.stdout == isolated_proc.stdout
    assert beside_out.is_file()
    assert isolated_out.is_file()

    beside_report = json.loads(beside_out.read_text(encoding="utf-8"))
    isolated_report = json.loads(isolated_out.read_text(encoding="utf-8"))
    assert "source_run" not in beside_report
    assert set(beside_report) == set(isolated_report)
    for key in (
        "schema",
        "status",
        "contract",
        "metric_domain",
        "domains",
        "gripper",
        "samples",
        "gates",
    ):
        assert beside_report[key] == isolated_report[key]
    assert [s["sample_id"] for s in beside_report["samples"]] == [
        "sample-b0",
        "sample-b1",
    ]
    assert beside_report["domains"]["policy_actions"]["slices"]["executed_prefix"][
        "mae"
    ] == pytest.approx(independent_cand)
    assert sorted(beside_report["environment"]["files"].values()) == sorted(
        isolated_report["environment"]["files"].values()
    )

    # Relative paths from inside `shared_dir` produce the exact same verdict and metrics.
    rel_out = tmp_path / "B-relative.json"
    rel_proc = _run_compare_cli_subprocess(
        [
            "--baseline",
            "independent_reference.npz",
            "--candidate",
            "independent_trial.npz",
            "--out",
            str(rel_out),
            *common_flags,
        ],
        cwd=shared_dir,
    )
    assert rel_proc.returncode == expected_indep_rc, rel_proc.stderr
    assert rel_proc.stdout == isolated_proc.stdout
    rel_report = json.loads(rel_out.read_text(encoding="utf-8"))
    assert {k: v for k, v in rel_report.items() if k != "environment"} == {
        k: v for k, v in isolated_report.items() if k != "environment"
    }

    # `compare --run D` still resolves published run A with its opposite verdict.
    run_a_out = tmp_path / "A-result.json"
    run_a_proc = _run_compare_cli_subprocess(
        ["--run", str(shared_dir), "--out", str(run_a_out), *common_flags]
    )
    assert run_a_proc.returncode == expected_run_rc, run_a_proc.stderr
    run_a_report = json.loads(run_a_out.read_text(encoding="utf-8"))
    assert run_a_report["source_run"]["run_id"] == "run-A"
    assert [s["sample_id"] for s in run_a_report["samples"]] == ["s0"]
    assert run_a_report["gates"]["status"] == (
        "passed" if expected_run_rc == 0 else "failed"
    )


def test_explicit_compare_independent_bundles_with_custom_precision_labels_beside_published_run(
    tmp_path: Path,
) -> None:
    cli = _cli()
    shared_dir = tmp_path / "published_dir"
    isolated_dir = tmp_path / "isolated_dir"
    shared_dir.mkdir()
    isolated_dir.mkdir()
    common_flags = [
        "--horizon",
        "4",
        "--executed-prefix",
        "2",
        "--full-action-dim",
        "10",
        "--max-prefix-mae",
        "0.0",
        "--baseline-precision",
        "fp8_static",
        "--candidate-precision",
        "w4a16",
    ]

    assert (
        _publish_tiny_generation(
            cli,
            out_dir=shared_dir,
            run_id="run-A",
            baseline_value=0.0,
            candidate_value=1.0,
        )
        == 3
    )

    zeros = np.zeros((4, 7), dtype=np.float32)
    base_rec = [record("custom-s0", "fp8_static", zeros, observation="o", noise="n")]
    cand_rec = [record("custom-s0", "w4a16", zeros, observation="o", noise="n")]
    for target_dir in (shared_dir, isolated_dir):
        save_bundle(target_dir / "custom_ref.npz", base_rec, run_id="run-custom")
        save_bundle(target_dir / "custom_trial.npz", cand_rec, run_id="run-custom")

    beside_out = tmp_path / "custom_beside.json"
    iso_out = tmp_path / "custom_iso.json"
    beside = _run_compare_cli_subprocess(
        [
            "--baseline",
            str(shared_dir / "custom_ref.npz"),
            "--candidate",
            str(shared_dir / "custom_trial.npz"),
            "--out",
            str(beside_out),
            *common_flags,
        ]
    )
    iso = _run_compare_cli_subprocess(
        [
            "--baseline",
            str(isolated_dir / "custom_ref.npz"),
            "--candidate",
            str(isolated_dir / "custom_trial.npz"),
            "--out",
            str(iso_out),
            *common_flags,
        ]
    )
    assert beside.returncode == 0, beside.stderr
    assert iso.returncode == 0, iso.stderr
    beside_report = json.loads(beside_out.read_text(encoding="utf-8"))
    iso_report = json.loads(iso_out.read_text(encoding="utf-8"))
    assert beside_report["contract"]["baseline_precision"] == "fp8_static"
    assert beside_report["contract"]["candidate_precision"] == "w4a16"
    assert {k: v for k, v in beside_report.items() if k != "environment"} == {
        k: v for k, v in iso_report.items() if k != "environment"
    }


def test_stale_legacy_flat_bundle_rejected_in_mixed_cross_precision_cross_dir_and_symlink_cases(
    tmp_path: Path,
) -> None:
    cli = _cli()
    out_dir = tmp_path / "upgraded_dir"
    other_dir = tmp_path / "other_dir"
    out_dir.mkdir()
    other_dir.mkdir()
    common_flags = [
        "--horizon",
        "4",
        "--executed-prefix",
        "2",
        "--full-action-dim",
        "10",
        "--max-prefix-mae",
        "0.0",
    ]

    assert (
        _publish_tiny_generation(
            cli,
            out_dir=out_dir,
            run_id="run-A",
            baseline_value=0.0,
            candidate_value=1.0,
        )
        == 3
    )

    # Every bundle below has identical zero actions and shared run_id="run-B" so each
    # pair would otherwise silently PASS (exit 0) if the legacy guard were bypassed.
    zeros = np.zeros((4, 7), dtype=np.float32)
    indep_ref = out_dir / "independent_reference.npz"
    indep_trial = out_dir / "independent_trial.npz"
    other_ref = other_dir / "independent_reference.npz"
    legacy_bf16 = out_dir / "baseline_bf16.npz"
    legacy_fp8 = out_dir / "baseline_fp8_static.npz"
    legacy_cand_int8 = out_dir / "candidate_int8_dynamic.npz"
    legacy_cand_fp8 = out_dir / "candidate_fp8_static.npz"
    for path, prec in (
        (indep_ref, "bf16"),
        (indep_trial, "int8_dynamic"),
        (other_ref, "bf16"),
        (legacy_bf16, "bf16"),
        (legacy_fp8, "fp8_static"),
        (legacy_cand_int8, "int8_dynamic"),
        (legacy_cand_fp8, "fp8_static"),
    ):
        save_bundle(
            path,
            [record("s0", prec, zeros, observation="o", noise="n")],
            run_id="run-B",
        )

    cases: list[tuple[Path, Path, list[str], Path]] = [
        # Independent baseline + legacy flat candidate in same dir (catches dir-skip bug).
        (indep_ref, legacy_cand_int8, [], REPO),
        # Legacy flat baseline + independent candidate in same dir.
        (legacy_bf16, indep_trial, [], REPO),
        # Legacy flat baseline for another known precision + independent candidate.
        (legacy_fp8, indep_trial, ["--baseline-precision", "fp8_static"], REPO),
        # Full cross-precision legacy flat pair differing from published bf16/int8_dynamic.
        (legacy_bf16, legacy_cand_fp8, ["--candidate-precision", "fp8_static"], REPO),
        # Cross-directory mixed pair (clean independent baseline + legacy flat candidate).
        (other_ref, legacy_cand_int8, [], REPO),
        # Relative legacy flat paths invoked from inside the upgraded directory.
        (Path("baseline_bf16.npz"), Path("candidate_int8_dynamic.npz"), [], out_dir),
    ]

    # Symlink outside out_dir pointing to a stale legacy flat bundle must also fail closed.
    link_to_legacy = other_dir / "aliased_reference.npz"
    try:
        link_to_legacy.symlink_to(legacy_bf16)
    except OSError:
        pass
    else:
        cases.append((link_to_legacy, indep_trial, [], REPO))

    for idx, (base_p, cand_p, extra_flags, workdir) in enumerate(cases):
        rejected_out = tmp_path / f"rejected_{idx}.json"
        proc = _run_compare_cli_subprocess(
            [
                "--baseline",
                str(base_p),
                "--candidate",
                str(cand_p),
                "--out",
                str(rejected_out),
                *common_flags,
                *extra_flags,
            ],
            cwd=workdir,
        )
        assert proc.returncode == 1, proc.stdout + proc.stderr
        assert "compare --run" in proc.stderr
        assert not rejected_out.exists()
