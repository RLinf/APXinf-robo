"""``eval-libero --dump-observations``: an opt-in seam, not a second pipeline.

The rollout loop is driven by a stub environment and a stub backend, so these run
offline with no LIBERO, MuJoCo or engine. What is held still: the dump is off unless
asked for, the stride and caps are honoured, the frames use the same NPZ dialect as
``capture-libero`` (so one reader serves both), and the manifest hash is the file's
own bytes.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
from typing import ClassVar

import numpy as np
import pytest

from apxinf_robo.cli import eval_libero
from apxinf_robo.precision_compare import sha256_array


class StubEnv:
    def __init__(self, frames: int = 8) -> None:
        self.frames = frames
        self.steps = 0

    def _observation(self):
        return {
            "agentview_image": np.full((6, 8, 3), self.steps % 255, dtype=np.uint8),
            "robot0_eye_in_hand_image": np.arange(6 * 8 * 3, dtype=np.uint8).reshape(6, 8, 3),
            "robot0_eef_pos": np.array([0.1, 0.2, 0.3], dtype=np.float32),
            "robot0_eef_quat": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
            "robot0_gripper_qpos": np.array([0.04, -0.04], dtype=np.float32),
        }

    def reset(self):
        self.steps = 0
        return self._observation()

    def set_init_state(self, state):
        return self._observation()

    def step(self, action):
        self.steps += 1
        return self._observation(), 0.0, self.steps >= self.frames, {}

    def close(self):
        pass


class StubBackend:
    model_type = "pi05"
    metadata: ClassVar[dict] = {"action_horizon": 2, "action_dim": 3}

    def __init__(self) -> None:
        self.noises = []

    def infer(self, base, wrist, state, prompt, noise=None):
        self.noises.append(None if noise is None else np.array(noise))
        return np.zeros((2, 7), dtype=np.float32), None, {
            "model_seconds": 0.0,
            "server_processor_seconds": 0.0,
        }


def _episode(
    tmp_path,
    recorder,
    *,
    max_steps: int = 8,
    backend=None,
    suite: str = "libero_10",
    task_id: int = 0,
):
    backend = backend or StubBackend()
    # The settle window steps the env before the rollout starts, so the stub's done
    # counter has to account for it or the episode ends on its first real step.
    record = eval_libero.run_episode(
        StubEnv(frames=eval_libero.WAIT_STEPS + max_steps + 2),
        np.zeros(7, dtype=np.float32),
        suite,
        task_id,
        0,
        "pick up the bowl",
        backend,
        "in_process_api",
        0,
        False,
        1.0,
        1,
        -1.0,
        max_steps,
        None,
        recorder,
    )
    return record, backend


def test_no_dump_by_default(tmp_path: pathlib.Path) -> None:
    dump = tmp_path / "dumps"
    record, backend = _episode(tmp_path, None, max_steps=4)
    assert record["status"] == "completed"
    assert not dump.exists()
    assert all(noise is None for noise in backend.noises)


def test_stride_and_per_episode_cap(tmp_path: pathlib.Path) -> None:
    recorder = eval_libero.ObservationRecorder(
        tmp_path / "dumps", skip=1, every=2, max_per_episode=2, max_total=10
    )
    record, _ = _episode(tmp_path, recorder, max_steps=8)
    recorder.close()
    names = sorted(path.name for path in (tmp_path / "dumps").glob("*.npz"))
    # replans 0..7; skip=1 every=2 allows 1, 3, 5, 7; the per-episode cap keeps 1 and 3.
    assert names == [
        "mid-libero_10-task0-trial0-replan0001.npz",
        "mid-libero_10-task0-trial0-replan0003.npz",
    ], names
    assert record["action_steps"] == 8


def test_frames_use_the_capture_dialect_and_a_byte_hash(tmp_path: pathlib.Path) -> None:
    recorder = eval_libero.ObservationRecorder(tmp_path / "dumps", skip=0, every=1, max_total=2)
    _episode(tmp_path, recorder, max_steps=3)
    recorder.close()

    entries = [json.loads(line) for line in (tmp_path / "dumps" / "manifest.jsonl").read_text().splitlines()]
    assert len(entries) == 2
    entry = entries[0]
    assert entry["noise_sha256"] is None
    with np.load(tmp_path / "dumps" / entry["path"], allow_pickle=False) as payload:
        assert set(payload.files) == {
            "observation/image",
            "observation/wrist_image",
            "observation/state",
            "prompt",
        }
        assert payload["observation/image"].dtype == np.uint8
        assert payload["observation/state"].dtype == np.float32
        assert payload["observation/state"].shape == (7,)
        assert str(payload["prompt"]) == "pick up the bowl"
    assert entry["sha256"] == hashlib.sha256((tmp_path / "dumps" / entry["path"]).read_bytes()).hexdigest()
    assert (entry["trial_id"], entry["replan"], entry["action_step"]) == (0, 0, 0)


def test_noise_bank_drives_the_chunk_and_is_saved(tmp_path: pathlib.Path) -> None:
    recorder = eval_libero.ObservationRecorder(
        tmp_path / "dumps", skip=0, every=1, max_total=1, noise_bank=tmp_path / "noise.npz", noise_shape=(2, 3)
    )
    _, backend = _episode(tmp_path, recorder, max_steps=2)
    recorder.close()

    assert backend.noises[0] is not None
    assert backend.noises[0].shape == (2, 3)
    sample_id = "mid-libero_10-task0-trial0-replan0000"
    with np.load(tmp_path / "noise.npz", allow_pickle=False) as saved:
        assert sample_id in saved.files
        np.testing.assert_array_equal(saved[sample_id], backend.noises[0])
    entry = json.loads((tmp_path / "dumps" / "manifest.jsonl").read_text(encoding="utf-8").splitlines()[0])
    # The manifest hash must be the comparator's canonical array hash, or a manifest
    # entry and a comparison report could never be cross-checked.
    assert entry["noise_sha256"] == sha256_array(backend.noises[0])
    # The recipe is (seed, suite, task, trial, replan), so a second recorder reproduces it.
    again = eval_libero.ObservationRecorder(
        tmp_path / "dumps2", skip=0, every=1, max_total=1, noise_bank=tmp_path / "noise2.npz", noise_shape=(2, 3)
    )
    _, backend2 = _episode(tmp_path, again, max_steps=2)
    again.close()
    np.testing.assert_array_equal(backend2.noises[0], backend.noises[0])

    # Different suites with the same (seed, task, trial, replan) get distinct noise.
    other_suite = eval_libero.ObservationRecorder(
        tmp_path / "dumps3", skip=0, every=1, max_total=1, noise_bank=tmp_path / "noise3.npz", noise_shape=(2, 3)
    )
    _, backend3 = _episode(tmp_path, other_suite, max_steps=2, suite="libero_object")
    other_suite.close()
    assert not np.array_equal(backend3.noises[0], backend.noises[0])


def _stable(record: dict) -> dict:
    """The episode result minus wall-clock fields, which are not comparable across runs."""
    return {
        key: value
        for key, value in record.items()
        if "second" not in key and "utc" not in key
    }


def test_dumping_without_a_noise_bank_leaves_the_episode_untouched(tmp_path: pathlib.Path) -> None:
    plain, plain_backend = _episode(tmp_path, None, max_steps=4)
    recorder = eval_libero.ObservationRecorder(tmp_path / "dumps", skip=0, every=1, max_total=10)
    dumped, dumped_backend = _episode(tmp_path, recorder, max_steps=4)
    recorder.close()

    assert sorted(path.name for path in (tmp_path / "dumps").glob("*.npz")), "the recorder dumped nothing"
    assert _stable(plain) == _stable(dumped)
    assert plain_backend.noises == dumped_backend.noises
    assert all(noise is None for noise in dumped_backend.noises)


def test_resumed_run_keeps_existing_noise_entries(tmp_path: pathlib.Path) -> None:
    dump_dir = tmp_path / "shared_dumps"
    bank = tmp_path / "noise.npz"
    first = eval_libero.ObservationRecorder(
        dump_dir, skip=0, every=1, max_total=2, noise_bank=bank, noise_shape=(2, 3)
    )
    _episode(tmp_path, first, max_steps=1, task_id=0)
    first.close()
    with np.load(bank, allow_pickle=False) as existing:
        before = set(existing.files)

    # Re-open the SAME dump directory and noise bank as a resumed evaluation.
    second = eval_libero.ObservationRecorder(
        dump_dir, skip=0, every=1, max_total=2, noise_bank=bank, noise_shape=(2, 3)
    )
    assert second.total == 1
    _episode(tmp_path, second, max_steps=1, task_id=1)
    second.close()
    with np.load(bank, allow_pickle=False) as updated:
        after = set(updated.files)

    manifest_lines = (dump_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(manifest_lines) == 2
    assert before, "the first run recorded no noise"
    assert before < after, f"resume dropped entries: {before} -> {after}"

    with pytest.raises(ValueError, match="noise_shape"):
        eval_libero.ObservationRecorder(
            tmp_path / "bad_bank", noise_bank=tmp_path / "n.npz", noise_shape=None
        )


def test_retry_deduplicates_manifest_and_flushes_noise_bank(tmp_path: pathlib.Path) -> None:
    bank = tmp_path / "noise.npz"
    recorder = eval_libero.ObservationRecorder(
        tmp_path / "dumps",
        skip=0,
        every=1,
        max_per_episode=2,
        max_total=5,
        noise_bank=bank,
        noise_shape=(2, 3),
    )
    recorder.start_episode("libero_10", 0, 0)
    _, first_backend = _episode(tmp_path, recorder, max_steps=2)
    recorder.flush_noise_bank()
    with np.load(bank, allow_pickle=False) as flushed:
        assert len(flushed.files) == 2

    # Simulate an episode retry on the same (suite, task_id, trial_id):
    # no duplicate manifest entries, total stays 2, and the same noise is replayed.
    recorder.start_episode("libero_10", 0, 0)
    _, retry_backend = _episode(tmp_path, recorder, max_steps=2)
    recorder.close()
    lines = (tmp_path / "dumps" / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert recorder.total == 2
    np.testing.assert_array_equal(retry_backend.noises[0], first_backend.noises[0])
    np.testing.assert_array_equal(retry_backend.noises[1], first_backend.noises[1])


def test_dump_noise_bank_cli_guards_and_run_identity(
    tmp_path: pathlib.Path, capsys
) -> None:
    base = [
        "--results-jsonl",
        str(tmp_path / "r.jsonl"),
        "--summary-json",
        str(tmp_path / "s.json"),
    ]
    in_proc = ["--backend", "in-process", "--model-dir", str(tmp_path), "--precision", "bf16"]

    def expect_parse_error(argv: list[str], match: str) -> None:
        with pytest.raises(SystemExit) as exc:
            eval_libero.parse_args(argv)
        assert exc.value.code == 2
        assert match in capsys.readouterr().err

    expect_parse_error(
        [*in_proc, "--dump-noise-bank", str(tmp_path / "n.npz"), *base],
        "--dump-noise-bank requires --dump-observations",
    )
    expect_parse_error(
        [
            "--backend",
            "websocket",
            "--precision",
            "bf16",
            "--dump-observations",
            str(tmp_path / "d"),
            "--dump-noise-bank",
            str(tmp_path / "n.npz"),
            *base,
        ],
        "--dump-noise-bank requires --backend in-process",
    )
    expect_parse_error(
        [
            "--backend",
            "in-process",
            "--engine",
            "drobotics",
            "--precision",
            "w8",
            "--dump-observations",
            str(tmp_path / "d"),
            "--dump-noise-bank",
            str(tmp_path / "n.npz"),
            *base,
        ],
        "--dump-noise-bank applies to ApxInf, not to --engine drobotics",
    )
    expect_parse_error(
        [
            *in_proc,
            "--warm-start",
            "--dump-observations",
            str(tmp_path / "d"),
            "--dump-noise-bank",
            str(tmp_path / "n.npz"),
            *base,
        ],
        "--dump-noise-bank cannot be combined with --warm-start",
    )
    expect_parse_error(
        [*in_proc, "--dump-observations", str(tmp_path / "d"), "--dump-every", "0", *base],
        "--dump-every must be >= 1",
    )

    plain_args = eval_libero.parse_args([*in_proc, *base])
    bank_args = eval_libero.parse_args(
        [
            *in_proc,
            "--dump-observations",
            str(tmp_path / "d"),
            "--dump-noise-bank",
            str(tmp_path / "n.npz"),
            *base,
        ]
    )
    plain_id = eval_libero.run_identity(plain_args)
    bank_id = eval_libero.run_identity(bank_args)
    assert "dump_noise_bank" not in plain_id
    assert bank_id["dump_noise_bank"] is True
    assert bank_id["dump_skip"] == plain_args.dump_skip
    assert plain_id != bank_id

    # Changing --dump-skip (or stride/caps) changes the run identity for noise-bank runs.
    skipped_args = eval_libero.parse_args(
        [
            *in_proc,
            "--dump-observations",
            str(tmp_path / "d"),
            "--dump-noise-bank",
            str(tmp_path / "n.npz"),
            "--dump-skip",
            "100",
            *base,
        ]
    )
    assert eval_libero.run_identity(skipped_args) != bank_id

    # Legacy identity-less rows are accepted by plain runs but refused by noise-bank runs.
    legacy_ledger = tmp_path / "legacy.jsonl"
    legacy_ledger.write_text(
        json.dumps(
            {
                "status": "completed",
                "suite": "libero_10",
                "task_id": 0,
                "trial_id": 0,
                "precision": "bf16",
                "success": True,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    assert len(eval_libero.completed_runs(legacy_ledger, "bf16", plain_id)) == 1
    with pytest.raises(ValueError, match="--dump-noise-bank"):
        eval_libero.completed_runs(legacy_ledger, "bf16", bank_id)


def test_manifest_records_replan_and_executed_steps_including_early_termination(
    tmp_path: pathlib.Path,
) -> None:
    class FiveStepBackend(StubBackend):
        metadata: ClassVar[dict] = {"action_horizon": 5, "action_dim": 7, "model_action_dim": 32}

        def infer(self, base, wrist, state, prompt, noise=None):
            self.noises.append(None if noise is None else np.array(noise))
            return np.zeros((5, 7), dtype=np.float32), None, {
                "model_seconds": 0.0,
                "server_processor_seconds": 0.0,
            }

    dump_dir = tmp_path / "early_dumps"
    recorder = eval_libero.ObservationRecorder(
        dump_dir, skip=0, every=1, max_per_episode=5, max_total=10
    )
    # Episode completes after 8 real actions: chunk 0 executes 5, chunk 1 ends early at 3.
    record = eval_libero.run_episode(
        StubEnv(frames=eval_libero.WAIT_STEPS + 8),
        np.zeros(7, dtype=np.float32),
        "libero_10",
        0,
        0,
        "pick up the bowl",
        FiveStepBackend(),
        "in_process_api",
        0,
        False,
        1.0,
        5,
        -1.0,
        20,
        None,
        recorder,
    )
    recorder.close()
    assert record["success"] is True
    assert record["action_steps"] == 8
    entries = [
        json.loads(line)
        for line in (dump_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [(e["replan"], e["replan_steps"], e["executed_steps"]) for e in entries] == [
        (0, 5, 5),
        (1, 5, 3),
    ]


def test_reusing_sample_id_with_different_seed_or_tampered_frame_raises(
    tmp_path: pathlib.Path,
) -> None:
    dump_dir = tmp_path / "shared"
    bank = tmp_path / "noise.npz"
    first = eval_libero.ObservationRecorder(
        dump_dir,
        skip=0,
        every=1,
        max_total=5,
        noise_bank=bank,
        noise_shape=(2, 3),
        seed=7,
    )
    _episode(tmp_path, first, max_steps=1)
    first.close()
    sample_id = "mid-libero_10-task0-trial0-replan0000"
    with np.load(bank, allow_pickle=False) as saved:
        seed7_noise = np.array(saved[sample_id])
    seed7_frame_bytes = (dump_dir / f"{sample_id}.npz").read_bytes()

    # Reusing the capture directory with a different seed must fail loudly and
    # keep both the original frame and the original noise bank intact.
    second = eval_libero.ObservationRecorder(
        dump_dir,
        skip=0,
        every=1,
        max_total=5,
        noise_bank=bank,
        noise_shape=(2, 3),
        seed=8,
    )
    with pytest.raises(ValueError, match="disagrees with manifest"):
        _episode(tmp_path, second, max_steps=1)
    second.close()
    with np.load(bank, allow_pickle=False) as after:
        np.testing.assert_array_equal(after[sample_id], seed7_noise)
    assert (dump_dir / f"{sample_id}.npz").read_bytes() == seed7_frame_bytes

    # flush_noise_bank also refuses to overwrite an existing key with different noise.
    second._noise[sample_id] = np.ones((2, 3), dtype=np.float32) * 9.0
    with pytest.raises(ValueError, match="refusing to overwrite"):
        second.flush_noise_bank()

    # Tampering the stored observation file is caught when reusing the ID.
    (dump_dir / f"{sample_id}.npz").write_bytes(b"corrupted")
    third = eval_libero.ObservationRecorder(
        dump_dir,
        skip=0,
        every=1,
        max_total=5,
        noise_bank=bank,
        noise_shape=(2, 3),
        seed=7,
    )
    with pytest.raises(ValueError, match="stored observation sha256"):
        _episode(tmp_path, third, max_steps=1)

    # Reusing a sample ID with a changed live observation (even without a noise bank) fails loudly.
    obs_only_dir = tmp_path / "obs_only"
    obs_first = eval_libero.ObservationRecorder(
        obs_only_dir, skip=0, every=1, max_total=5, seed=7
    )
    _episode(tmp_path, obs_first, max_steps=1)
    obs_first.close()
    obs_second = eval_libero.ObservationRecorder(
        obs_only_dir, skip=0, every=1, max_total=5, seed=7
    )
    with pytest.raises(ValueError, match="live observation field"):
        obs_second.record(
            images=(
                np.full((6, 8, 3), 99, dtype=np.uint8),
                np.zeros((6, 8, 3), dtype=np.uint8),
            ),
            state=np.zeros(7, dtype=np.float32),
            prompt="pick up the bowl",
            suite="libero_10",
            task_id=0,
            trial_id=0,
            replan=0,
            action_step=0,
            replan_steps=1,
            executed_steps=1,
        )


def _install_fake_libero(monkeypatch, *, frames: int):
    import sys
    import types

    class FakeTask:
        language = "pick up the bowl"

    class FakeSuite:
        n_tasks = 1

        def get_task(self, task_id: int):
            return FakeTask()

        def get_task_init_states(self, task_id: int):
            return [np.zeros(7, dtype=np.float32)]

    benchmark_mod = types.ModuleType("libero.libero.benchmark")
    benchmark_mod.get_benchmark_dict = lambda: {"libero_10": FakeSuite}
    libero_inner = types.ModuleType("libero.libero")
    libero_inner.benchmark = benchmark_mod
    libero_outer = types.ModuleType("libero")
    libero_outer.libero = libero_inner
    monkeypatch.setitem(sys.modules, "libero", libero_outer)
    monkeypatch.setitem(sys.modules, "libero.libero", libero_inner)
    monkeypatch.setitem(sys.modules, "libero.libero.benchmark", benchmark_mod)
    monkeypatch.setattr(eval_libero, "make_env", lambda task, seed: StubEnv(frames=frames))


def test_flush_noise_bank_persists_before_ledger_completion_and_retries_cleanly(
    tmp_path: pathlib.Path, monkeypatch
) -> None:
    _install_fake_libero(monkeypatch, frames=eval_libero.WAIT_STEPS + 4)

    class MainStubBackend(StubBackend):
        metadata: ClassVar[dict] = {
            "action_horizon": 2,
            "action_dim": 7,
            "model_action_dim": 32,
        }

        def close(self) -> None:
            pass

    monkeypatch.setattr(eval_libero, "build_backend", lambda args: MainStubBackend())

    real_flush = eval_libero.ObservationRecorder.flush_noise_bank
    calls = {"count": 0}

    def flaky_flush(self):
        calls["count"] += 1
        if calls["count"] == 1:
            raise OSError("injected disk error")
        return real_flush(self)

    monkeypatch.setattr(eval_libero.ObservationRecorder, "flush_noise_bank", flaky_flush)

    results_jsonl = tmp_path / "results.jsonl"
    summary_json = tmp_path / "summary.json"
    dump_dir = tmp_path / "obs"
    bank_path = tmp_path / "noise.npz"

    eval_libero.main(
        [
            "--backend",
            "in-process",
            "--model-dir",
            str(tmp_path),
            "--precision",
            "bf16",
            "--suite",
            "libero_10",
            "--tasks",
            "0",
            "--trials-per-task",
            "1",
            "--replan-steps",
            "1",
            "--max-steps",
            "2",
            "--max-attempts",
            "2",
            "--dump-skip",
            "0",
            "--dump-every",
            "1",
            "--dump-observations",
            str(dump_dir),
            "--dump-noise-bank",
            str(bank_path),
            "--results-jsonl",
            str(results_jsonl),
            "--summary-json",
            str(summary_json),
        ]
    )

    rows = [json.loads(line) for line in results_jsonl.read_text(encoding="utf-8").splitlines()]
    assert [row["status"] for row in rows] == ["technical_error", "completed"]
    assert bank_path.is_file()
    with np.load(bank_path, allow_pickle=False) as bank:
        assert "mid-libero_10-task0-trial0-replan0000" in bank.files
    # Resume must succeed without duplicate-completed ledger failure.
    resumed = eval_libero.completed_runs(
        results_jsonl, "bf16", rows[-1]["identity"]
    )
    assert list(resumed) == [("libero_10", 0, 0)]


def test_groot_rejects_observation_only_dump_before_rollout(
    tmp_path: pathlib.Path, monkeypatch
) -> None:
    _install_fake_libero(monkeypatch, frames=eval_libero.WAIT_STEPS + 2)
    env_created = []
    monkeypatch.setattr(
        eval_libero,
        "make_env",
        lambda task, seed: env_created.append((task, seed)) or StubEnv(),
    )

    class GrootStubBackend:
        model_type = "gr00t"
        metadata: ClassVar[dict] = {"model_type": "gr00t", "action_horizon": 2}

        def close(self) -> None:
            pass

    monkeypatch.setattr(eval_libero, "build_backend", lambda args: GrootStubBackend())
    with pytest.raises(ValueError, match="--dump-observations is not supported"):
        eval_libero.main(
            [
                "--backend",
                "in-process",
                "--model-dir",
                str(tmp_path),
                "--precision",
                "bf16",
                "--suite",
                "libero_10",
                "--tasks",
                "0",
                "--trials-per-task",
                "1",
                "--dump-observations",
                str(tmp_path / "obs"),
                "--results-jsonl",
                str(tmp_path / "r.jsonl"),
                "--summary-json",
                str(tmp_path / "s.json"),
            ]
        )
    assert env_created == []


def test_summary_write_failure_after_completion_does_not_duplicate_and_rebuilds_on_restart(
    tmp_path: pathlib.Path, monkeypatch
) -> None:
    _install_fake_libero(monkeypatch, frames=eval_libero.WAIT_STEPS + 4)
    infer_calls = {"count": 0}

    class CountingBackend(StubBackend):
        metadata: ClassVar[dict] = {
            "action_horizon": 2,
            "action_dim": 7,
            "model_action_dim": 32,
        }

        def infer(self, base, wrist, state, prompt, noise=None):
            infer_calls["count"] += 1
            return super().infer(base, wrist, state, prompt, noise=noise)

        def close(self) -> None:
            pass

    monkeypatch.setattr(eval_libero, "build_backend", lambda args: CountingBackend())
    real_write_summary = eval_libero.write_summary
    summary_calls = {"count": 0}

    def fail_post_episode_summary(path, ledger, *args, **kwargs):
        summary_calls["count"] += 1
        # Call 1 is the initial empty summary before rollout; fail Call 2 after completion.
        if summary_calls["count"] == 2:
            raise OSError("injected summary disk failure")
        return real_write_summary(path, ledger, *args, **kwargs)

    monkeypatch.setattr(eval_libero, "write_summary", fail_post_episode_summary)

    results_jsonl = tmp_path / "results.jsonl"
    summary_json = tmp_path / "summary.json"
    argv = [
        "--backend",
        "in-process",
        "--model-dir",
        str(tmp_path),
        "--precision",
        "bf16",
        "--suite",
        "libero_10",
        "--tasks",
        "0",
        "--trials-per-task",
        "1",
        "--replan-steps",
        "1",
        "--max-steps",
        "2",
        "--max-attempts",
        "2",
        "--results-jsonl",
        str(results_jsonl),
        "--summary-json",
        str(summary_json),
    ]

    with pytest.raises(OSError, match="injected summary disk failure"):
        eval_libero.main(argv)

    rows = [json.loads(line) for line in results_jsonl.read_text(encoding="utf-8").splitlines()]
    assert [row["status"] for row in rows] == ["completed"]
    calls_after_first_run = infer_calls["count"]
    assert calls_after_first_run > 0

    # Restart with summary writes restored: must skip episode, keep 1 completion, and rebuild summary.
    monkeypatch.setattr(eval_libero, "write_summary", real_write_summary)
    eval_libero.main(argv)
    rows_after = [
        json.loads(line) for line in results_jsonl.read_text(encoding="utf-8").splitlines()
    ]
    assert [row["status"] for row in rows_after] == ["completed"]
    assert infer_calls["count"] == calls_after_first_run
    rebuilt = json.loads(summary_json.read_text(encoding="utf-8"))
    assert rebuilt["completed_runs"] == 1
    assert rebuilt["missing_runs"] == []


@pytest.mark.parametrize("persistent_sync_error", [False, True])
def test_ledger_fsync_failure_reconciles_completion_without_duplicating(
    tmp_path: pathlib.Path, monkeypatch, persistent_sync_error: bool
) -> None:
    import os as os_mod

    _install_fake_libero(monkeypatch, frames=eval_libero.WAIT_STEPS + 4)
    infer_calls = {"count": 0}

    class CountingBackend(StubBackend):
        metadata: ClassVar[dict] = {
            "action_horizon": 2,
            "action_dim": 7,
            "model_action_dim": 32,
        }

        def infer(self, base, wrist, state, prompt, noise=None):
            infer_calls["count"] += 1
            return super().infer(base, wrist, state, prompt, noise=noise)

        def close(self) -> None:
            pass

    monkeypatch.setattr(eval_libero, "build_backend", lambda args: CountingBackend())
    results_jsonl = tmp_path / "results.jsonl"
    summary_json = tmp_path / "summary.json"
    argv = [
        "--backend",
        "in-process",
        "--model-dir",
        str(tmp_path),
        "--precision",
        "bf16",
        "--suite",
        "libero_10",
        "--tasks",
        "0",
        "--trials-per-task",
        "1",
        "--replan-steps",
        "1",
        "--max-steps",
        "2",
        "--max-attempts",
        "2",
        "--results-jsonl",
        str(results_jsonl),
        "--summary-json",
        str(summary_json),
    ]

    real_fsync = os_mod.fsync
    fsync_state = {"failed_once": False}

    def flaky_fsync(fd: int) -> None:
        # Trigger only once results.jsonl exists (after completion line is written).
        if (
            results_jsonl.exists()
            and results_jsonl.stat().st_size > 0
            and (persistent_sync_error or not fsync_state["failed_once"])
        ):
            fsync_state["failed_once"] = True
            raise OSError("injected ledger fsync error")
        return real_fsync(fd)

    monkeypatch.setattr(eval_libero.os, "fsync", flaky_fsync)

    if persistent_sync_error:
        with pytest.raises(OSError, match="injected ledger fsync error"):
            eval_libero.main(argv)
    else:
        eval_libero.main(argv)

    rows = [json.loads(line) for line in results_jsonl.read_text(encoding="utf-8").splitlines()]
    assert [row["status"] for row in rows] == ["completed"]
    calls_after_first_run = infer_calls["count"]

    # Restart with fsync restored: exactly one completion and summary rebuilt cleanly.
    monkeypatch.setattr(eval_libero.os, "fsync", real_fsync)
    eval_libero.main(argv)
    rows_after = [
        json.loads(line) for line in results_jsonl.read_text(encoding="utf-8").splitlines()
    ]
    assert [row["status"] for row in rows_after] == ["completed"]
    assert infer_calls["count"] == calls_after_first_run
    rebuilt = json.loads(summary_json.read_text(encoding="utf-8"))
    assert rebuilt["completed_runs"] == 1
    assert rebuilt["missing_runs"] == []
