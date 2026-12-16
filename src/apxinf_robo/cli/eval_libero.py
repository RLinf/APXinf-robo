#!/usr/bin/env python3
"""``apxinf-robo eval-libero`` -- resumable LIBERO evaluation, dual transport.

One evaluator for every way of reaching the model and every LIBERO suite:

* ``--backend websocket`` reaches a running OpenPI-compatible server through the
  unmodified ``openpi_client``.
* ``--backend in-process`` builds the policy in this process via
  :func:`apxinf_robo.engine.load_policy` and calls ``policy.infer`` directly --
  no socket, no server, no subprocess. ``--engine drobotics`` builds the S600 policy
  instead, on the board.

Both transports drive the *same* rollout loop through a small :class:`Backend`
abstraction, so the LIBERO harness (rollout constants, the resumable fsync'd
JSONL ledger, timing split) is shared verbatim. Native observation conversion
lives in :mod:`apxinf_robo.envs.libero` so evaluation and calibration cannot
silently diverge on camera orientation or robot-state layout. Model-specific
resize remains inside the selected policy, whichever engine runs it, so the evaluator
sends every engine the same oriented frames.

``--suite`` selects one LIBERO task suite (``libero_10`` / ``libero_90`` /
``libero_spatial`` / ``libero_object`` / ``libero_goal``) or ``all``. The ledger
key is ``(suite, task_id, trial_id)`` so multiple suites share one resumable
account without ``task_id=0`` colliding across suites.

The evaluator selects the LIBERO state and action conversion from the model type.
PI0.5 keeps its seven-value state; PI0-FAST preserves both finger joints; GR00T
uses named state and converts its decoded gripper before ``env.step``. A new
family needs a LIBERO conversion only when its contract differs from these.

    # websocket (server already running)
    apxinf-robo eval-libero --backend websocket --precision bf16 \
        --suite libero_10 --results-jsonl r.jsonl --summary-json s.json

    # in-process (no server)
    apxinf-robo eval-libero --backend in-process --model-dir /path/ckpt \
        --precision bf16 --action-dim 7 --suite libero_10 \
        --results-jsonl r.jsonl --summary-json s.json

    # websocket, with `apxinf-robo serve --engine drobotics` running on an S600 board
    apxinf-robo eval-libero --backend websocket --host <board> --precision w8 \
        --suite libero_10 --results-jsonl r.jsonl --summary-json s.json
"""

from __future__ import annotations

import argparse
import collections
import functools
import hashlib
import json
import logging
import os
import pathlib
import sys
import time
import traceback
import zlib
from typing import Protocol

import numpy as np

from ..envs.libero import (
    libero_gr00t_action,
    libero_gr00t_state,
    libero_images,
    libero_state,
    load_libero_init_states,
    make_env,
)
from ..precision_compare import sha256_array
from ._engine_options import explicit_flags, refusal
from .capture_libero import write_observation_npz

LOGGER = logging.getLogger(__name__)

# --- rollout protocol constants (OpenPI's public PI0.5 LIBERO configuration) ---
LIBERO_ACTION_DIM = 7

#: The preset whose wire contract this evaluator drives. The keys themselves are
#: *not* restated here: they are read from the table below, so the in-process
#: backend cannot drift from what ``--robot franka_libero`` serves. For the
#: websocket backend the table is only half the answer — the server resolved its
#: own contract — so ``_assert_server_speaks_the_same_dialect`` compares the two
#: at connect.
LIBERO_PRESET = "franka_libero"
MAX_STEPS = 520
WAIT_STEPS = 10
REPLAN_STEPS = 5


class ObservationRecorder:
    """Opt-in mid-rollout observation dump (``--dump-observations``).

    Frames are written with ``capture_libero.write_observation_npz``, so a mid-rollout
    sample is consumable by the same calibration and comparison tooling as an
    initial-state one. ``manifest.jsonl`` records the file hash and where in the
    episode the frame came from.

    With a noise bank requested, the chunk is driven by ``[horizon, dim]`` float32
    noise derived from ``(seed, suite, task_id, trial_id, replan)`` and saved under
    the same sample id, which makes a paired capture reproducible. That noise is not
    the backend's internal sampling, so such a run is not numerically comparable to one
    without this flag; the flag is an explicit choice for that reason.
    """

    def __init__(
        self,
        directory,
        *,
        skip: int = 2,
        every: int = 1,
        max_per_episode: int = 5,
        max_total: int = 50,
        noise_bank=None,
        noise_shape: tuple[int, int] | None = None,
        seed: int = 0,
    ) -> None:
        if skip < 0:
            raise ValueError(f"skip must be >= 0, got {skip}")
        if every < 1:
            raise ValueError(f"every must be >= 1, got {every}")
        if max_per_episode < 1:
            raise ValueError(f"max_per_episode must be >= 1, got {max_per_episode}")
        if max_total < 1:
            raise ValueError(f"max_total must be >= 1, got {max_total}")
        if seed < 0:
            raise ValueError(f"seed must be >= 0, got {seed}")
        if noise_bank is not None and (
            noise_shape is None
            or len(noise_shape) != 2
            or int(noise_shape[0]) < 1
            or int(noise_shape[1]) < 1
        ):
            raise ValueError(
                f"noise_bank requires a positive 2D noise_shape, got {noise_shape!r}"
            )
        self.directory = pathlib.Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.manifest = self.directory / "manifest.jsonl"
        self.skip = skip
        self.every = every
        self.max_per_episode = max_per_episode
        self.max_total = max_total
        self.noise_bank_path = (
            pathlib.Path(noise_bank) if noise_bank is not None else None
        )
        self.noise_shape = noise_shape
        self.seed = seed
        self._recorded_entries: dict[str, dict] = {}
        if self.manifest.exists():
            for line_number, line in enumerate(
                self.manifest.read_text(encoding="utf-8").splitlines(), 1
            ):
                if not line.strip():
                    continue
                entry = json.loads(line)
                if not isinstance(entry, dict):
                    raise TypeError(
                        f"manifest {self.manifest} line {line_number} must be a JSON object"
                    )
                sample_id = entry.get("sample_id")
                if not isinstance(sample_id, str) or not sample_id:
                    raise ValueError(
                        f"manifest {self.manifest} line {line_number} has invalid sample_id {sample_id!r}"
                    )
                previous = self._recorded_entries.get(sample_id)
                if previous is not None and previous != entry:
                    raise ValueError(
                        f"manifest {self.manifest} has conflicting entries for {sample_id!r}"
                    )
                self._recorded_entries[sample_id] = entry
        self.total = len(self._recorded_entries)
        self._episode = None
        self._in_episode = 0
        self._noise: dict[str, np.ndarray] = {}
        self._pending: dict | None = None

    def start_episode(self, suite: str, task_id: int, trial_id: int) -> None:
        """Reset per-episode counters before starting or retrying an episode."""
        self._episode = (suite, task_id, trial_id)
        self._in_episode = 0
        self._pending = None

    def _generate_noise(
        self, suite: str, task_id: int, trial_id: int, replan: int
    ) -> np.ndarray:
        suite_tag = zlib.crc32(str(suite).encode("utf-8")) & 0xFFFFFFFF
        noise = (
            np.random.default_rng([self.seed, suite_tag, task_id, trial_id, replan])
            .standard_normal(self.noise_shape)
            .astype(np.float32)
        )
        if noise.shape != tuple(self.noise_shape) or not np.isfinite(noise).all():
            raise ValueError("generated noise failed shape/finite validation")
        return np.ascontiguousarray(noise, dtype=np.float32)

    def _validate_reuse(
        self,
        sample_id: str,
        prev: dict,
        *,
        images,
        state,
        prompt,
        suite: str,
        task_id: int,
        trial_id: int,
        replan: int,
        replan_steps: int | None,
    ) -> np.ndarray | None:
        stored_name = prev.get("path") or f"{sample_id}.npz"
        stored_path = self.directory / str(stored_name)
        if not stored_path.is_file():
            raise ValueError(
                f"cannot reuse sample_id {sample_id!r}: recorded observation {stored_path} is missing"
            )
        actual_obs_sha = hashlib.sha256(stored_path.read_bytes()).hexdigest()
        recorded_obs_sha = prev.get("sha256")
        if actual_obs_sha != recorded_obs_sha:
            raise ValueError(
                f"cannot reuse sample_id {sample_id!r}: stored observation sha256 "
                f"{actual_obs_sha} disagrees with manifest {recorded_obs_sha!r}"
            )
        live_obs = _observation(images[0], images[1], state, prompt)
        with np.load(stored_path, allow_pickle=False) as stored:
            for field, live_value in live_obs.items():
                if field not in stored.files:
                    raise ValueError(
                        f"cannot reuse sample_id {sample_id!r}: stored observation "
                        f"{stored_path} is missing field {field!r}"
                    )
                stored_arr = np.asarray(stored[field])
                live_arr = np.asarray(live_value)
                if stored_arr.shape != live_arr.shape or not np.array_equal(
                    stored_arr, live_arr
                ):
                    raise ValueError(
                        f"cannot reuse sample_id {sample_id!r}: live observation field "
                        f"{field!r} differs from recorded frame {stored_path}"
                    )
        recorded_replan_steps = prev.get("replan_steps")
        if (
            replan_steps is not None
            and recorded_replan_steps is not None
            and int(recorded_replan_steps) != int(replan_steps)
        ):
            raise ValueError(
                f"cannot reuse sample_id {sample_id!r}: replan_steps {replan_steps} "
                f"disagrees with manifest {recorded_replan_steps}"
            )
        want_noise = self.noise_bank_path is not None and self.noise_shape is not None
        recorded_noise_sha = prev.get("noise_sha256")
        if want_noise != (recorded_noise_sha is not None):
            raise ValueError(
                f"cannot reuse sample_id {sample_id!r}: noise-bank mode disagrees with "
                f"manifest {self.manifest}"
            )
        if not want_noise:
            return None
        noise = self._generate_noise(suite, task_id, trial_id, replan)
        actual_noise_sha = sha256_array(noise)
        if actual_noise_sha != recorded_noise_sha:
            raise ValueError(
                f"cannot reuse sample_id {sample_id!r}: generated noise sha256 "
                f"{actual_noise_sha} disagrees with manifest {recorded_noise_sha!r}; "
                "use a fresh --dump-observations directory or matching --seed"
            )
        persisted = False
        if self.noise_bank_path.exists():
            with np.load(self.noise_bank_path, allow_pickle=False) as existing:
                if sample_id in existing.files:
                    existing_sha = sha256_array(np.array(existing[sample_id]))
                    if existing_sha != recorded_noise_sha:
                        raise ValueError(
                            f"cannot reuse sample_id {sample_id!r}: noise bank "
                            f"{self.noise_bank_path} entry sha256 {existing_sha} disagrees "
                            f"with manifest {recorded_noise_sha!r}"
                        )
                    persisted = True
        buffered = self._noise.get(sample_id)
        if buffered is not None and sha256_array(buffered) != recorded_noise_sha:
            raise ValueError(
                f"cannot reuse sample_id {sample_id!r}: buffered noise disagrees with manifest"
            )
        if not persisted:
            self._noise[sample_id] = noise
        return noise

    def begin_chunk(
        self,
        *,
        images,
        state,
        prompt,
        suite,
        task_id,
        trial_id,
        replan,
        action_step,
        replan_steps: int | None = None,
    ) -> np.ndarray | None:
        """Select a chunk for recording before inference and return its paired noise."""
        self._pending = None
        key = (suite, task_id, trial_id)
        if key != self._episode:
            self._episode, self._in_episode = key, 0
        if isinstance(state, dict):  # named-state families have no single vector
            return None
        if replan < self.skip or (replan - self.skip) % self.every:
            return None
        if self._in_episode >= self.max_per_episode:
            return None
        sample_id = f"mid-{suite}-task{task_id}-trial{trial_id}-replan{replan:04d}"
        if sample_id in self._recorded_entries:
            prev = self._recorded_entries[sample_id]
            noise = self._validate_reuse(
                sample_id,
                prev,
                images=images,
                state=state,
                prompt=prompt,
                suite=suite,
                task_id=task_id,
                trial_id=trial_id,
                replan=replan,
                replan_steps=replan_steps,
            )
            self._pending = {
                "reuse": True,
                "sample_id": sample_id,
                "prev": prev,
                "executed_steps": 0,
            }
            return noise
        if self.total >= self.max_total:
            return None
        noise = None
        if self.noise_bank_path is not None and self.noise_shape is not None:
            noise = self._generate_noise(suite, task_id, trial_id, replan)
        self._pending = {
            "reuse": False,
            "sample_id": sample_id,
            "images": (np.array(images[0], copy=True), np.array(images[1], copy=True)),
            "state": np.array(state, copy=True),
            "prompt": prompt,
            "suite": suite,
            "task_id": task_id,
            "trial_id": trial_id,
            "replan": replan,
            "action_step": action_step,
            "replan_steps": None if replan_steps is None else int(replan_steps),
            "noise": noise,
            "executed_steps": 0,
        }
        return noise

    def note_action_step(self) -> None:
        """Count one simulator step executed from the active chunk."""
        if self._pending is not None:
            self._pending["executed_steps"] += 1

    def finish_chunk(self) -> None:
        """Commit the active chunk capture once its executed step count is known."""
        if self._pending is None:
            return
        pending = self._pending
        self._pending = None
        executed_steps = int(pending["executed_steps"])
        if executed_steps < 1:
            return
        if pending["reuse"]:
            prev_executed = pending["prev"].get("executed_steps")
            if prev_executed is not None and int(prev_executed) != executed_steps:
                raise ValueError(
                    f"cannot reuse sample_id {pending['sample_id']!r}: executed_steps "
                    f"{executed_steps} disagrees with manifest {prev_executed}"
                )
            self._in_episode += 1
            return

        sample_id = pending["sample_id"]
        images = pending["images"]
        path = write_observation_npz(
            self.directory,
            sample_id,
            _observation(images[0], images[1], pending["state"], pending["prompt"]),
        )
        noise = pending["noise"]
        if noise is not None:
            self._noise[sample_id] = noise
        entry = {
            "sample_id": sample_id,
            "suite": pending["suite"],
            "task_id": pending["task_id"],
            "trial_id": pending["trial_id"],
            "replan": pending["replan"],
            "action_step": pending["action_step"],
            "executed_steps": executed_steps,
            "path": path.name,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            # Same canonical hash as the comparator, so a manifest entry and a
            # comparison report can be cross-checked without a translation step.
            "noise_sha256": None if noise is None else sha256_array(noise),
        }
        if pending["replan_steps"] is not None:
            entry["replan_steps"] = pending["replan_steps"]
        with self.manifest.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry, sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        self._recorded_entries[sample_id] = entry
        self.total += 1
        self._in_episode += 1

    def record(
        self,
        *,
        images,
        state,
        prompt,
        suite,
        task_id,
        trial_id,
        replan,
        action_step,
        replan_steps: int | None = None,
        executed_steps: int | None = None,
    ):
        """Write one frame immediately when the caller already knows executed steps."""
        noise = self.begin_chunk(
            images=images,
            state=state,
            prompt=prompt,
            suite=suite,
            task_id=task_id,
            trial_id=trial_id,
            replan=replan,
            action_step=action_step,
            replan_steps=replan_steps,
        )
        if self._pending is not None:
            self._pending["executed_steps"] = (
                int(executed_steps)
                if executed_steps is not None
                else int(replan_steps or 1)
            )
            self.finish_chunk()
        return noise

    def flush_noise_bank(self) -> None:
        """Persist buffered noise entries atomically without overwriting conflicts."""
        if self.noise_bank_path is None or not self._noise:
            return
        # A resumed run must keep existing entries and refuse silent overwrites.
        bank: dict[str, np.ndarray] = {}
        if self.noise_bank_path.exists():
            with np.load(self.noise_bank_path, allow_pickle=False) as existing:
                for key in existing.files:
                    bank[key] = np.array(existing[key])
        for key, value in self._noise.items():
            if key in bank and sha256_array(bank[key]) != sha256_array(value):
                raise ValueError(
                    f"noise bank {self.noise_bank_path} already contains different "
                    f"noise for {key!r}; refusing to overwrite"
                )
            bank[key] = value
        self.noise_bank_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.noise_bank_path.with_name(
            self.noise_bank_path.name + ".tmp.npz"
        )
        try:
            with temporary.open("wb") as handle:
                np.savez_compressed(handle, **bank)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self.noise_bank_path)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
        self._noise.clear()

    def close(self) -> None:
        self.flush_noise_bank()


def _two_finger_state(observation):
    return libero_state(observation, finger_joints=2)


_LIBERO_STATES = {
    "pi0_fast": _two_finger_state,
    "pi0fast": _two_finger_state,
    "pi05_drobotics_w8": _two_finger_state,
    "gr00t": libero_gr00t_state,
    "gr00tn1d7": libero_gr00t_state,
    "Gr00tN1d7": libero_gr00t_state,
}
_GR00T_TYPES = frozenset(("gr00t", "gr00tn1d7", "Gr00tN1d7"))

#: The five LIBERO task suites ``--suite all`` expands to, in a stable order.
ALL_SUITES = (
    "libero_10",
    "libero_90",
    "libero_spatial",
    "libero_object",
    "libero_goal",
)

LedgerKey = tuple[str, int, int]  # (suite, task_id, trial_id)


@functools.lru_cache(maxsize=1)
def libero_convention():
    """LIBERO's wire dialect, read from the preset table rather than restated.

    Both backends send the same observation, so both resolve it here: the keys
    the evaluator writes are the keys ``--robot franka_libero`` is defined by.
    Whether a *remote* server was started under that preset is a separate
    question, answered at connect. This costs no CUDA (the engine binding is
    loaded lazily by the policy loader), so the websocket backend pays nothing
    for it.
    """
    from ..presets import get_robot_preset

    return get_robot_preset(LIBERO_PRESET).convention


# --- LIBERO harness: resumable ledger + summary aggregation -------------------


#: In-process options that only ApxInf can honour; ``--engine drobotics`` refuses them
#: instead of dropping them. ``--warm-start`` is here because it feeds the model noise,
#: which the S600 runtime samples for itself.
_APXINF_ONLY = (
    "model_type",
    "checkpoint",
    "device",
    "calibration",
    "tactics",
    "tokenizer",
    "norm_stats",
    "norm_key",
    "num_views",
    "num_flow_steps",
    "flow_start_time",
    "action_horizon",
    "model_seed",
    "warm_start",
    "dump_noise_bank",
)

#: Metadata that identifies a contract-pinned engine, recorded in the run identity.
_CONTRACT_IDENTITY = (
    "engine",
    "runtime",
    "sdk_version",
    "model_type",
    "contract_id",
    "contract_sha256",
    # The contract hash covers the model files, not the code that drives them: a rebuilt
    # worker or a newer apx_drobotics must not resume an older ledger.
    "worker_sha256",
    "apx_drobotics_version",
    # Without it ``contract_sha256`` only implies matching file sizes (see the docstring
    # of ``run_identity``), so an audited run and an unaudited one must not share a ledger.
    "hashes_verified",
)


def run_identity(args: argparse.Namespace, metadata: dict | None = None) -> dict:
    """What a ledger row's result depends on, beyond precision.

    A resumed evaluation must not mix rows produced by different settings into
    one success rate. Every row records this, and :func:`completed_runs` refuses
    a ledger whose rows disagree with the current run. An engine that publishes a
    ``contract_sha256`` in its ``metadata`` is pinned by it: the hash
    stands for the contract's expected SDK and model checksums and its pre/post-processing.
    It says what the files should be, not that they were checked: unless the engine
    re-hashed them (``hashes_verified``, recorded in the identity), only their presence
    and byte sizes were compared.
    """
    identity = {
        "replan_steps": args.replan_steps,
        "max_steps": args.max_steps,
        "seed": args.seed,
        "settle_gripper": args.settle_gripper,
        "wait_steps": WAIT_STEPS,
    }
    if getattr(args, "dump_noise_bank", None) is not None:
        identity["dump_noise_bank"] = True
        identity["dump_skip"] = args.dump_skip
        identity["dump_every"] = args.dump_every
        identity["dump_max_per_episode"] = args.dump_max_per_episode
        identity["dump_max_total"] = args.dump_max_total
    if metadata and "contract_sha256" in metadata:
        identity.update((key, metadata.get(key)) for key in _CONTRACT_IDENTITY)
    return identity


def _check_identity(item: dict, identity: dict, line_number: int) -> None:
    recorded = item.get("identity")
    if recorded is None:
        # Rows written before identities existed. They are accepted for plain runs
        # without a contract or noise-bank capture, so older ledgers stay resumable.
        if "contract_sha256" in identity:
            raise ValueError(
                f"ledger line {line_number} has no run identity, so it cannot be "
                "shown to match the engine's contract; use a new --results-jsonl"
            )
        if identity.get("dump_noise_bank"):
            raise ValueError(
                f"ledger line {line_number} has no run identity, so it cannot be "
                "shown to match --dump-noise-bank capture; use a new --results-jsonl"
            )
        return
    if recorded != identity:
        changed = sorted(
            key
            for key in set(recorded) | set(identity)
            if recorded.get(key) != identity.get(key)
        )
        details = ", ".join(
            f"{key}: ledger {recorded.get(key)!r}, now {identity.get(key)!r}"
            for key in changed
        )
        raise ValueError(
            f"ledger line {line_number} was written by a different run ({details}); "
            "use a new --results-jsonl"
        )


def completed_runs(
    path: pathlib.Path, precision: str, identity: dict | None = None
) -> dict[LedgerKey, dict]:
    """Load the ``status == "completed"`` rows from a resumable ledger.

    Keyed by ``(suite, task_id, trial_id)`` so one ledger can hold several suites
    without ``task_id=0`` colliding across them. The precision guard rejects a
    ledger written at a different precision than the one requested now, and,
    when ``identity`` is given, the identity guard rejects rows written with
    other settings (see :func:`run_identity`).
    """
    result: dict[LedgerKey, dict] = {}
    if not path.exists():
        return result
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        item = json.loads(line)
        item_precision = item.get("precision", "fp8")
        if item_precision != precision:
            raise ValueError(
                f"ledger precision is {item_precision!r}, requested {precision!r} "
                f"at line {line_number}"
            )
        if identity is not None:
            _check_identity(item, identity, line_number)
        if item.get("status") == "completed":
            key: LedgerKey = (
                str(item["suite"]),
                int(item["task_id"]),
                int(item["trial_id"]),
            )
            if key in result:
                raise ValueError(f"duplicate completed run {key} at line {line_number}")
            result[key] = item
    return result


def _fsync_file(path: pathlib.Path) -> None:
    with path.open("rb+") as handle:
        handle.flush()
        os.fsync(handle.fileno())


def append_record(path: pathlib.Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def write_summary(
    path: pathlib.Path,
    ledger: dict[LedgerKey, dict],
    expected_keys: set[LedgerKey],
    precision: str,
    transport: str,
    identity: dict | None = None,
) -> None:
    """Write the aggregate summary, grouped per-suite then per-task."""
    per_suite: dict[str, dict] = {}
    for suite in sorted({key[0] for key in expected_keys}):
        per_task = {}
        for task_id in sorted({t for (s, t, _) in expected_keys if s == suite}):
            rows = [
                row for (s, t, _), row in ledger.items() if s == suite and t == task_id
            ]
            successes = sum(bool(row["success"]) for row in rows)
            per_task[str(task_id)] = {
                "completed": len(rows),
                "successes": successes,
                "success_rate": (successes / len(rows) if rows else None),
            }
        suite_rows = [row for (s, _, _), row in ledger.items() if s == suite]
        suite_successes = sum(bool(row["success"]) for row in suite_rows)
        per_suite[suite] = {
            "completed": len(suite_rows),
            "successes": suite_successes,
            "success_rate": (suite_successes / len(suite_rows) if suite_rows else None),
            "per_task": per_task,
        }
    rows = list(ledger.values())
    document = {
        "schema": "apxinf.libero-eval.v2",
        "suites": sorted({key[0] for key in expected_keys}),
        "transport": transport,
        "precision": precision,
        "identity": identity,
        "expected_runs": len(expected_keys),
        "completed_runs": len(rows),
        "missing_runs": [
            {"suite": suite, "task_id": task, "trial_id": trial}
            for suite, task, trial in sorted(expected_keys - set(ledger))
        ],
        "successes": sum(bool(row["success"]) for row in rows),
        "success_rate": (
            sum(bool(row["success"]) for row in rows) / len(rows) if rows else None
        ),
        "per_suite": per_suite,
        "timing": _aggregate_timing(rows),
        "updated_unix_seconds": time.time(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            handle.write(json.dumps(document, indent=2, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _aggregate_timing(rows: list[dict]) -> dict:
    """Roll the per-episode latency split up to totals + per-inference means.

    Each ``replan`` is one inference call, so per-call means divide a segment's
    summed seconds by the total replan count. Segments are the four
    non-overlapping parts recorded by :func:`run_episode`: ``preprocess``
    (client), ``model`` (pure bare-model), ``server_processor`` (server/policy
    pre/post pipeline) and ``websocket_transport`` (send/recv/serialize; ~0 for
    the in-process backend). ``inference`` is the client's full round-trip wall
    clock, reported for cross-check, not summed into the split. Rows missing a
    segment contribute 0 to it.
    """
    completed = [row for row in rows if row.get("status") == "completed"]
    total_replans = sum(int(row.get("replans", 0)) for row in completed)
    segments = (
        "preprocess_seconds",
        "model_seconds",
        "server_processor_seconds",
        "websocket_transport_seconds",
        "inference_seconds",
    )
    totals = {
        name: sum(float(row.get(name, 0.0)) for row in completed) for name in segments
    }
    per_call_ms = {
        name.replace("_seconds", "_ms"): (
            (value / total_replans * 1000.0) if total_replans else None
        )
        for name, value in totals.items()
    }
    return {
        "episodes": len(completed),
        "total_inference_calls": total_replans,
        "total_seconds": {name: round(value, 6) for name, value in totals.items()},
        "per_call_ms": {
            name: (round(value, 4) if value is not None else None)
            for name, value in per_call_ms.items()
        },
    }


# --- transport backends -------------------------------------------------------


class Backend(Protocol):
    """A transport that maps one observation to an action chunk + timing.

    The rollout is transport-agnostic: it only calls :meth:`infer` and reads the
    two internal timing segments (model vs server/policy processor). Everything
    transport-specific (a socket vs an in-process policy handle) lives behind
    this contract.
    """

    #: Static description sent by / read from the underlying policy.
    metadata: dict
    model_type: str

    def infer(
        self,
        base: np.ndarray,
        wrist: np.ndarray,
        state: np.ndarray,
        prompt: str,
        noise: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None, dict]:
        """Return ``(actions, normalized_actions, timing)``."""
        ...

    def close(self) -> None: ...


def _observation(base, wrist, state, prompt) -> dict:
    """The OpenPI LIBERO observation both backends consume, identical on the wire
    and in-process. Keys come from the preset table, not from constants here."""
    convention = libero_convention()
    return {
        convention.image_keys[0]: base,
        convention.image_keys[1]: wrist,
        convention.state_key: state,
        convention.prompt_key: prompt,
    }


def _assert_server_speaks_the_same_dialect(metadata) -> None:
    """Check published input fields against the evaluator's preset."""
    convention = libero_convention()
    expected = {
        "image_keys": list(convention.image_keys),
        "state_key": convention.state_key,
        "prompt_key": convention.prompt_key,
    }
    mismatches = []
    for field, want in expected.items():
        if field not in metadata:
            continue
        got = metadata[field]
        if isinstance(want, list):
            got = list(got) if isinstance(got, (list, tuple)) else got
        if got != want:
            mismatches.append(f"{field}: server {got!r}, evaluator {want!r}")
    if mismatches:
        raise RuntimeError(
            "server input fields do not match the LIBERO evaluator preset "
            f"--robot {LIBERO_PRESET} -- " + "; ".join(mismatches)
        )


def load_pi05_libero_policy(
    model_dir,
    *,
    precision: str,
    model_type: str | None = "pi05",
    device: str = "cuda:0",
    action_dim: int | None = LIBERO_ACTION_DIM,
    image_keys=None,
    state_key=None,
    prompt_key=None,
    tokenizer_path=None,
    norm_stats=None,
    norm_key: str | None = None,
    checkpoint=None,
    calibration=None,
    tactics=None,
    action_horizon: int | None = None,
    num_views: int | None = None,
    num_flow_steps=None,
    flow_start_time=None,
    discrete_state: bool | None = None,
    seed: int = 0,
    metadata_model_type: str | None = None,
):
    """Load PI0.5 with the same LIBERO wire and processor contract as eval-libero."""
    from ..engine import load_policy

    convention = libero_convention()
    optional = {
        "checkpoint": checkpoint,
        "calibration": calibration,
        "tactics": tactics,
        "tokenizer_path": tokenizer_path,
        "norm_stats": norm_stats,
        "norm_key": norm_key,
        "action_horizon": action_horizon,
        "num_views": num_views,
        "num_flow_steps": num_flow_steps,
        "flow_start_time": flow_start_time,
        "discrete_state": discrete_state,
    }
    return load_policy(
        model_dir,
        model_type=model_type,
        device=device,
        precision=precision,
        action_dim=(action_dim or None),
        image_keys=tuple(image_keys)
        if image_keys is not None
        else convention.image_keys,
        state_key=state_key if state_key is not None else convention.state_key,
        prompt_key=prompt_key if prompt_key is not None else convention.prompt_key,
        seed=seed,
        metadata={
            "precision": precision,
            "policy": "libero",
            "model_type": metadata_model_type or model_type,
        },
        **{name: value for name, value in optional.items() if value is not None},
    )


class WebsocketBackend:
    """Reach an OpenPI-compatible server through the unmodified ``openpi_client``."""

    def __init__(self, host: str, port: int, expected_precision: str) -> None:
        from openpi_client import websocket_client_policy

        # WebsocketClientPolicy honours the ambient proxy; exempt the target host
        # so a loopback / LAN server is reached directly (the old evaluator did
        # the same).
        for variable in ("NO_PROXY", "no_proxy"):
            entries = [item for item in os.environ.get(variable, "").split(",") if item]
            if host not in entries:
                entries.append(host)
            os.environ[variable] = ",".join(entries)
        self._client = websocket_client_policy.WebsocketClientPolicy(host, port)
        # LIBERO scene initialization can monopolize the client process for longer
        # than websockets' 20 s Pong deadline. Keep sending Pings, but do not mistake
        # a slow simulator reset for a dead server. openpi_client offers no public
        # setting for this, so it reaches a private attribute: guard it, and say so
        # if a newer client no longer has it rather than failing on a missing name
        # or silently running with the default deadline.
        connection = getattr(self._client, "_ws", None)
        if connection is not None and hasattr(connection, "ping_timeout"):
            connection.ping_timeout = None
        else:
            LOGGER.warning(
                "openpi_client no longer exposes _ws.ping_timeout; a LIBERO reset that "
                "blocks this process for over 20 s may drop the connection"
            )
        self.metadata = self._client.get_server_metadata()
        self.model_type = self.metadata.get("model_type", "pi05")
        actual_precision = self.metadata.get("precision")
        if actual_precision != expected_precision:
            self.close()
            raise RuntimeError(
                f"server precision is {actual_precision!r}, expected {expected_precision!r}"
            )
        try:
            _assert_server_speaks_the_same_dialect(self.metadata)
        except RuntimeError:
            self.close()
            raise

    def infer(
        self, base, wrist, state, prompt, noise=None
    ) -> tuple[np.ndarray, np.ndarray | None, dict]:
        if noise is not None:
            raise RuntimeError("explicit noise injection requires --backend in-process")
        response = self._client.infer(_observation(base, wrist, state, prompt))
        actions = np.asarray(response["actions"], dtype=np.float32)
        # Only OpenPI-contract keys ride the wire; ``policy_timing`` /
        # ``server_timing`` are the server's tolerated diagnostic namespaces.
        #   policy_timing.infer_ms  = pure model (bare-model infer_rgb)
        #   policy_timing.policy_ms = whole policy (pre + model + post)
        #   server_timing.infer_ms  = event-loop wall clock of policy.infer
        # Missing keys degrade gracefully to zero / to the coarser field.
        policy_timing = response.get("policy_timing", {}) or {}
        server_timing = response.get("server_timing", {}) or {}
        model_ms = float(policy_timing.get("infer_ms", 0.0))
        server_total_ms = float(policy_timing.get("policy_ms", model_ms))
        server_compute_ms = float(server_timing.get("infer_ms", server_total_ms))
        return (
            actions,
            None,
            {
                "model_seconds": model_ms / 1000.0,
                # Server compute the client can see beyond the pure model = the
                # server-side processor pipeline (event-loop wall clock minus model).
                "server_processor_seconds": max(0.0, server_compute_ms - model_ms)
                / 1000.0,
            },
        )

    def close(self) -> None:
        connection = getattr(self._client, "_ws", None)
        if connection is not None:
            connection.close()


class InProcessBackend:
    """Build the policy in this process and call ``policy.infer`` directly.

    Model-agnostic: :func:`apxinf_robo.engine.load_policy` dispatches on the
    checkpoint's ``config.json`` model type (overridable with ``--model-type``),
    so a future ``GrootPolicy`` runs here with no change to this file. ``--engine
    drobotics`` builds the S600 policy, which has the same shape.
    """

    def __init__(self, args: argparse.Namespace) -> None:
        if args.engine == "drobotics":
            from ..presets import build_robot_policy

            # parse_args has already refused the options this engine cannot honour.
            # action_dim and discrete_state are passed on instead: the contract fixes
            # both, so a value that disagrees with it is an error there, not a setting.
            self._policy = build_robot_policy(
                LIBERO_PRESET,
                args.model_dir,
                engine="drobotics",
                precision=args.precision,
                action_dim=args.action_dim,
                discrete_state=args.discrete_state,
            )
            self.metadata = dict(self._policy.metadata)
            self.model_type = self.metadata["model_type"]
            return

        # Lazy: loading the engine pulls in the policy stack; websocket-only
        # users never pay for it.
        from apxinf.policies.auto import _read_model_type

        self.model_type = args.model_type or _read_model_type(args.model_dir)
        if self.model_type == "qwen_drive":
            raise ValueError(
                "Qwen-Drive is a driving planner, not a LIBERO robot policy"
            )

        self._policy = load_pi05_libero_policy(
            args.model_dir,
            precision=args.precision,
            model_type=self.model_type if self.model_type == "pi05" else args.model_type,
            device=args.device,
            action_dim=args.action_dim,
            tokenizer_path=args.tokenizer,
            norm_stats=args.norm_stats,
            norm_key=args.norm_key,
            checkpoint=args.checkpoint,
            calibration=args.calibration,
            tactics=args.tactics,
            action_horizon=args.action_horizon,
            num_views=args.num_views,
            num_flow_steps=args.num_flow_steps,
            flow_start_time=args.flow_start_time,
            discrete_state=args.discrete_state,
            seed=args.model_seed if args.model_seed is not None else args.seed,
            metadata_model_type=self.model_type,
        )
        self.metadata = dict(getattr(self._policy, "metadata", {}))

    def infer(
        self, base, wrist, state, prompt, noise=None
    ) -> tuple[np.ndarray, np.ndarray | None, dict]:
        result = self._policy.infer(
            _observation(base, wrist, state, prompt), noise=noise
        )
        actions = np.asarray(result["actions"], dtype=np.float32)
        normalized = result.get("normalized_actions")
        if normalized is not None:
            normalized = np.asarray(normalized, dtype=np.float32)
        timing = result.get("timing", {}) or {}
        model_ms = float(timing.get("model_ms", 0.0))
        total_ms = float(timing.get("total_ms", model_ms))
        return (
            actions,
            normalized,
            {
                "model_seconds": model_ms / 1000.0,
                "server_processor_seconds": max(0.0, total_ms - model_ms) / 1000.0,
            },
        )

    def close(self) -> None:
        close = getattr(self._policy, "close", None)
        if callable(close):
            close()


def build_backend(args: argparse.Namespace) -> Backend:
    if args.backend == "websocket":
        return WebsocketBackend(args.host, args.port, args.precision)
    return InProcessBackend(args)


# --- rollout ------------------------------------------------------------------


def run_episode(
    env,
    initial_state: np.ndarray,
    suite: str,
    task_id: int,
    trial_id: int,
    prompt: str,
    backend: Backend,
    transport: str,
    seed: int,
    warm_start: bool,
    warm_start_alpha: float,
    replan_steps: int = REPLAN_STEPS,
    settle_gripper: float = -1.0,
    max_steps: int | None = None,
    trace_path: pathlib.Path | None = None,
    recorder: ObservationRecorder | None = None,
) -> dict:
    model_type = getattr(backend, "model_type", "pi05")
    episode_started = time.perf_counter()
    env.reset()
    observation = env.set_init_state(initial_state)
    dummy_action = [0.0] * 6 + [settle_gripper]
    for _ in range(WAIT_STEPS):
        observation, _, _, _ = env.step(dummy_action)

    def digest(array) -> str:
        return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()

    trace = None
    if trace_path is not None:
        trace = {
            "schema": "apxinf.libero-rollout-trace.v1",
            "suite": suite,
            "task_id": task_id,
            "trial_id": trial_id,
            "seed": seed,
            "prompt": prompt,
            "initial_state": np.asarray(initial_state).tolist(),
            "initial_state_sha256": digest(initial_state),
            "settled_observation": {
                "agentview_image_sha256": digest(observation["agentview_image"]),
                "wrist_image_sha256": digest(observation["robot0_eye_in_hand_image"]),
                "eef_pos": np.asarray(observation["robot0_eef_pos"]).tolist(),
                "eef_quat": np.asarray(observation["robot0_eef_quat"]).tolist(),
                "gripper_qpos": np.asarray(observation["robot0_gripper_qpos"]).tolist(),
            },
            "wait_steps": WAIT_STEPS,
            "settle_gripper": settle_gripper,
            "replan_steps": replan_steps,
            "inferences": [],
            "executed_actions": [],
        }

    action_plan: collections.deque[np.ndarray] = collections.deque()
    success = False
    action_steps = 0
    replans = 0
    # Timing is split into four non-overlapping segments so the delivery report
    # can attribute latency:
    #   preprocess  = client-side camera orientation + state assembly (this process)
    #   model       = pure bare-model infer_rgb (backend timing)
    #   server_proc = server/policy pre/post processor pipeline (backend timing)
    #   transport   = round_trip - server compute (~0 for in-process)
    # round_trip (== inference_seconds) is the wall clock around backend.infer and
    # equals transport + server_proc + model up to measurement noise.
    preprocess_seconds = 0.0
    inference_seconds = 0.0
    model_seconds = 0.0
    server_processor_seconds = 0.0
    transport_seconds = 0.0
    first_action_checksum = None
    previous_normalized_chunk = None
    warm_start_replans = 0
    warm_noise_checksum = None
    rng = np.random.default_rng(seed + 1_000_003 * task_id + 10_007 * trial_id)

    step_limit = MAX_STEPS if max_steps is None else max_steps
    while action_steps < step_limit:
        if not action_plan:
            preprocess_started = time.perf_counter()
            images = libero_images(
                observation["agentview_image"],
                observation["robot0_eye_in_hand_image"],
            )
            state = _LIBERO_STATES.get(model_type, libero_state)(observation)
            preprocess_seconds += time.perf_counter() - preprocess_started

            noise = None
            if warm_start and previous_normalized_chunk is not None:
                shift = np.empty_like(previous_normalized_chunk)
                replan = min(replan_steps, shift.shape[0])
                if replan < shift.shape[0]:
                    shift[: shift.shape[0] - replan] = previous_normalized_chunk[
                        replan:
                    ]
                shift[shift.shape[0] - replan :] = previous_normalized_chunk[-1]
                epsilon = rng.standard_normal(previous_normalized_chunk.shape).astype(
                    np.float32
                )
                noise = np.ascontiguousarray(
                    warm_start_alpha * shift + (1.0 - warm_start_alpha) * epsilon,
                    dtype=np.float32,
                )
                warm_start_replans += 1
                if warm_noise_checksum is None:
                    warm_noise_checksum = float(np.abs(noise).sum())

            if recorder is not None:
                dumped_noise = recorder.begin_chunk(
                    images=images,
                    state=state,
                    prompt=prompt,
                    suite=suite,
                    task_id=task_id,
                    trial_id=trial_id,
                    replan=replans,
                    action_step=action_steps,
                    replan_steps=replan_steps,
                )
                if dumped_noise is not None:
                    noise = dumped_noise

            request_started = time.perf_counter()
            actions, normalized_actions, timing = backend.infer(
                images[0], images[1], state, prompt, noise=noise
            )
            if model_type in _GR00T_TYPES:
                actions = libero_gr00t_action(actions)
            round_trip_seconds = time.perf_counter() - request_started
            inference_seconds += round_trip_seconds
            # The action horizon is a checkpoint property (metadata ``action_horizon``),
            # not a fixed 10: the public OpenPI pi0.5 LIBERO config emits H=10, but the
            # native ``pi05_libero_base`` checkpoints emit H=50. The rollout only
            # consumes ``REPLAN_STEPS`` actions per chunk, so any horizon >=
            # REPLAN_STEPS is valid; we only require the correct action width.
            if (
                actions.ndim != 2
                or actions.shape[1] != LIBERO_ACTION_DIM
                or actions.shape[0] < replan_steps
            ):
                raise ValueError(
                    f"expected actions (>= {replan_steps}, {LIBERO_ACTION_DIM}), "
                    f"got {actions.shape}"
                )
            if not np.isfinite(actions).all():
                raise FloatingPointError("backend returned non-finite actions")
            if warm_start:
                if normalized_actions is None:
                    raise RuntimeError("warm-start requires backend normalized_actions")
                if normalized_actions.ndim != 2:
                    raise ValueError(
                        f"expected normalized actions [H, D], got {normalized_actions.shape}"
                    )
                if not np.isfinite(normalized_actions).all():
                    raise FloatingPointError(
                        "backend returned non-finite normalized actions"
                    )
                previous_normalized_chunk = np.ascontiguousarray(
                    normalized_actions, dtype=np.float32
                )

            segment_model = float(timing.get("model_seconds", 0.0))
            segment_processor = float(timing.get("server_processor_seconds", 0.0))
            model_seconds += segment_model
            server_processor_seconds += segment_processor
            transport_seconds += max(
                0.0, round_trip_seconds - segment_model - segment_processor
            )
            if first_action_checksum is None:
                first_action_checksum = float(np.abs(actions).sum())
            if trace is not None:
                trace["inferences"].append(
                    {
                        "at_action_step": action_steps,
                        "base_sha256": digest(images[0]),
                        "wrist_sha256": digest(images[1]),
                        "state": np.asarray(state).tolist()
                        if not isinstance(state, dict)
                        else {
                            key: np.asarray(value).tolist()
                            for key, value in state.items()
                        },
                        "actions": actions.tolist(),
                        "model_seconds": segment_model,
                        "server_processor_seconds": segment_processor,
                        "round_trip_seconds": round_trip_seconds,
                    }
                )
            action_plan.extend(actions[:replan_steps])
            replans += 1

        action = action_plan.popleft()
        observation, _, done, _ = env.step(action.tolist())
        action_steps += 1
        if recorder is not None:
            recorder.note_action_step()
            if not action_plan or done or action_steps >= step_limit:
                recorder.finish_chunk()
        if trace is not None:
            trace["executed_actions"].append(action.tolist())
        if done:
            success = True
            break

    if trace is not None:
        trace["success"] = success
        trace["action_steps"] = action_steps
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = trace_path.with_suffix(trace_path.suffix + ".tmp")
        temporary.write_text(json.dumps(trace, sort_keys=True) + "\n")
        os.replace(temporary, trace_path)

    return {
        "status": "completed",
        "suite": suite,
        "task_id": task_id,
        "trial_id": trial_id,
        "prompt": prompt,
        "success": success,
        "action_steps": action_steps,
        "replans": replans,
        "preprocess_seconds": preprocess_seconds,
        "inference_seconds": inference_seconds,
        "model_seconds": model_seconds,
        "server_processor_seconds": server_processor_seconds,
        "websocket_transport_seconds": transport_seconds,
        "elapsed_seconds": time.perf_counter() - episode_started,
        "first_action_abs_checksum": first_action_checksum,
        "warm_start": warm_start,
        "warm_start_alpha": warm_start_alpha if warm_start else None,
        "warm_start_replans": warm_start_replans,
        "first_warm_noise_abs_checksum": warm_noise_checksum,
        "transport": transport,
        "image_input": "openpi_uint8_hwc",
        "seed": seed,
        **({"trace_path": str(trace_path)} if trace_path is not None else {}),
    }


# --- argument parsing + suite/task resolution ---------------------------------


def _dump_noise_shape(metadata) -> tuple[int, int]:
    """Resolve the model latent shape, never the deployable action width."""
    horizon = metadata.get("action_horizon")
    dim = metadata.get("model_action_dim")
    if not horizon or not dim:
        raise ValueError(
            "--dump-noise-bank requires backend metadata action_horizon and "
            "model_action_dim; action_dim is the deployable width, not the "
            "model latent width"
        )
    return int(horizon), int(dim)


def build_parser() -> argparse.ArgumentParser:
    from ..engines import ENGINES

    parser = argparse.ArgumentParser(
        prog="apxinf-robo eval-libero",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--backend",
        choices=("websocket", "in-process"),
        required=True,
        help="reach the model through a running server, or build it in-process",
    )
    parser.add_argument(
        "--precision", choices=("fp8", "bf16", "int8", "w8"), required=True
    )
    parser.add_argument("--suite", default="libero_10", choices=(*ALL_SUITES, "all"))
    parser.add_argument(
        "--tasks",
        default="all",
        help="'all' (default) or a comma list of task ids, applied within each selected suite",
    )
    parser.add_argument("--trials-per-task", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--model-seed",
        type=int,
        help="in-process model sampling seed (default: reuse --seed)",
    )
    parser.add_argument(
        "--replan-steps",
        type=int,
        default=REPLAN_STEPS,
        help=f"actions executed from each predicted chunk (default: {REPLAN_STEPS})",
    )
    parser.add_argument(
        "--settle-gripper",
        type=float,
        default=-1.0,
        help="seventh action used during the initial settle steps (default: -1)",
    )
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument(
        "--dump-observations",
        type=pathlib.Path,
        default=None,
        help="also save mid-rollout frames (default: off); they use the same NPZ field "
        "names as capture-libero, so one reader serves both",
    )
    parser.add_argument(
        "--dump-skip",
        type=int,
        default=2,
        help="replans skipped per episode before dumping (default: 2)",
    )
    parser.add_argument(
        "--dump-every",
        type=int,
        default=1,
        help="save every Nth replan after the skip (default: 1)",
    )
    parser.add_argument(
        "--dump-max-per-episode",
        type=int,
        default=5,
        help="maximum mid-rollout frames dumped per episode (default: 5)",
    )
    parser.add_argument(
        "--dump-max-total",
        type=int,
        default=50,
        help="maximum mid-rollout frames dumped across the entire run (default: 50)",
    )
    parser.add_argument(
        "--dump-noise-bank",
        type=pathlib.Path,
        default=None,
        help="drive dumped chunks with [horizon, dim] noise derived from "
        "(seed, suite, task, trial, replan) and save it (requires "
        "--dump-observations and --backend in-process; incompatible with "
        "--warm-start); such a run is not numerically comparable to one "
        "without this flag",
    )
    parser.add_argument("--results-jsonl", required=True, type=pathlib.Path)
    parser.add_argument("--summary-json", required=True, type=pathlib.Path)
    parser.add_argument(
        "--trace-dir",
        type=pathlib.Path,
        help="save initial state, observation hashes, each predicted chunk, executed actions and timings",
    )

    websocket = parser.add_argument_group("websocket backend")
    websocket.add_argument("--host", default="127.0.0.1")
    websocket.add_argument("--port", type=int, default=8000)

    in_process = parser.add_argument_group("in-process backend")
    in_process.add_argument(
        "--engine",
        choices=ENGINES,
        default="apxinf",
        help="what runs the model in this process; drobotics needs an S600 board. With "
        "--backend websocket the server decides.",
    )
    in_process.add_argument(
        "--model-dir",
        type=pathlib.Path,
        help="checkpoint directory; for --engine drobotics, the SDK's oellm_runtime_s600 directory",
    )
    in_process.add_argument(
        "--model-type", default=None, help="override config.json model type"
    )
    in_process.add_argument("--checkpoint", type=pathlib.Path)
    in_process.add_argument(
        "--device", default=None, help="ApxInf only (default: cuda:0)"
    )
    in_process.add_argument("--calibration", type=pathlib.Path)
    in_process.add_argument("--tactics", type=pathlib.Path, help=argparse.SUPPRESS)
    in_process.add_argument(
        "--tokenizer",
        type=pathlib.Path,
        help="text tokenizer override; PI0-FAST also needs APXINF_FAST_TOKENIZER",
    )
    in_process.add_argument(
        "--norm-stats",
        type=pathlib.Path,
        help="explicit OpenPI-style norm_stats.json; overrides checkpoint normalization",
    )
    in_process.add_argument("--norm-key")
    in_process.add_argument(
        "--action-dim",
        type=int,
        default=None,
        help="deployable action width (default: 7); 0 keeps the full vector",
    )
    in_process.add_argument(
        "--num-views",
        type=int,
        default=None,
        help="load fewer camera views than the checkpoint declares; LIBERO uses 2",
    )
    in_process.add_argument(
        "--num-flow-steps",
        type=int,
        default=None,
        help="override the checkpoint's diffusion/flow inference steps",
    )
    in_process.add_argument(
        "--flow-start-time",
        type=float,
        default=None,
        help=(
            "override reverse-flow start time; with --warm-start this defaults to "
            "1-alpha, and without --warm-start values below 1.0 run partial flow "
            "from pure noise"
        ),
    )
    in_process.add_argument(
        "--action-horizon",
        type=int,
        default=None,
        help="override the checkpoint's chunk length (default: its config.json "
        f"value; must be >= the {REPLAN_STEPS}-step replan stride)",
    )
    in_process.add_argument("--discrete-state", action="store_true", default=None)

    warm = parser.add_argument_group("warm start")
    warm.add_argument(
        "--warm-start",
        action="store_true",
        help="enable shifted action cache + tail repeat + alpha noise blend + partial flow",
    )
    warm.add_argument(
        "--warm-start-alpha",
        type=float,
        default=0.5,
        help=(
            "cache/noise blend coefficient used only with --warm-start; partial "
            "flow starts at 1-alpha"
        ),
    )
    return parser


def parse_args(argv=None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.engine == "drobotics":
        if args.backend != "in-process":
            parser.error(
                "--engine drobotics applies to --backend in-process; "
                "with --backend websocket the server decides"
            )
        if args.precision != "w8":
            parser.error("--engine drobotics requires --precision w8")
        used = explicit_flags(args, _APXINF_ONLY)
        if used:
            parser.error(refusal(used, "drobotics"))
    elif args.backend == "in-process":
        if args.model_dir is None:
            parser.error("--backend in-process requires --model-dir")
        if args.precision == "w8":
            parser.error("--precision w8 is the S600 model; pass --engine drobotics")
    if args.engine != "drobotics":
        # Defaults that must not look "given" to the check above; see _engine_options.
        if args.device is None:
            args.device = "cuda:0"
        if args.action_dim is None:
            args.action_dim = 7
    if args.norm_stats is not None:
        if args.backend == "websocket":
            parser.error(
                "--norm-stats applies to --backend in-process; for the websocket "
                "backend pass it to `apxinf-robo serve` instead"
            )
        if not args.norm_stats.is_file():
            parser.error("--norm-stats must name an existing file")
    if not (0.0 <= args.warm_start_alpha <= 1.0):
        parser.error("--warm-start-alpha must be in [0, 1]")
    if args.warm_start and args.warm_start_alpha >= 1.0:
        parser.error(
            "--warm-start-alpha must be < 1.0 when --warm-start is enabled "
            "(otherwise the default flow_start_time would be 0)"
        )
    if args.warm_start:
        if args.backend != "in-process":
            parser.error("--warm-start requires --backend in-process")
        if args.num_flow_steps is None:
            args.num_flow_steps = 1
        if args.flow_start_time is None:
            args.flow_start_time = 1.0 - args.warm_start_alpha
        if args.flow_start_time <= 0.0 or args.flow_start_time > 1.0:
            parser.error("--flow-start-time must be in (0, 1]")
    elif args.flow_start_time is not None and args.flow_start_time < 1.0:
        print(
            "warning: --flow-start-time < 1.0 without --warm-start runs partial "
            "flow from pure noise",
            file=sys.stderr,
            flush=True,
        )
    if args.action_horizon is not None:
        # The websocket backend gets its horizon from whatever the server loaded,
        # so accepting the flag here would silently do nothing.
        if args.backend == "websocket":
            parser.error(
                "--action-horizon applies to --backend in-process; for the websocket "
                "backend pass it to `apxinf-robo serve` instead"
            )
        if args.action_horizon < args.replan_steps:
            parser.error(
                f"--action-horizon must be >= {args.replan_steps} (the rollout consumes "
                f"{args.replan_steps} actions per chunk)"
            )
    if args.replan_steps <= 0:
        parser.error("--replan-steps must be positive")
    if args.max_steps <= 0:
        parser.error("--max-steps must be positive")
    if args.trials_per_task <= 0 or args.trials_per_task > 50:
        parser.error("--trials-per-task must be in 1..=50")
    if args.dump_noise_bank is not None:
        if args.dump_observations is None:
            parser.error("--dump-noise-bank requires --dump-observations")
        if args.backend != "in-process":
            parser.error("--dump-noise-bank requires --backend in-process")
        if args.warm_start:
            parser.error(
                "--dump-noise-bank cannot be combined with --warm-start: both own the "
                "chunk noise, and the recorder would silently replace the warm-start one"
            )
        if args.seed < 0:
            parser.error("--seed must be >= 0 when --dump-noise-bank is enabled")
    if args.dump_observations is not None:
        if args.dump_skip < 0:
            parser.error("--dump-skip must be >= 0")
        if args.dump_every < 1:
            parser.error("--dump-every must be >= 1")
        if args.dump_max_per_episode < 1:
            parser.error("--dump-max-per-episode must be >= 1")
        if args.dump_max_total < 1:
            parser.error("--dump-max-total must be >= 1")
    return args


def resolve_suites(name: str) -> list[str]:
    return list(ALL_SUITES) if name == "all" else [name]


def resolve_task_ids(spec: str, n_tasks: int, suite: str) -> list[int]:
    """Task ids for one suite: ``all`` -> ``0..n_tasks-1``; else a validated list."""
    if spec.strip() == "all":
        return list(range(n_tasks))
    task_ids = [int(value) for value in spec.split(",") if value.strip()]
    if sorted(set(task_ids)) != sorted(task_ids):
        raise ValueError(f"--tasks has duplicate ids: {task_ids}")
    out_of_range = [t for t in task_ids if not 0 <= t < n_tasks]
    if out_of_range:
        raise ValueError(
            f"--tasks {out_of_range} out of range for suite {suite!r} (0..{n_tasks - 1})"
        )
    return task_ids


# --- main ---------------------------------------------------------------------


def main(argv=None) -> None:
    args = parse_args(argv)
    transport = "openpi_websocket" if args.backend == "websocket" else "in_process_api"

    from libero.libero import benchmark

    benchmark_dict = benchmark.get_benchmark_dict()
    # Resolve every (suite -> instance, task_ids) up front so the expected-key set
    # and the rollout iterate the exact same scope.
    suites: dict[str, object] = {}
    task_ids_by_suite: dict[str, list[int]] = {}
    for name in resolve_suites(args.suite):
        suite = benchmark_dict[name]()
        suites[name] = suite
        task_ids_by_suite[name] = resolve_task_ids(args.tasks, suite.n_tasks, name)

    expected_keys: set[LedgerKey] = {
        (name, task_id, trial_id)
        for name, task_ids in task_ids_by_suite.items()
        for task_id in task_ids
        for trial_id in range(args.trials_per_task)
    }
    # The backend comes first: the run identity includes what the engine publishes.
    backend = build_backend(args)
    recorder: ObservationRecorder | None = None
    try:
        if args.warm_start and backend.model_type != "pi05":
            raise ValueError(
                "--warm-start is currently defined for PI0.5 flow policies only"
            )
        if args.dump_observations is not None:
            if backend.model_type in _GR00T_TYPES:
                raise ValueError(
                    "--dump-observations is not supported for named-state models "
                    f"such as {backend.model_type!r}"
                )
            noise_shape = None
            if args.dump_noise_bank is not None:
                noise_shape = _dump_noise_shape(backend.metadata)
            recorder = ObservationRecorder(
                args.dump_observations,
                skip=args.dump_skip,
                every=args.dump_every,
                max_per_episode=args.dump_max_per_episode,
                max_total=args.dump_max_total,
                noise_bank=args.dump_noise_bank,
                noise_shape=noise_shape,
                seed=args.seed,
            )
        identity = run_identity(args, backend.metadata)
        ledger = completed_runs(args.results_jsonl, args.precision, identity)
        unexpected = set(ledger) - expected_keys
        if unexpected:
            raise ValueError(
                f"ledger contains runs outside requested scope: {sorted(unexpected)}"
            )
        write_summary(
            args.summary_json,
            ledger,
            expected_keys,
            args.precision,
            transport,
            identity,
        )
        print(f"backend={args.backend} metadata={backend.metadata}", flush=True)
        for name, suite in suites.items():
            for task_id in task_ids_by_suite[name]:
                task = suite.get_task(task_id)
                prompt = str(task.language)
                pending = [
                    trial_id
                    for trial_id in range(args.trials_per_task)
                    if (name, task_id, trial_id) not in ledger
                ]
                if not pending:
                    print(f"{name} task {task_id}: already complete", flush=True)
                    continue
                print(f"{name} task {task_id}: pending trials {pending}", flush=True)
                initial_states = load_libero_init_states(suite, task_id)
                env = make_env(task, args.seed)
                try:
                    for trial_id in pending:
                        episode_key: LedgerKey = (name, task_id, trial_id)
                        completed_record: dict | None = None
                        for attempt in range(1, args.max_attempts + 1):
                            if attempt > 1:
                                persisted = completed_runs(
                                    args.results_jsonl, args.precision, identity
                                )
                                if episode_key in persisted:
                                    completed_record = persisted[episode_key]
                                    break
                            try:
                                if recorder is not None:
                                    recorder.start_episode(name, task_id, trial_id)
                                record = run_episode(
                                    env,
                                    initial_states[trial_id],
                                    name,
                                    task_id,
                                    trial_id,
                                    prompt,
                                    backend,
                                    transport,
                                    args.seed,
                                    args.warm_start,
                                    args.warm_start_alpha,
                                    args.replan_steps,
                                    args.settle_gripper,
                                    args.max_steps,
                                    (
                                        args.trace_dir
                                        / name
                                        / f"task-{task_id}-trial-{trial_id}-attempt-{attempt}.json"
                                        if args.trace_dir is not None
                                        else None
                                    ),
                                    recorder=recorder,
                                )
                                record["attempt"] = attempt
                                record["precision"] = args.precision
                                record["identity"] = identity
                                if recorder is not None:
                                    recorder.flush_noise_bank()
                            except Exception as error:
                                failure = {
                                    "status": "technical_error",
                                    "suite": name,
                                    "task_id": task_id,
                                    "trial_id": trial_id,
                                    "attempt": attempt,
                                    "precision": args.precision,
                                    "identity": identity,
                                    "transport": transport,
                                    "error": repr(error),
                                    "traceback": traceback.format_exc(),
                                    "time_unix_seconds": time.time(),
                                }
                                append_record(args.results_jsonl, failure)
                                print(
                                    f"{name} task={task_id} trial={trial_id} attempt={attempt} "
                                    f"ERROR: {error}",
                                    file=sys.stderr,
                                    flush=True,
                                )
                                if attempt == args.max_attempts:
                                    raise
                                continue

                            # Persist completion record; on uncertain failure (e.g.
                            # fsync error after the line was written), reconcile
                            # against the ledger so we never append a duplicate.
                            try:
                                append_record(args.results_jsonl, record)
                                completed_record = record
                                break
                            except Exception as error:
                                persisted = completed_runs(
                                    args.results_jsonl, args.precision, identity
                                )
                                if episode_key in persisted:
                                    _fsync_file(args.results_jsonl)
                                    completed_record = persisted[episode_key]
                                    break
                                failure = {
                                    "status": "technical_error",
                                    "suite": name,
                                    "task_id": task_id,
                                    "trial_id": trial_id,
                                    "attempt": attempt,
                                    "precision": args.precision,
                                    "identity": identity,
                                    "transport": transport,
                                    "error": repr(error),
                                    "traceback": traceback.format_exc(),
                                    "time_unix_seconds": time.time(),
                                }
                                append_record(args.results_jsonl, failure)
                                print(
                                    f"{name} task={task_id} trial={trial_id} attempt={attempt} "
                                    f"ERROR: {error}",
                                    file=sys.stderr,
                                    flush=True,
                                )
                                if attempt == args.max_attempts:
                                    raise

                        if completed_record is None:
                            raise RuntimeError(
                                f"episode {episode_key} finished without a completed ledger entry"
                            )
                        # Regenerate summary outside the episode retry block from the
                        # persisted ledger so a summary I/O failure can never retry
                        # the episode or duplicate its completion row.
                        ledger = completed_runs(
                            args.results_jsonl, args.precision, identity
                        )
                        write_summary(
                            args.summary_json,
                            ledger,
                            expected_keys,
                            args.precision,
                            transport,
                            identity,
                        )
                        print(
                            f"{name} task={task_id} trial={trial_id} "
                            f"success={completed_record['success']} "
                            f"steps={completed_record['action_steps']} "
                            f"replans={completed_record['replans']} "
                            f"completed={len(ledger)}/{len(expected_keys)}",
                            flush=True,
                        )
                finally:
                    env.close()
    finally:
        try:
            if recorder is not None:
                recorder.close()
        finally:
            backend.close()

    write_summary(
        args.summary_json, ledger, expected_keys, args.precision, transport, identity
    )
    missing = expected_keys - set(ledger)
    if missing:
        raise RuntimeError(f"evaluation incomplete; missing {sorted(missing)}")
    successes = sum(bool(record["success"]) for record in ledger.values())
    suites_label = ",".join(suites)
    print(
        f"LIBERO [{suites_label}] complete: {successes}/{len(expected_keys)} successes",
        flush=True,
    )


if __name__ == "__main__":
    main()
