#!/usr/bin/env python3
"""fr3_env_server.py - RPent ``env.*`` backend for one Franka FR3 driven directly from the Jetson Thor.

Speaks RPent's HTTP RPC wire format (POST /call, JSON, numpy arrays tagged ``__ndarray__``), so RPent's
``robots.franka`` extension attaches with ``--env-endpoint http://127.0.0.1:<port>``. It replaces the RLinf
``RealWorldEnv`` Ray worker of ``robots/franka/env_server.py``:

  arm + hand : Franky 2.0 on libfranka 0.21.3 (built from source on the Thor), real-time check off
  cameras    : two RealSense D435 through pyrealsense2 (colour + depth aligned to colour, metres)

No ``rpent`` import; needs numpy and scipy only. One client at a time; every call is serialised.

Conventions (all poses in the robot base frame):
  * ``tcp_pose`` = [x, y, z, qx, qy, qz, qw] of the TOOL POINT = the grasp point between the fingertips.
    It is the controller's end-effector frame shifted by ``tool_offset_z_m`` along the tool axis, chosen so
    that z = 0 when the fingertips touch the table. So z is the height of the fingertips above the table.
  * ``move_delta`` keeps the orientation; ``rotate_delta`` turns about the tool point (yaw only unless
    ``allow_tilt``).

Safety (enforced here, not left to the planner):
  * workspace box for the tool point, a floor above the table, a per-call distance limit, a yaw range;
  * low speed (``dynamics``), slower when descending;
  * every motion carries a real-time stop if the external force estimate leaves its resting value by more
    than ``contact_stop_n``; a stopped motion returns ok=false with ``stopped_by_contact``;
  * a robot error (reflex) is never cleared automatically: motion calls fail until an operator calls
    ``env.recover_errors`` at the arm;
  * ``--dry-run`` checks and logs every command but sends nothing to the robot.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import signal
import sys
import threading
import time
import traceback
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

DEFAULTS: dict[str, Any] = {
    "robot_ip": "<YOUR_FR3_FCI_IP>",
    "tool_offset_z_m": 0.212,
    "workspace_tool_m": {"x": [0.25, 0.75], "y": [-0.45, 0.45], "z": [0.004, 0.38]},
    "max_move_per_call_m": 0.15,
    "max_yaw_per_call_rad": 0.8,
    "yaw_range_rad": [-1.7, 1.7],
    "allow_tilt": False,
    "dynamics": {"base": 0.05, "descend_factor": 0.6, "probe_factor": 0.2},
    "contact_stop_n": {"z": 6.0, "xy": 8.0, "probe_z": 4.0},
    "move_tolerance_m": 0.005,
    "rotate_tolerance_rad": 0.04,
    "gripper": {
        "speed_m_s": 0.03,
        "grasp_force_n": 20.0,
        "open_threshold_m": 0.07,
        "holding_min_m": 0.006,
    },
    "cameras": {
        "wrist_1": {"serial": "<WRIST_REALSENSE_SERIAL>", "main": True},
        "third_person": {"serial": "<EXTERNAL_REALSENSE_SERIAL>", "main": False},
    },
    "image": {"width": 640, "height": 480, "fps": 30},
    "home_tool_pose": None,
    "travel_z_m": 0.09,
    "home_max_tilt_rad": 0.35,
    "reset_moves": False,
}


# --------------------------------------------------------------------------- wire format (RPent http_rpc)
class NumpyEncoder(json.JSONEncoder):
    def default(self, obj: Any) -> Any:
        if isinstance(obj, np.ndarray):
            return {
                "__ndarray__": base64.b64encode(
                    np.ascontiguousarray(obj).tobytes()
                ).decode("ascii"),
                "dtype": str(obj.dtype),
                "shape": list(obj.shape),
            }
        if isinstance(obj, np.generic):
            item = obj.item()
            if obj.dtype.kind in "biuf" and isinstance(item, (bool, int, float)):
                return {"__npscalar__": item, "dtype": str(obj.dtype)}
        return super().default(obj)


def from_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        if "__ndarray__" in obj and set(obj) <= {"__ndarray__", "dtype", "shape"}:
            raw = base64.b64decode(obj["__ndarray__"])
            return (
                np.frombuffer(raw, dtype=obj.get("dtype"))
                .reshape(obj.get("shape", (-1,)))
                .copy()
            )
        if "__npscalar__" in obj and set(obj) <= {"__npscalar__", "dtype"}:
            return np.dtype(obj["dtype"]).type(obj["__npscalar__"])
        return {k: from_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [from_json(v) for v in obj]
    return obj


def vec3(value: Any, name: str) -> np.ndarray:
    a = np.asarray(value, dtype=np.float64).reshape(-1)
    if a.shape != (3,) or not np.isfinite(a).all():
        raise ValueError(f"{name} must be 3 finite numbers, got {value!r}")
    return a


# --------------------------------------------------------------------------- cameras
class Cameras:
    def __init__(self, cfg: dict[str, Any]) -> None:
        import pyrealsense2 as rs

        self.rs = rs
        self.cfg = cfg
        w, h, fps = cfg["image"]["width"], cfg["image"]["height"], cfg["image"]["fps"]
        self.names = list(cfg["cameras"])
        self.main = next(n for n in self.names if cfg["cameras"][n].get("main"))
        self.extras = sorted(n for n in self.names if n != self.main)
        self.pipes: dict[str, Any] = {}
        self.meta: dict[str, dict[str, Any]] = {}
        self.align = rs.align(rs.stream.color)
        self.io_lock = (
            threading.Lock()
        )  # one reader of the camera pipelines at a time (planner snapshots / recorder)
        self._rec: dict[str, Any] | None = None  # the running recording, if any
        for name in self.names:
            serial = str(cfg["cameras"][name]["serial"])
            pipe = rs.pipeline()
            c = rs.config()
            c.enable_device(serial)
            c.enable_stream(rs.stream.color, w, h, rs.format.rgb8, fps)
            c.enable_stream(rs.stream.depth, w, h, rs.format.z16, fps)
            prof = pipe.start(c)
            i = (
                prof.get_stream(rs.stream.color)
                .as_video_stream_profile()
                .get_intrinsics()
            )
            scale = float(prof.get_device().first_depth_sensor().get_depth_scale())
            raw = {
                "width": int(i.width),
                "height": int(i.height),
                "fx": float(i.fx),
                "fy": float(i.fy),
                "ppx": float(i.ppx),
                "ppy": float(i.ppy),
                "distortion_model": str(i.model),
                "coeffs": [float(v) for v in i.coeffs],
            }
            self.pipes[name] = pipe
            self.meta[name] = {
                "name": name,
                "serial_number": serial,
                "camera_type": "realsense",
                "raw_resolution": [w, h],
                "output_resolution": [w, h],
                "crop_bounds_xyxy": [0, 0, w, h],
                "crop_region": None,
                "depth_scale": scale,
                "depth_aligned_to_color": True,
                "extrinsic_cam2base": None,
                "extrinsic_cam2ee": None,
                "raw_color_intrinsics": raw,
                "intrinsic_K": [
                    [raw["fx"], 0.0, raw["ppx"]],
                    [0.0, raw["fy"], raw["ppy"]],
                    [0.0, 0.0, 1.0],
                ],
            }
        for _ in range(45):  # let exposure and the depth stream settle
            for pipe in self.pipes.values():
                pipe.wait_for_frames(5000)

    def grab(self, name: str, skip: int = 4) -> tuple[np.ndarray, np.ndarray]:
        pipe = self.pipes[name]
        fs = None
        with self.io_lock:
            for _ in range(skip):  # drop frames queued before the last motion ended
                fs = pipe.wait_for_frames(5000)
        fs = self.align.process(fs)
        rgb = np.asanyarray(fs.get_color_frame().get_data()).copy()
        depth = (
            np.asanyarray(fs.get_depth_frame().get_data()).astype(np.float32)
            * self.meta[name]["depth_scale"]
        )
        return rgb, depth

    def observation(self) -> dict[str, Any]:
        rgb, depth = self.grab(self.main)
        out: dict[str, Any] = {"main_images": rgb, "main_depths": depth}
        if self.extras:
            pairs = [self.grab(n) for n in self.extras]
            out["extra_view_images"] = np.stack([p[0] for p in pairs], 0)
            out["extra_view_depths"] = np.stack([p[1] for p in pairs], 0)
        return out

    def camera_meta(self) -> dict[str, Any]:
        return {
            "source": "fr3_thor_env",
            "image_coordinate_convention": "pixel [u, v] maps to array [v, u]",
            "depth_unit": "m",
            "depth_aligned_to_color": True,
            "cameras": self.meta,
            "observation_camera_map": {
                "main": self.main,
                **{f"extra_{i}": n for i, n in enumerate(self.extras)},
            },
        }

    # ---- continuous recording, for videos of the runs. The recorder thread reads the colour stream of both cameras a few times
    # per second, whatever the arm is doing (motion commands do not hold io_lock), and appends the frames, zlib-packed, to
    # <dir>/frames.bin with one index line per frame in <dir>/frames.jsonl. rec_to_jpeg.py turns that into pictures.
    def record_start(self, path: str, fps: float = 5.0) -> dict[str, Any]:
        if self._rec is not None:
            raise RuntimeError(
                "a recording is already running; call env.record_stop first"
            )
        root = Path(path).expanduser().resolve()
        allowed = (
            Path(
                os.environ.get("FR3_RUNS_DIR")
                or (Path(__file__).resolve().parent / "runs")
            )
            .expanduser()
            .resolve()
        )
        if allowed not in root.parents:
            raise ValueError(f"recordings must go under {allowed}")
        root.mkdir(parents=True, exist_ok=True)
        rec: dict[str, Any] = {
            "dir": root,
            "stop": threading.Event(),
            "n": dict.fromkeys(self.names, 0),
            "t0": time.time(),
            "fps": max(0.5, min(15.0, float(fps))),
            "bytes": 0,
            "error": None,
        }
        rec["thread"] = threading.Thread(
            target=self._record_loop, args=(rec,), name="recorder", daemon=True
        )
        self._rec = rec
        rec["thread"].start()
        return {"ok": True, "dir": str(root), "fps": rec["fps"], "cameras": self.names}

    def _record_loop(self, rec: dict[str, Any]) -> None:
        period = 1.0 / rec["fps"]
        try:
            with (
                open(rec["dir"] / "frames.bin", "ab") as fb,
                open(rec["dir"] / "frames.jsonl", "a", buffering=1) as fi,
            ):
                off = fb.tell()
                nxt = time.time()
                while not rec["stop"].is_set():
                    for name in self.names:
                        with self.io_lock:
                            fs = self.pipes[name].wait_for_frames(2000)
                        t = time.time()
                        img = np.asanyarray(fs.get_color_frame().get_data())
                        if (
                            name == self.main
                        ):  # the wrist view is an inset: half size is enough
                            img = img[::2, ::2]
                        img = np.ascontiguousarray(img)
                        blob = zlib.compress(img.tobytes(), 1)
                        fb.write(blob)
                        fi.write(
                            json.dumps(
                                {
                                    "cam": name,
                                    "t": round(t, 3),
                                    "off": off,
                                    "len": len(blob),
                                    "shape": list(img.shape),
                                }
                            )
                            + "\n"
                        )
                        off += len(blob)
                        rec["n"][name] += 1
                        rec["bytes"] = off
                    fb.flush()
                    nxt += period
                    wait = nxt - time.time()
                    if wait > 0:
                        rec["stop"].wait(wait)
                    else:
                        nxt = time.time()
        except (
            Exception
        ) as exc:  # a recording problem must never disturb the robot side
            rec["error"] = f"{type(exc).__name__}: {exc}"[:300]

    def record_stop(self) -> dict[str, Any]:
        rec = self._rec
        if rec is None:
            return {"ok": True, "was_recording": False}
        rec["stop"].set()
        rec["thread"].join(timeout=6.0)
        self._rec = None
        return {
            "ok": rec["error"] is None,
            "was_recording": True,
            "dir": str(rec["dir"]),
            "frames": rec["n"],
            "seconds": round(time.time() - rec["t0"], 1),
            "bytes": rec["bytes"],
            "error": rec["error"],
        }

    def close(self) -> None:
        try:
            self.record_stop()
        except Exception:
            pass
        for pipe in self.pipes.values():
            try:
                pipe.stop()
            except Exception:
                pass


# --------------------------------------------------------------------------- arm
class RobotErrorState(RuntimeError):
    pass


class Arm:
    def __init__(self, cfg: dict[str, Any], *, dry_run: bool, log) -> None:
        import franky

        self.f = franky
        self.cfg = cfg
        self.dry_run = dry_run
        self.log = log
        self.L = float(cfg["tool_offset_z_m"])
        self.robot = franky.Robot(
            cfg["robot_ip"], realtime_config=franky.RealtimeConfig.Ignore
        )
        self.robot.relative_dynamics_factor = float(cfg["dynamics"]["base"])
        self.gripper = franky.Gripper(cfg["robot_ip"])
        _, q = self._ee()
        home = cfg.get("home_tool_pose")
        self.home_quat = (
            np.array(home[3:7], float) if home else q.copy()
        )  # yaw range is measured from here
        self.home_quat = self.home_quat / np.linalg.norm(self.home_quat)
        self.ref_yaw: float | None = (
            None  # commanded yaw; None = read it from the arm at the next move
        )
        self._finger_gap_m: float | None = (
            None  # a finger distance set on purpose (set_gripper_width); None otherwise
        )

    # ---- reading
    def _ee(self) -> tuple[np.ndarray, np.ndarray]:
        p = self.robot.current_pose.end_effector_pose
        return np.array([float(v) for v in p.translation]), np.array(
            [float(v) for v in p.quaternion]
        )

    def tool_pose(self) -> np.ndarray:
        t, q = self._ee()
        return np.concatenate([t + Rotation.from_quat(q).apply([0.0, 0.0, self.L]), q])

    def _ee_target(self, tool_xyz: np.ndarray, quat: np.ndarray) -> list[float]:
        return [
            float(v)
            for v in tool_xyz - Rotation.from_quat(quat).apply([0.0, 0.0, self.L])
        ]

    def force(self, n: int = 5) -> np.ndarray:
        v = []
        for _ in range(n):
            v.append(np.array([float(x) for x in self.robot.state.O_F_ext_hat_K]))
            time.sleep(0.03)
        return np.median(np.stack(v), 0)

    def yaw_from_home(self, quat: np.ndarray | None = None) -> float:
        q = self._ee()[1] if quat is None else quat
        return float(
            (
                Rotation.from_quat(q) * Rotation.from_quat(self.home_quat).inv()
            ).as_rotvec()[2]
        )

    def _ref_quat(self) -> np.ndarray:
        """The orientation a move holds: the MEASURED one (a move never asks for a rotation it was not told to make).

        Holding a fixed reference orientation instead makes every move carry a tiny corrective rotation and sideways
        shift, which during a slow descent can trigger a Cartesian joint-velocity discontinuity reflex. The small lean
        that accumulates with the measured orientation (~1 degree per episode) is restored by go_home before each episode."""
        return self.tool_pose()[3:]

    def state(self) -> dict[str, Any]:
        st = self.robot.state
        g = self.gripper
        width = float(g.width)
        pose = self.tool_pose()
        f = np.array([float(x) for x in st.O_F_ext_hat_K])
        return {
            "tcp_pose": [round(float(v), 5) for v in pose],
            "tcp_vel": [0.0] * 6,
            "arm_joint_position": [round(float(v), 5) for v in st.q],
            "arm_joint_velocity": [round(float(v), 5) for v in st.dq],
            "tcp_force": [round(float(v), 2) for v in f[:3]],
            "tcp_torque": [round(float(v), 2) for v in f[3:6]],
            "gripper_position": round(width, 4),
            "gripper_open": self._grip_flags(width)[0],
            "gripper_holding_object": self._grip_flags(width)[1],
            "tcp_height_above_table_m": round(float(pose[2]), 4),
            "yaw_from_home_rad": round(self.yaw_from_home(pose[3:]), 4),
            "robot_mode": str(st.robot_mode).split(".")[-1],
            "has_errors": bool(self.robot.has_errors),
        }

    # ---- checks
    def _ready(self) -> None:
        if self.robot.has_errors:
            raise RobotErrorState(
                "the robot is in an error state (reflex or user stop). Nothing is sent until a person "
                "at the arm clears it; the planner cannot clear it."
            )

    def _check_box(self, xyz: np.ndarray, tol: float = 5e-4) -> np.ndarray:
        """Refuse a target outside the workspace box; a target within `tol` of a face (rounding) is moved onto the face."""
        out = np.array(xyz, float)
        for i, axis in enumerate("xyz"):
            lo, hi = self.cfg["workspace_tool_m"][axis]
            if not lo - tol <= out[i] <= hi + tol:
                raise ValueError(
                    f"target {axis} = {out[i]:.3f} m is outside the allowed range [{lo}, {hi}] for the tool point"
                    + (
                        " (the floor is just above the table)"
                        if axis == "z" and out[i] < lo
                        else ""
                    )
                )
            out[i] = min(max(out[i], lo), hi)
        return out

    def _guard(self, f0: np.ndarray, z_thr: float, xy_thr: float):
        M = self.f.Measure
        c = (M.FORCE_Z > f0[2] + z_thr) | (M.FORCE_Z < f0[2] - z_thr)
        c = c | (M.FORCE_X > f0[0] + xy_thr) | (M.FORCE_X < f0[0] - xy_thr)
        c = c | (M.FORCE_Y > f0[1] + xy_thr) | (M.FORCE_Y < f0[1] - xy_thr)
        return self.f.CartesianPoseReaction(c, self.f.CartesianStopMotion())

    def _go(
        self,
        tool_xyz: np.ndarray,
        quat: np.ndarray,
        *,
        factor: float,
        z_thr: float,
        xy_thr: float,
    ) -> dict[str, Any]:
        """One guarded absolute motion of the tool point. Returns what happened; never raises on contact."""
        f0 = self.force()
        if self.dry_run:
            return {
                "dry_run": True,
                "force_before_n": [round(float(v), 2) for v in f0[:3]],
            }
        m = self.f.CartesianMotion(
            self.f.Affine(self._ee_target(tool_xyz, quat), [float(v) for v in quat]),
            self.f.ReferenceType.Absolute,
            float(factor),
        )
        m.add_reaction(self._guard(f0, z_thr, xy_thr))
        try:
            self.robot.move(m)
        except Exception as exc:  # reflex, communication violation, ...
            return {
                "exception": f"{type(exc).__name__}: {exc}"[:300],
                "has_errors": bool(self.robot.has_errors),
            }
        time.sleep(0.25)
        f1 = self.force()
        return {
            "force_before_n": [round(float(v), 2) for v in f0[:3]],
            "force_after_n": [round(float(v), 2) for v in f1[:3]],
        }

    # ---- commands
    def move_delta(self, delta_xyz: Any) -> dict[str, Any]:
        self._ready()
        d = vec3(delta_xyz, "delta_xyz")
        limit = float(self.cfg["max_move_per_call_m"])
        if np.linalg.norm(d) > limit + 1e-9:
            raise ValueError(
                f"delta_xyz is {np.linalg.norm(d):.3f} m long; one call may move at most {limit} m"
            )
        start = self.tool_pose()
        target = self._check_box(start[:3] + d)
        quat = self._ref_quat()
        dyn = self.cfg["dynamics"]
        cs = self.cfg["contact_stop_n"]
        factor = dyn["descend_factor"] if d[2] < -0.002 else 1.0
        info = self._go(target, quat, factor=factor, z_thr=cs["z"], xy_thr=cs["xy"])
        final = self.tool_pose()
        err = float(np.linalg.norm(target - final[:3]))
        tol = float(self.cfg["move_tolerance_m"])
        # A lift that RELEASES a load (closing the soft fingers on an object presses it on the table with several newtons) changes
        # the force estimate just as a contact would, stopping the lift after ~1 mm. Distinguish load release from collision by
        # magnitude: after a release the vertical force magnitude drops below its pre-move value, whereas a collision increases it.
        # On a release, continue ONCE to the same target with a fresh force baseline.
        fb, fa = info.get("force_before_n"), info.get("force_after_n")
        if (
            fb is not None
            and fa is not None
            and err > tol
            and d[2] > 0.002
            and float(final[2] - start[2]) < 0.004
            and abs(fa[2]) < abs(fb[2]) - 3.0
            and not self.robot.has_errors
        ):
            first = {
                "force_before_n": fb,
                "force_after_n": fa,
                "lifted_m": round(float(final[2] - start[2]), 4),
            }
            info = {
                **self._go(target, quat, factor=factor, z_thr=cs["z"], xy_thr=cs["xy"]),
                "load_released_first": first,
            }
            final = self.tool_pose()
            err = float(np.linalg.norm(target - final[:3]))
        out = {
            "ok": bool(err <= tol) or bool(info.get("dry_run")),
            "requested_delta_xyz_base": [float(v) for v in d],
            "start_tcp_pose": start.tolist(),
            "final_tcp_pose": final.tolist(),
            "final_error_m": err,
            "steps_used": 0 if info.get("dry_run") else 1,
            "states": None,
            **info,
        }
        if not out["ok"] and "exception" not in info:
            out["stopped_by_contact"] = True
            out["note"] = (
                "the motion stopped early because the external force changed (contact)"
            )
        return out

    def rotate_delta(self, delta_rpy: Any) -> dict[str, Any]:
        self._ready()
        r = vec3(delta_rpy, "delta_rpy")
        if not self.cfg["allow_tilt"] and (abs(r[0]) > 1e-3 or abs(r[1]) > 1e-3):
            raise ValueError(
                "only yaw is enabled on this rig: delta_rpy must be [0, 0, yaw] (rotation about the base z axis)"
            )
        if np.linalg.norm(r) > float(self.cfg["max_yaw_per_call_rad"]) + 1e-9:
            raise ValueError(
                f"one call may rotate at most {self.cfg['max_yaw_per_call_rad']} rad"
            )
        start = self.tool_pose()
        target_rot = Rotation.from_euler("xyz", r) * Rotation.from_quat(
            self._ref_quat()
        )
        q_new = target_rot.as_quat()
        yaw = self.yaw_from_home(q_new)
        lo, hi = self.cfg["yaw_range_rad"]
        if not lo <= yaw <= hi:
            raise ValueError(
                f"the wrist would be {yaw:.2f} rad from its home yaw; allowed range is [{lo}, {hi}]"
            )
        cs = self.cfg["contact_stop_n"]
        info = self._go(start[:3], q_new, factor=1.0, z_thr=cs["z"], xy_thr=cs["xy"])
        final = self.tool_pose()
        err = float((target_rot * Rotation.from_quat(final[3:]).inv()).magnitude())
        # the commanded yaw stands when the rotation arrived; otherwise the next move reads the yaw from the arm
        self.ref_yaw = (
            yaw
            if (
                err <= float(self.cfg["rotate_tolerance_rad"])
                and not info.get("dry_run")
            )
            else None
        )
        return {
            "ok": bool(err <= float(self.cfg["rotate_tolerance_rad"]))
            or bool(info.get("dry_run")),
            "requested_delta_rpy_base": [float(v) for v in r],
            "start_tcp_pose": start.tolist(),
            "final_tcp_pose": final.tolist(),
            "final_error_rad": err,
            "steps_used": 0 if info.get("dry_run") else 1,
            "states": None,
            **info,
        }

    def _grip_flags(self, width: float) -> tuple[bool, bool]:
        """(open, holding) from the finger distance. Fingers standing at a distance that was set on purpose with
        set_gripper_width count as open and as holding nothing; otherwise the distance alone decides, as before."""
        gc = self.cfg["gripper"]
        gap = getattr(self, "_finger_gap_m", None)
        if gap is not None and abs(width - gap) <= 0.004:
            return True, False
        return bool(width >= gc["open_threshold_m"]), bool(
            gc["holding_min_m"] < width < gc["open_threshold_m"]
        )

    def set_gripper_width(self, width_m: float) -> dict[str, Any]:
        """Bring the two fingers to a given distance without grasping (Franka Hand 'move'), so that the fingertips fit into
        narrow gaps beside an object. 0.02 m to the full opening. Refused while an object is held and the distance asked for
        would squeeze it. Gripper only: the arm does not move."""
        self._ready()
        gc = self.cfg["gripper"]
        info: dict[str, Any] = {}
        w = float(width_m)
        full = 0.08
        if not (np.isfinite(w) and 0.02 - 1e-9 <= w <= full + 1e-9):
            raise ValueError(
                f"width_m must be between 0.02 and {full} m (the distance between the two fingers)"
            )
        before = float(self.gripper.width)
        if self._grip_flags(before)[1] and w < before + 0.002:
            raise ValueError(
                f"the gripper holds an object {before:.3f} m wide; a finger distance of {w:.3f} m would squeeze it. "
                "Open the gripper first."
            )
        if self.dry_run:
            info["dry_run"] = True
        else:
            try:
                self.gripper.move(min(w, full), float(gc["speed_m_s"]))
            except Exception as exc:
                info["exception"] = f"{type(exc).__name__}: {exc}"[:300]
            time.sleep(0.4)
        width = float(self.gripper.width)
        reached = abs(width - w) <= 0.003
        self._finger_gap_m = w if (reached and not info.get("dry_run")) else None
        return {
            "ok": bool(reached) or bool(info.get("dry_run")),
            "target_width_m": round(w, 4),
            "steps_used": 0 if info.get("dry_run") else 1,
            "gripper_width_m": round(width, 4),
            "holding_object": self._grip_flags(width)[1],
            "states": None,
            **info,
        }

    def set_gripper(self, open: bool) -> dict[str, Any]:  # noqa: A002  (RPent's keyword)
        self._ready()
        self._finger_gap_m = None  # a full open / a grasp ends any gap set on purpose
        gc = self.cfg["gripper"]
        info: dict[str, Any] = {}
        if self.dry_run:
            info["dry_run"] = True
        else:
            try:
                if open:
                    self.gripper.open(float(gc["speed_m_s"]))
                else:
                    self.gripper.grasp(
                        0.0,
                        float(gc["speed_m_s"]),
                        float(gc["grasp_force_n"]),
                        0.005,
                        0.1,
                    )
            except Exception as exc:
                info["exception"] = f"{type(exc).__name__}: {exc}"[:300]
            time.sleep(0.4)
        width = float(self.gripper.width)
        is_open = width >= gc["open_threshold_m"]
        return {
            "ok": (is_open == bool(open)) or bool(info.get("dry_run")),
            "target_gripper_open": bool(open),
            "steps_used": 0 if info.get("dry_run") else 1,
            "gripper_width_m": round(width, 4),
            "holding_object": bool(
                gc["holding_min_m"] < width < gc["open_threshold_m"]
            ),
            "states": None,
            **info,
        }

    def lower_until_contact(
        self, max_descent_m: float = 0.05, *, ignore_floor: bool = False
    ) -> dict[str, Any]:
        """Lower the tool point in 4 mm steps at probe speed until the vertical force changes (contact) or the limit/floor."""
        self._ready()
        max_descent_m = float(max_descent_m)
        if not 0.0 < max_descent_m <= 0.12:
            raise ValueError("max_descent_m must be in (0, 0.12]")
        start = self.tool_pose()
        dyn = self.cfg["dynamics"]
        cs = self.cfg["contact_stop_n"]
        floor = -0.004 if ignore_floor else float(self.cfg["workspace_tool_m"]["z"][0])
        contact = False
        trace = []
        reason = "limit"
        if self.dry_run:
            return {
                "ok": True,
                "dry_run": True,
                "contact": False,
                "descended_m": 0.0,
                "start_tcp_pose": start.tolist(),
                "final_tcp_pose": start.tolist(),
                "states": None,
            }
        while True:
            cur = self.tool_pose()
            done = float(start[2] - cur[2])
            step = min(0.004, max_descent_m - done, float(cur[2]) - floor)
            if step < 0.0008:
                reason = "floor" if float(cur[2]) - floor < 0.0008 else "limit"
                break
            f0 = float(self.force(6)[2])
            tgt = cur[:3] - np.array([0.0, 0.0, step])
            m = self.f.CartesianMotion(
                self.f.Affine(
                    self._ee_target(tgt, cur[3:]), [float(v) for v in cur[3:]]
                ),
                self.f.ReferenceType.Absolute,
                float(dyn["probe_factor"]),
            )
            M = self.f.Measure
            m.add_reaction(
                self.f.CartesianPoseReaction(
                    (M.FORCE_Z > f0 + cs["probe_z"]) | (M.FORCE_Z < f0 - cs["probe_z"]),
                    self.f.CartesianStopMotion(),
                )
            )
            try:
                self.robot.move(m)
            except Exception as exc:
                return {
                    "ok": False,
                    "exception": f"{type(exc).__name__}: {exc}"[:300],
                    "contact": False,
                    "descended_m": done,
                    "final_tcp_pose": self.tool_pose().tolist(),
                    "states": None,
                }
            time.sleep(0.25)
            now = self.tool_pose()
            f1 = float(self.force(6)[2])
            trace.append([round(float(now[2]), 4), round(f0, 2), round(f1, 2)])
            if float(now[2] - tgt[2]) > 0.0007 or abs(f1 - f0) > 2.5:
                contact = True
                reason = "contact"
                break
        final = self.tool_pose()
        return {
            "ok": True,
            "contact": contact,
            "stopped_because": reason,
            "descended_m": round(float(start[2] - final[2]), 4),
            "start_tcp_pose": start.tolist(),
            "final_tcp_pose": final.tolist(),
            "trace_z_fbefore_fafter": trace,
            "states": None,
        }

    @staticmethod
    def _angle(q1: Any, q2: Any) -> float:
        """Rotation angle (rad) between two orientations."""
        return float(
            (Rotation.from_quat(q1) * Rotation.from_quat(q2).inv()).magnitude()
        )

    @staticmethod
    def _tilt(q1: Any, q2: Any) -> float:
        """Angle (rad) between the tool axes of two orientations (a rotation about the tool axis does not count)."""
        a = Rotation.from_quat(q1).apply([0.0, 0.0, 1.0])
        b = Rotation.from_quat(q2).apply([0.0, 0.0, 1.0])
        return float(np.arccos(np.clip(a @ b, -1.0, 1.0)))

    def _home(self) -> np.ndarray:
        home = self.cfg.get("home_tool_pose")
        if not home:
            raise ValueError("no home_tool_pose in the backend config")
        home = np.array(home, float)
        if home.shape != (7,):
            raise ValueError("home_tool_pose must be [x, y, z, qx, qy, qz, qw]")
        home[3:] = home[3:] / np.linalg.norm(home[3:])
        return home

    def home_status(self) -> dict[str, Any]:
        """Operator read-out: where the tool is relative to the home pose. No motion."""
        if not self.cfg.get("home_tool_pose"):
            return {"configured": False, "dry_run": self.dry_run}
        home = self._home()
        cur = self.tool_pose()
        gc = self.cfg["gripper"]
        width = float(self.gripper.width)
        perr = float(np.linalg.norm(cur[:3] - home[:3]))
        turn = self._angle(cur[3:], home[3:])
        is_open = bool(width >= gc["open_threshold_m"])
        return {
            "configured": True,
            "dry_run": self.dry_run,
            "home_tool_pose": home.tolist(),
            "tool_pose": cur.tolist(),
            "position_error_m": perr,
            "turn_rad": turn,
            "tilt_rad": self._tilt(cur[3:], home[3:]),
            "travel_z_m": max(float(self.cfg["travel_z_m"]), float(home[2])),
            "gripper_open": is_open,
            "gripper_width_m": round(width, 4),
            "holding_object": self._grip_flags(width)[1],
            "at_home": bool(perr <= 0.01 and turn <= 0.02 and is_open),
            "has_errors": bool(self.robot.has_errors),
        }

    def go_home(self) -> dict[str, Any]:
        """Operator command: go to the home tool pose (position AND orientation) along a safe path: straight up to the
        travel height, across at that height, turn to the home orientation, then to the home height. Every sub-move is
        force-guarded, and the sequence stops at the first sub-move that does not arrive (contact). The gripper is not touched."""
        self._ready()
        home = self._home()
        start = self.tool_pose()
        box = self.cfg["workspace_tool_m"]
        for v, axis, margin in zip(home[:3], "xyz", (0.0, 0.0, 0.0)):
            if not box[axis][0] - margin <= v <= box[axis][1] + margin:
                raise ValueError(
                    f"home {axis} = {v:.3f} m is outside the workspace box"
                )
        for v, axis, lo_m, hi_m in zip(
            start[:3], "xyz", (0.01, 0.01, 0.012), (0.01, 0.01, 0.02)
        ):
            if not box[axis][0] - lo_m <= v <= box[axis][1] + hi_m:
                raise ValueError(
                    f"the tool point is outside the working area ({axis} = {v:.3f} m): not homing automatically from here"
                )
        tilt = self._tilt(start[3:], home[3:])
        max_tilt = float(self.cfg["home_max_tilt_rad"])
        if tilt > max_tilt:
            raise ValueError(
                f"the gripper is tilted {np.degrees(tilt):.0f} deg away from its home direction "
                f"(limit {np.degrees(max_tilt):.0f} deg): not homing automatically from this posture"
            )
        cs = self.cfg["contact_stop_n"]
        tol_m = float(self.cfg["move_tolerance_m"])
        tol_r = float(self.cfg["rotate_tolerance_rad"])
        travel = max(float(self.cfg["travel_z_m"]), float(home[2]))
        lo = np.array([box[a][0] for a in "xyz"])
        hi = np.array([box[a][1] for a in "xyz"])
        out: dict[str, Any] = {
            "ok": False,
            "dry_run": self.dry_run,
            "start_tcp_pose": start.tolist(),
            "home_tool_pose": home.tolist(),
            "legs_done": [],
            "sub_moves": 0,
        }

        def arrived(p: np.ndarray, q: np.ndarray) -> bool:
            now = self.tool_pose()
            return bool(
                np.linalg.norm(now[:3] - p) <= tol_m
                and self._angle(now[3:], q) <= tol_r
            )

        def leg(name: str, xyz: Any, quat: Any) -> str | None:
            """Straight line and shortest rotation to (xyz, quat) in guarded sub-moves. None on arrival, else why it stopped."""
            xyz = np.clip(np.asarray(xyz, float), lo, hi)
            cur = self.tool_pose()
            dist = float(np.linalg.norm(xyz - cur[:3]))
            ang = self._angle(cur[3:], quat)
            if dist < 0.0015 and ang < 0.003:
                return None
            n = max(1, int(np.ceil(dist / 0.15 - 1e-6)), int(np.ceil(ang / 0.6 - 1e-6)))
            rots = Slerp(
                [0.0, 1.0], Rotation.from_quat([cur[3:], np.asarray(quat, float)])
            )
            for i in range(1, n + 1):
                p = np.clip(cur[:3] + (xyz - cur[:3]) * i / n, lo, hi)
                q = rots(i / n).as_quat()
                before = self.tool_pose()
                info = self._go(p, q, factor=1.0, z_thr=cs["z"], xy_thr=cs["xy"])
                out["sub_moves"] += 1
                if info.get("dry_run"):
                    continue
                if "exception" in info:
                    return f"robot exception: {info['exception']}"
                if (
                    not arrived(p, q)
                    and i == 1
                    and name == "up"
                    and float(self.tool_pose()[2] - before[2]) < 0.004
                ):
                    fb, fa = info.get("force_before_n"), info.get("force_after_n")
                    if (
                        fb is not None
                        and fa is not None
                        and abs(fa[2]) < abs(fb[2]) - 3.0
                        and not self.robot.has_errors
                    ):
                        out["load_released_first"] = (
                            True  # a load came off at lift-off (see move_delta): continue once
                        )
                        info = self._go(
                            p, q, factor=1.0, z_thr=cs["z"], xy_thr=cs["xy"]
                        )
                        out["sub_moves"] += 1
                        if "exception" in info:
                            return f"robot exception: {info['exception']}"
                if not arrived(p, q):
                    return "stopped by a contact (the force changed)"
            return None

        cur = self.tool_pose()
        plan = []
        if cur[2] < travel - 0.002:
            plan.append(("up", [cur[0], cur[1], travel], cur[3:]))
        end_quat = (
            home[3:] if self._angle(cur[3:], home[3:]) > 0.0035 else cur[3:]
        )  # below 0.2 deg: keep the orientation
        plan += [
            ("across", [home[0], home[1], travel], cur[3:]),
            ("turn", [home[0], home[1], travel], end_quat),
            ("to the home height", home[:3], end_quat),
        ]
        for name, xyz, quat in plan:
            why = leg(name, xyz, quat)
            if why:
                out.update(stopped_in=name, reason=why)
                break
            out["legs_done"].append(name)
        final = self.tool_pose()
        out.update(
            final_tcp_pose=final.tolist(),
            position_error_m=float(np.linalg.norm(final[:3] - home[:3])),
            turn_rad=self._angle(final[3:], home[3:]),
        )
        out["ok"] = bool(
            "stopped_in" not in out
            and (
                self.dry_run
                or (out["position_error_m"] <= 0.005 and out["turn_rad"] <= 0.02)
            )
        )
        self.ref_yaw = 0.0 if (out["ok"] and not self.dry_run) else None
        return out

    def recover_errors(self) -> dict[str, Any]:
        """Operator command, never offered to the planner."""
        before = bool(self.robot.has_errors)
        if before and not self.dry_run:
            self.robot.recover_from_errors()
        return {"had_errors": before, "has_errors": bool(self.robot.has_errors)}


class NoRobot:
    """Stand-in when the server runs with --no-robot (camera-only tests): fixed pose, every command refused."""

    dry_run = True

    def tool_pose(self) -> np.ndarray:
        return np.array([0.45, 0.0, 0.10, 1.0, 0.0, 0.0, 0.0])

    def state(self) -> dict[str, Any]:
        return {
            "tcp_pose": self.tool_pose().tolist(),
            "tcp_vel": [0.0] * 6,
            "arm_joint_position": [0.0] * 7,
            "arm_joint_velocity": [0.0] * 7,
            "tcp_force": [0.0] * 3,
            "tcp_torque": [0.0] * 3,
            "gripper_position": 0.08,
            "gripper_open": True,
            "gripper_holding_object": False,
            "robot_mode": "NoRobot",
            "has_errors": False,
        }

    def __getattr__(self, name: str):
        def refuse(*a, **k):
            raise RuntimeError(
                f"{name} is unavailable: the server was started with --no-robot"
            )

        return refuse


# --------------------------------------------------------------------------- facade
class Facade:
    ACTION_SCALE = [0.02, 0.1, 1.0]

    def __init__(
        self,
        cfg: dict[str, Any],
        arm: Any,
        cams: Cameras | None,
        log_path: Path,
        dry_run: bool,
    ) -> None:
        self.cfg, self.arm, self.cams, self.dry_run = cfg, arm, cams, dry_run
        self.lock = threading.Lock()
        self.shutdown = threading.Event()
        self.logf = open(log_path, "a", buffering=1)
        self.rpc = {
            "env.get_env_meta": self.get_env_meta,
            "env.reset": self.reset,
            "env.get_robot_state": self.get_robot_state,
            "env.get_observation": self.get_observation,
            "env.get_camera_meta": self.get_camera_meta,
            "env.move_delta": lambda delta_xyz: self.arm.move_delta(delta_xyz),
            "env.rotate_delta": lambda delta_rpy: self.arm.rotate_delta(delta_rpy),
            "env.set_gripper": self.set_gripper,
            "env.chunk_step": self.chunk_step,
            "env.set_gripper_width": self.set_gripper_width,
            "env.lower_until_contact": lambda max_descent_m=0.05: (
                self.arm.lower_until_contact(max_descent_m)
            ),
            "env.go_home": lambda: self.arm.go_home(),
            "env.recover_errors": lambda: self.arm.recover_errors(),
            "env.home_status": lambda: self.arm.home_status(),
            "env.record_start": lambda path, fps=5.0: self._cams().record_start(
                path, fps
            ),
            "env.record_stop": lambda: self._cams().record_stop(),
        }
        self.quiet = {
            "env.get_observation",
            "env.get_camera_meta",
            "env.get_env_meta",
            "env.get_robot_state",
            "env.home_status",
            "healthz",
        }

    def _cams(self) -> Cameras:
        if self.cams is None:
            raise RuntimeError("the server runs without cameras")
        return self.cams

    def get_env_meta(self) -> dict[str, Any]:
        return {
            "ok": True,
            "action_dim": 7,
            "action_scale": self.ACTION_SCALE,
            "use_relative_frame": False,
            "backend": "fr3_thor_franky",
            "dry_run": self.dry_run,
            "home_tool_pose": self.cfg.get("home_tool_pose"),
            "gripper_width_command": True,
            "tcp_frame": "tool point between the fingertips; z = height of the fingertips above the table",
            "limits": {
                "workspace_tool_m": self.cfg["workspace_tool_m"],
                "max_move_per_call_m": self.cfg["max_move_per_call_m"],
                "max_yaw_per_call_rad": self.cfg["max_yaw_per_call_rad"],
                "yaw_range_rad": self.cfg["yaw_range_rad"],
                "allow_tilt": self.cfg["allow_tilt"],
            },
        }

    def get_robot_state(self) -> dict[str, Any]:
        return {
            "raw_base_state": self.arm.state(),
            "action_dim": 7,
            "action_scale": self.ACTION_SCALE,
            "use_relative_frame": False,
        }

    def reset(self) -> dict[str, Any]:
        info: dict[str, Any] = {"moved": False}
        if self.cfg.get("reset_moves") and self.cfg.get("home_tool_pose"):
            info = {
                "moved": True,
                "gripper": self.arm.set_gripper(True),
                "home": self.arm.go_home(),
            }
        return {
            "ok": True,
            "info": info,
            "robot_state": self.get_robot_state(),
            "states": None,
        }

    def get_observation(self) -> dict[str, Any]:
        if self.cams is None:
            return {}
        try:
            return self.cams.observation()
        except Exception as exc:
            self._log(
                {"event": "camera_error", "error": f"{type(exc).__name__}: {exc}"[:300]}
            )
            return {}

    def get_camera_meta(self) -> dict[str, Any] | None:
        return None if self.cams is None else self.cams.camera_meta()

    def set_gripper(self, *, open: bool) -> dict[str, Any]:  # noqa: A002
        out = self.arm.set_gripper(bool(open))
        out["robot_state"] = self.get_robot_state()
        return out

    def set_gripper_width(self, *, width_m: float) -> dict[str, Any]:
        out = self.arm.set_gripper_width(float(width_m))
        out["robot_state"] = self.get_robot_state()
        return out

    def chunk_step(self, *a: Any, **k: Any) -> dict[str, Any]:
        raise RuntimeError(
            "no VLA on this backend: chunk_step / vla_grasp are unavailable"
        )

    def _log(self, rec: dict[str, Any]) -> None:
        rec = {"t": time.strftime("%Y-%m-%dT%H:%M:%S"), **rec}
        try:
            self.logf.write(json.dumps(rec, cls=NumpyEncoder, default=str) + "\n")
        except Exception:
            pass

    def dispatch(self, method: str, args: tuple, kwargs: dict) -> Any:
        if method == "healthz":
            return {"status": "ok"}
        if method == "shutdown":
            self.shutdown.set()
            return {"ok": True}
        handler = self.rpc.get(method)
        if handler is None:
            raise ValueError(f"unknown RPC method: {method!r}")
        t0 = time.time()
        with self.lock:
            try:
                result = handler(*args, **kwargs)
            except Exception as exc:
                self._log(
                    {
                        "method": method,
                        "args": list(args),
                        "kwargs": kwargs,
                        "error": f"{type(exc).__name__}: {exc}"[:400],
                        "elapsed_s": round(time.time() - t0, 3),
                    }
                )
                raise
        if method not in self.quiet:
            self._log(
                {
                    "method": method,
                    "args": list(args),
                    "kwargs": kwargs,
                    "elapsed_s": round(time.time() - t0, 3),
                    "result": {
                        k: v
                        for k, v in result.items()
                        if k not in ("robot_state", "states")
                    }
                    if isinstance(result, dict)
                    else None,
                }
            )
        return result


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def do_POST(self) -> None:
        if self.path != "/call":
            self.send_response(404)
            self.end_headers()
            return
        n = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(n) if n > 0 else b""
        try:
            req = json.loads(body)
            args = tuple(from_json(v) for v in req.get("args", []))
            kwargs = {k: from_json(v) for k, v in (req.get("kwargs") or {}).items()}
            response: dict[str, Any] = {
                "ok": True,
                "result": self.server.facade.dispatch(req["method"], args, kwargs),
            }
        except Exception as exc:
            response = {
                "ok": False,
                "error": str(exc),
                "traceback": "".join(
                    traceback.format_exception(type(exc), exc, exc.__traceback__)
                ),
            }
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        try:
            self.wfile.write(json.dumps(response, cls=NumpyEncoder).encode("utf-8"))
        except (BrokenPipeError, ConnectionResetError):
            pass


def load_config(path: str | None) -> dict[str, Any]:
    cfg = json.loads(json.dumps(DEFAULTS))
    if path:
        user = json.loads(Path(path).expanduser().read_text())
        for k, v in user.items():
            if isinstance(v, dict) and isinstance(cfg.get(k), dict) and k != "cameras":
                cfg[k].update(v)
            else:
                cfg[k] = v
    if os.environ.get("FR3_ROBOT_IP"):
        cfg["robot_ip"] = os.environ["FR3_ROBOT_IP"]
    if os.environ.get("FR3_WRIST_CAMERA_SERIAL") and "wrist_1" in cfg.get(
        "cameras", {}
    ):
        cfg["cameras"]["wrist_1"]["serial"] = os.environ["FR3_WRIST_CAMERA_SERIAL"]
    if os.environ.get("FR3_EXTERNAL_CAMERA_SERIAL") and "third_person" in cfg.get(
        "cameras", {}
    ):
        cfg["cameras"]["third_person"]["serial"] = os.environ[
            "FR3_EXTERNAL_CAMERA_SERIAL"
        ]
    return cfg


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18910)
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="check and log every command, send nothing to the robot",
    )
    ap.add_argument("--no-robot", action="store_true", help="cameras only")
    ap.add_argument("--no-cameras", action="store_true")
    ap.add_argument("--log-dir", default=str(Path(__file__).resolve().parent / "logs"))
    a = ap.parse_args()
    cfg = load_config(a.config)
    Path(a.log_dir).mkdir(parents=True, exist_ok=True)
    log_path = Path(a.log_dir) / f"env_server_{time.strftime('%Y%m%dT%H%M%S')}.jsonl"
    dry = bool(a.dry_run or a.no_robot)
    arm: Any = NoRobot() if a.no_robot else Arm(cfg, dry_run=dry, log=None)
    cams = None if a.no_cameras else Cameras(cfg)
    facade = Facade(cfg, arm, cams, log_path, dry)
    facade._log(
        {
            "event": "start",
            "dry_run": dry,
            "no_robot": a.no_robot,
            "cameras": None if cams is None else cams.names,
            "tool_pose": arm.tool_pose().tolist(),
            "config": {
                k: cfg[k]
                for k in (
                    "tool_offset_z_m",
                    "workspace_tool_m",
                    "dynamics",
                    "contact_stop_n",
                )
            },
        }
    )
    server = ThreadingHTTPServer((a.host, a.port), Handler)
    server.daemon_threads = True
    server.facade = facade  # type: ignore[attr-defined]
    print(
        f"RPC server listening on http://{a.host}:{server.server_address[1]}  (dry_run={dry}, log {log_path})",
        flush=True,
    )
    signal.signal(signal.SIGTERM, lambda *_: facade.shutdown.set())
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        facade.shutdown.wait()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()
        if cams is not None:
            cams.close()
        facade._log({"event": "stop"})
    return 0


if __name__ == "__main__":
    sys.exit(main())
