"""FR3 toolkit: RPent's common tools plus the FR3 primitives and the upstream Franka perception read-outs."""

from __future__ import annotations

import os
import time
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
from robots.fr3 import tools as fr3_tools
from robots.franka import perception as franka_perception
from robots.franka.toolkit import FrankaToolkit
from rpent.session import EnvState
from rpent.tools.toolkit import ToolResult, readonly
from rpent.utils.logging import get_output_dir

#: How far (pixels) back_project looks for a pixel with depth when the requested one has none.
DEPTH_SEARCH_RADIUS_PX = 25
_DEPTH_FILE = {"wrist": "wrist_depth.npy", "third_person": "camera_depth.npy"}


def nearest_pixel_with_depth(
    depth: np.ndarray,
    row: int,
    col: int,
    radius: int = DEPTH_SEARCH_RADIUS_PX,
    tolerance_m: float = 0.04,
) -> tuple[int, int] | None:
    """Nearest pixel to (row, col) whose depth can be trusted.

    A hole in the depth image on a glossy surface is often fringed by outlier pixels from distant reflections. Only pixels whose
    depth agrees with the neighbourhood median (within ``tolerance_m``) count, preferring pixels surrounded by agreeing neighbours.
    """
    h, w = depth.shape
    r0, r1 = max(0, row - radius), min(h, row + radius + 1)
    c0, c1 = max(0, col - radius), min(w, col + radius + 1)
    win = np.asarray(depth[r0:r1, c0:c1], dtype=np.float64)
    valid = np.isfinite(win) & (win > 0.05) & (win < 10.0)
    if not valid.any():
        return None
    good = valid & (np.abs(win - float(np.median(win[valid]))) <= tolerance_m)
    padded = np.pad(good.astype(np.int32), 1)
    around = sum(
        padded[i : i + good.shape[0], j : j + good.shape[1]]
        for i in range(3)
        for j in range(3)
    )
    rr, cc = np.mgrid[r0:r1, c0:c1]
    d2 = (rr - row) ** 2 + (cc - col) ** 2
    for mask in (good & (around >= 6), good):
        if mask.any():
            best = np.where(mask, d2, np.iinfo(np.int64).max)
            i = int(np.argmin(best))
            if best.flat[i] <= radius * radius:
                return int(rr.flat[i]), int(cc.flat[i])
    return None


def back_project_at_height(
    *,
    row: int,
    col: int,
    camera: str,
    height_m: float,
    step: int | None,
    state: EnvState,
) -> dict[str, Any]:
    """Where the line of sight of one pixel of the fixed camera meets the horizontal plane at height_m (robot base frame).

    For a surface of known height this is more accurate in x and y than stereo depth: stereo depth on 9 mm thin letters can read
    3.5 to 9 mm low, shifting the slanted back-projection by 3 to 7 mm in x toward the neighbouring row. Uses the same intrinsics
    and extrinsic calibration as the standard back_project without consulting the depth image."""
    alias = franka_perception._normalize_camera_alias(camera)
    base = {"camera": alias, "pixel": [int(row), int(col)]}
    try:
        height = float(height_m)
        if not (np.isfinite(height) and -0.01 <= height <= 0.30):
            raise ValueError(
                "height_m must be the height above the table in metres, between 0 and 0.30"
            )
        if alias == "wrist":
            raise ValueError(
                "height_m works with camera 'third_person' only; for the wrist camera leave it out"
            )
        step_idx, _ = franka_perception._resolve_step(state, step)
        base["step"] = step_idx
        meta = franka_perception.load_camera_meta(state=state, step=step)
        camera_key, camera_name = franka_perception._resolve_camera_alias(meta, alias)
        intrinsics = np.asarray(
            franka_perception._camera_meta_for_key(meta, camera_key, camera_name).get(
                "intrinsic_K"
            ),
            dtype=np.float64,
        )
        if intrinsics.shape != (3, 3) or not np.isfinite(intrinsics).all():
            raise ValueError(f"intrinsic_K missing for camera {camera_name}")
        if not (0 <= int(row) < 480 * 4 and 0 <= int(col) < 640 * 4):
            raise ValueError(f"pixel ({row},{col}) is outside the image")
        pose = franka_perception.load_calibration_bundle()["external"]["matrix"]
        ray = pose[:3, :3] @ (
            np.linalg.inv(intrinsics) @ np.array([float(col), float(row), 1.0])
        )
        if abs(ray[2]) < 1e-9:
            raise ValueError("this pixel's line of sight never meets that height")
        scale = (height - pose[2, 3]) / ray[2]
        if scale <= 0:
            raise ValueError(
                "this pixel looks above that height (it is not on the table side of the camera)"
            )
        point = pose[:3, 3] + scale * ray
    except Exception as exc:  # noqa: BLE001  (reported to the planner like the upstream tool reports its errors)
        return {**base, "error": str(exc), "error_type": type(exc).__name__}
    xyz = [round(float(v), 5) for v in point]
    return {
        **base,
        "point_base": xyz,
        "world_xyz": xyz,
        "coordinate_frame": "franka_base",
        "height_m": round(height, 4),
        "source": "line_of_sight_at_known_height",
    }


@readonly
def back_project(
    *,
    row: int,
    col: int,
    camera: str,
    step: int | None = None,
    height_m: float | None = None,
    state: EnvState,
) -> dict[str, Any]:
    """Upstream back_project; where the requested pixel has no depth (glossy or dark surface) use the nearest pixel that has.
    With height_m (offered to the planner only when FR3_FLAT=1): the known height replaces the depth image."""
    if height_m is not None:
        return back_project_at_height(
            row=row, col=col, camera=camera, height_m=height_m, step=step, state=state
        )
    out = franka_perception.back_project(
        row=row, col=col, step=step, camera=camera, state=state
    )
    if "error" not in out or "invalid depth" not in str(out.get("error")):
        return out
    name = _DEPTH_FILE.get(str(out.get("camera")))
    try:
        depth = np.asarray(state.load(name, step=out["step"]))
        if depth.ndim != 2:
            raise ValueError("depth image is not 2-D")
        near = nearest_pixel_with_depth(depth, int(row), int(col))
    except Exception:  # noqa: BLE001  (keep the original error if the fallback itself cannot run)
        return out
    if near is None:
        out["hint"] = (
            f"no depth within {DEPTH_SEARCH_RADIUS_PX} pixels of this pixel (glossy or dark surface); "
            "choose a pixel on a matte part of the object"
        )
        return out
    second = franka_perception.back_project(
        row=near[0], col=near[1], step=out["step"], camera=camera, state=state
    )
    if "point_base" not in second:
        return out
    away = float(np.hypot(near[0] - int(row), near[1] - int(col)))
    second["requested_pixel"] = [int(row), int(col)]
    second["used_pixel"] = [near[0], near[1]]
    second["note"] = (
        f"the requested pixel has no depth (glossy or dark surface); used the nearest pixel with depth, "
        f"{away:.0f} pixels away. point_base is the point seen at used_pixel."
    )
    return second


class Fr3Toolkit(FrankaToolkit):
    """Same state capture as the upstream Franka toolkit; FR3 tool set (no VLA, a contact probe, absolute moves)."""

    _tools_module = fr3_tools
    _primitives_cls = fr3_tools.Fr3Primitives

    def __init__(self, **kwargs: Any) -> None:
        # Guard for several motion or gripper calls in ONE model reply (see execute_tool).
        self._chain_reply: int | None = None  # the reply the current chain belongs to
        self._chain_count = 0  # motion / gripper calls seen in that reply
        self._chain_halt: str | None = (
            None  # why the rest of that reply's calls are skipped
        )
        self._chain_last_end = (
            0.0  # when the previous motion / gripper call returned (monotonic clock)
        )
        super().__init__(**kwargs)
        # The routing layer appends one line per model reply to this file BEFORE that reply's tool calls run.
        self._reply_log = Path(
            os.environ.get("RPENT_CALL_LOG")
            or (Path(get_output_dir()) / "escalation.jsonl")
        )

    def _reply_id(self) -> int | None:
        """How many model replies have been logged so far; None when the log cannot be read."""
        try:
            with open(self._reply_log, "rb") as stream:
                return sum(1 for line in stream if b'"request"' in line)
        except OSError:
            return None

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> ToolResult:
        """Motion and gripper calls of one model reply run in the order given; when one of them does not end as planned
        (refused, not reached, stopped by a contact, grasp on nothing, ...) the remaining ones of THAT reply are not
        executed: they were decided before the problem was known. A new reply starts afresh. With
        FR3_ACTIONS_PER_REPLY > 1 a reply may contain that many such calls; further ones are not executed either.
        A skipped call returns {"skipped": true, "reason": ...}: no motion, no new snapshot, and not a tool error."""
        if name not in fr3_tools.ACTION_TOOLS:
            return super().execute_tool(name, input_dict)
        reply = self._reply_id()
        gap = time.monotonic() - self._chain_last_end
        if reply is not None and self._chain_reply is not None:
            same_reply = (
                reply == self._chain_reply and gap < 1.5
            )  # calls of one reply follow each other within milliseconds
        else:
            same_reply = (
                gap < 0.9
            )  # no reply log: fall back to the pause a model reply takes
        if not same_reply:
            self._chain_count, self._chain_halt = 0, None
        self._chain_reply = reply
        self._chain_count += 1
        limit = fr3_tools.ACTIONS_PER_REPLY
        try:
            if self._chain_halt:
                return ToolResult(
                    name=name,
                    result={
                        "skipped": True,
                        "reason": f"not executed, because {self._chain_halt}. Read that result, look at the scene, and decide again.",
                    },
                )
            if limit > 1 and self._chain_count > limit:
                return ToolResult(
                    name=name,
                    result={
                        "skipped": True,
                        "reason": (
                            f"not executed: one reply may contain at most {limit} motion or gripper calls and this was "
                            f"number {self._chain_count}. Send it in your next reply if it is still right."
                        ),
                    },
                )
            self._primitives.last_action = None
            result = super().execute_tool(name, input_dict)
            outcome = self._primitives.last_action
            problem = outcome[1] if outcome else "was not executed"
            if problem:
                self._chain_halt = (
                    f"the earlier call {name} in the same reply {problem}"
                )
            return result
        finally:
            self._chain_last_end = time.monotonic()

    def _register_tools(self) -> None:
        state_handlers = {
            "view_env_state": partial(fr3_tools.view_env_state, state=self._state),
            "back_project": partial(back_project, state=self._state),
        }
        for spec in self._tools_module.TOOLS_SPEC:
            name = spec["name"]
            handler = state_handlers.get(name) or getattr(self._primitives, name)
            self.add_tool(name, spec, handler)

    def solved(self) -> bool:
        """A real robot has no success oracle: the operator judges each episode after it ends."""
        return False
