"""Planner tools for the FR3 rig: bounded, force-guarded primitives. No VLA.

``move_to`` and ``rotate_wrist`` carry the names the planner's routing rule lists as motion tools, so its stall
trigger (four motion results within 1 cm) works on the robot as it does in simulation. Refused commands raise, so
they reach the planner as tool errors (which the rule's consecutive-error trigger counts); a motion stopped by a
contact is not an error, it is reported in the result.
"""

from __future__ import annotations

import functools
import math
import os
from collections.abc import Sequence
from typing import Any

import numpy as np
from robots.franka.tools import (  # noqa: F401  (re-exported: the toolkit looks these up on this module)
    FrankaPrimitives,
    coerce_vec3,
    dump_state,
    view_camera_meta,
    view_env_state,
)
from rpent.utils.logging import get_output_dir


def _env_number(name: str, default: float, lo: float, hi: float) -> float:
    """A number from the environment, clamped to [lo, hi]; the default when unset or unreadable."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    if not math.isfinite(value):
        return default
    return min(hi, max(lo, value))


#: One move_to may travel at most this far. The tool splits a move into guarded backend moves of at most 0.15 m each, so a
#: longer limit adds sub-moves of the same kind, not a different motion. FR3_MAX_MOVE_TO_M (0.10 .. 0.80) overrides it.
MAX_MOVE_TO_M = round(_env_number("FR3_MAX_MOVE_TO_M", 0.30, 0.10, 0.80), 3)
#: How many motion or gripper calls ONE model reply may contain. 1 (default): the prompt asks for one call at a time.
#: FR3_ACTIONS_PER_REPLY (1 .. 6) raises it: the calls of a reply run in the order given and the toolkit stops the chain at
#: the first call that does not end as planned (see Fr3Toolkit.execute_tool).
ACTIONS_PER_REPLY = int(_env_number("FR3_ACTIONS_PER_REPLY", 1, 1, 6))
#: FR3_SKILLS=1 adds two bundled actions, grasp_here and place_here: each runs, in ONE call, the steps that lie between two
#: looks at the scene (descend + close + lift; lower until contact + open + lift). They only call the primitives below.
SKILLS = int(_env_number("FR3_SKILLS", 0, 0, 1)) == 1
#: FR3_FINGER_GAP=1 adds set_finger_gap: bring the fingers to a chosen distance (without grasping) so that the fingertips fit
#: into narrow gaps beside an object. Needs a backend with the env.set_gripper_width command.
FINGER_GAP = int(_env_number("FR3_FINGER_GAP", 0, 0, 1)) == 1
#: FR3_FLAT=1 adds two bundled actions for thin objects that lie low (a letter in its recess, a coin, a card): pick_flat looks at
#: the wrist camera's picture, centres the fingers on the object below, checks that both fingertips come down on free surface,
#: lowers them to the surface with the slow contact probe, closes and lifts; place_flat sets the held object down the same way.
#: It also lets back_project take the object's known top height instead of the depth image. Needs FR3_FINGER_GAP's backend command.
FLAT = int(_env_number("FR3_FLAT", 0, 0, 1)) == 1
#: The tools that move the arm or the gripper.
ACTION_TOOLS = (
    "move_to",
    "rotate_wrist",
    "lower_until_contact",
    "open_gripper",
    "close_gripper",
    "grasp_here",
    "place_here",
    "set_finger_gap",
    "pick_flat",
    "place_flat",
)
#: Height (m) the bundled actions lift to when they are done.
LIFT_Z_M = 0.15
#: place_here first goes down at normal (guarded) speed to this fingertip height, then feels for the surface with ONE slow
#: probe of at most MAX_PROBE_M. From here the probe reaches z = 0.01 m, low enough to set an object down on the table itself,
#: and the whole call stays well inside the planner's 50 s limit for one tool call (the probe moves at about 0.4 cm/s).
PLACE_APPROACH_Z_M = 0.09
#: One lower_until_contact may descend at most this far.
MAX_PROBE_M = 0.08
#: One rotate_wrist may turn at most this far (two guarded backend rotations).
MAX_ROTATE_RAD = 1.6
#: pick_flat looks at the object from this fingertip height (the wrist camera then sees it whole, near the top of its picture).
FLAT_LOOK_Z_M = 0.12
#: pick_flat and place_flat go down at normal (guarded) speed to this fingertip height; the rest is the slow contact probe.
FLAT_APPROACH_Z_M = 0.04
#: pick_flat only takes an object whose centre is this close to the tool point, along and across the finger line, so that it
#: cannot take a neighbour instead (letters in a row are 0.04 m apart: an object within 0.012 m is the one the planner meant) ...
FLAT_MAX_OFFSET_ALONG_M = 0.015
FLAT_MAX_OFFSET_ACROSS_M = 0.012
#: ... and never moves further than this, in total, from where the planner put the arm.
FLAT_MAX_TOTAL_SHIFT_M = 0.020
#: Along the finger line the fingers are centred on the object to within this; across it a correction is only made beyond the
#: dead band (the wrist camera is less certain there, and the finger pads are wide).
FLAT_ALONG_TOL_M = 0.0015
FLAT_ACROSS_DEADBAND_M = 0.006
#: Each fingertip comes down this far beyond its end of the object (first choice, then the alternatives).
FLAT_CLEARANCES_M = (0.006, 0.004, 0.008)
#: How often a lift that was stopped as a "contact" is sent again (see _lift).
FLAT_LIFT_RESENDS = 5
#: After the slow descent the fingertips must be at least this far below the object's top, else one of them sits on something.
FLAT_MIN_BELOW_TOP_M = 0.003
#: place_flat does not let go when the surface is felt higher than this (something lies below the object).
FLAT_MAX_RELEASE_Z_M = 0.020

#: Extra sentences for the tool descriptions when one reply may hold several motion or gripper calls (empty otherwise).
_CHAIN = ACTIONS_PER_REPLY > 1
_HINT_CLOSE = (
    (
        " Grasping is THREE calls sent together in ONE reply, without waiting in between: move_to straight down around the "
        "object, close_gripper, move_to straight up. If the grasp holds nothing, the lift is skipped automatically."
    )
    if _CHAIN
    else ""
)
_HINT_OPEN = (
    (
        " Placing is sent together in ONE reply, without waiting in between: move_to above the target, lower_until_contact, "
        "open_gripper, move_to straight up. If an earlier call of the reply fails, the later ones are skipped automatically."
    )
    if _CHAIN
    else ""
)
_HINT_MOVE = (
    (
        f" One reply may contain up to {ACTIONS_PER_REPLY} motion or gripper calls; they run in order."
    )
    if _CHAIN
    else ""
)

TOOLS_SPEC = [
    {
        "name": "view_env_state",
        "description": (
            "Read one recorded state and its two camera images. Step -1 is the latest. state.robot0_eef_pos is the "
            "tool point [x, y, z] in the robot base frame (metres); z is the height of the fingertips above the table. "
            "image_wrist looks straight down from the hand; image_cam is the fixed external camera that sees the whole table. "
            "Every motion tool returns this same snapshot, so call it only for step 0 or to look at an older step."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"step": {"type": "integer", "default": -1}},
        },
    },
    {
        "name": "back_project",
        "description": (
            "Turn one image pixel into a point in the robot base frame, using the depth image and the camera calibration. "
            "row 0 is the top of the image, col 0 the left; images are 480 rows by 640 columns. camera is 'third_person' "
            "(the external image_cam) or 'wrist'. Returns point_base = [x, y, z] in metres. Pick a pixel at the centre of "
            "the object's top face. Measured on this rig: x and y are within about 5 mm; z can be 1 to 2 cm off (it may even "
            "come out slightly negative), so take heights from the object sizes or from lower_until_contact, not from this "
            "tool; a wrong z does not make x and y wrong. Where a pixel has no depth (glossy or dark surface) the nearest "
            "pixel with depth is used and reported as used_pixel."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "row": {"type": "integer", "minimum": 0},
                "col": {"type": "integer", "minimum": 0},
                "camera": {"type": "string", "enum": ["third_person", "wrist"]},
                "step": {"type": "integer"},
            },
            "required": ["row", "col", "camera"],
        },
    },
    {
        "name": "move_to",
        "description": (
            "Move the tool point in a straight line to xyz = [x, y, z] in the robot base frame (metres), keeping the wrist "
            f"orientation. One call travels at most {MAX_MOVE_TO_M} m; split longer paths into waypoints. The target must lie "
            "inside the workspace box. The motion stops by itself on an unexpected contact (stopped_by_contact). "
            "Check reached and state.robot0_eef_pos in the result." + _HINT_MOVE
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "xyz": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 3,
                    "maxItems": 3,
                }
            },
            "required": ["xyz"],
        },
    },
    {
        "name": "rotate_wrist",
        "description": (
            "Turn the gripper about the vertical axis through the tool point; the tool point stays where it is. Give exactly "
            "one of delta_yaw (relative, radians, positive = counter-clockwise seen from above) or target_yaw (absolute value "
            "of state.yaw_from_home_rad). The fingers close along the line at state.finger_line_angle_rad from the base +x axis."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "delta_yaw": {"type": ["number", "null"]},
                "target_yaw": {"type": ["number", "null"]},
            },
        },
    },
    {
        "name": "lower_until_contact",
        "description": (
            "Lower the tool point slowly and straight down until the arm feels a contact, or until max_descent_m "
            f"(default 0.05, at most {MAX_PROBE_M}) or the floor just above the table is reached. Use it to find a surface: "
            "with an open gripper above an object, or with a held object to set it down gently. Returns contact, "
            "stopped_because and the final height."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"max_descent_m": {"type": "number", "default": 0.05}},
        },
    },
    {
        "name": "open_gripper",
        "description": "Open the gripper fully (0.08 m between the fingers)."
        + _HINT_OPEN,
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "close_gripper",
        "description": (
            "Close the gripper with a gentle grasp force. The result reports gripper_width_m and holding_object "
            "(true when the fingers stopped on something between 0.006 and 0.07 m wide)."
            + _HINT_CLOSE
        ),
        "input_schema": {"type": "object", "properties": {}},
    },
]


SKILL_TOOLS_SPEC = [
    {
        "name": "grasp_here",
        "description": (
            "Grasp the object straight below the tool point, in ONE call: move straight down to grasp_z (the fingertip "
            "height for the grasp: about half the object's height, not below 0.010 m), close the gripper, and lift straight "
            f"up to z = {LIFT_Z_M} m. Call it when the tool point is above the object, its x and y have been checked with the "
            "wrist camera, and the gripper is open. Returns grasped (true when the object is held after the lift) and what "
            "each step did. If the descent is stopped by a contact the arm stays there with the gripper open; if the "
            "fingers close on nothing the gripper is opened again and the arm returns to its start height."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"grasp_z": {"type": "number"}},
            "required": ["grasp_z"],
        },
    },
    {
        "name": "place_here",
        "description": (
            "Put down the held object straight below the tool point, in ONE call: move straight down to the approach "
            f"height (default z = {PLACE_APPROACH_Z_M} m), lower slowly until the object touches the surface (at most "
            f"{MAX_PROBE_M} m further), open the gripper, and lift straight up to z = {LIFT_Z_M} m. Call it when the tool "
            "point is above the target with the object held. Optional approach_z: another approach height (a fingertip "
            "height of at least 0.03 m that is at least 0.03 m above where the fingertips will be when the object rests); a "
            "lower one saves time. Returns placed, released_at_z and what each step did. If no surface is felt the arm "
            "stops and keeps holding the object."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"approach_z": {"type": ["number", "null"]}},
        },
    },
]
if SKILLS:
    TOOLS_SPEC = TOOLS_SPEC + SKILL_TOOLS_SPEC

FLAT_TOOLS_SPEC = [
    {
        "name": "pick_flat",
        "description": (
            "Pick up the flat object that lies straight below the tool point, in ONE call. Call it with the gripper open and "
            f"the tool point above the object (its measured x and y; any height from 0.10 to 0.20 m). It (1) looks at the wrist "
            f"camera's picture from z = {FLAT_LOOK_Z_M} m and finds the coloured object below the tool point, (2) moves the tool "
            "point exactly over it, so do NOT refine the position yourself, (3) checks in the picture that both fingertips will "
            "come down on free surface and brings the fingers to the object's length plus about 0.012 m, (4) descends, lowers the "
            f"fingertips slowly onto the surface and closes the gripper, (5) lifts to z = {LIFT_Z_M} m. top_z is the height of the "
            "object's top face above the table (default 0.009, a letter lying in the board). Returns grasped (true = the object is held: never open the gripper then; if the result has lift_incomplete, just move_to straight up); object (colour, "
            "length_m along the finger line, width_m across it: check that this is the object you wanted); moved_xy_m (the "
            "correction it made); and, when grasped is false, reason and what_to_do. It never closes the fingers when a "
            f"fingertip came down on top of something, and it refuses an object whose centre is more than {FLAT_MAX_OFFSET_ACROSS_M} m beside "
            f"the tool point (or {FLAT_MAX_OFFSET_ALONG_M} m along the finger line): it could be a neighbour of the one you meant."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"top_z": {"type": "number", "default": 0.009}},
        },
    },
    {
        "name": "place_flat",
        "description": (
            "Put down the held flat object straight below the tool point, in ONE call: descend, lower slowly until the surface is "
            f"reached, open the gripper and lift to z = {LIFT_Z_M} m. Call it with the tool point above the target and the object "
            "held. Returns placed and released_at_z. If something already lies below (the surface is felt higher than "
            f"{FLAT_MAX_RELEASE_Z_M} m) it does not let go and moves back up with the object."
        ),
        "input_schema": {"type": "object", "properties": {}},
    },
]
#: With FR3_FLAT=1 back_project can use a known top height instead of the depth image (see toolkit.back_project).
_BACK_PROJECT_HEIGHT = (
    " Optional height_m (third_person camera only): the height above the table of the surface you clicked on, when it is known "
    "(for example 0.009 for the top of a letter lying in the board). The point is then where the pixel's line of sight meets "
    "that height, which is more accurate in x and y than the depth image: on this rig the depth is often 0.005 to 0.010 m off, "
    "and from the slanted view of image_cam that shifts x by about the same amount."
)
if FLAT:
    for _spec in TOOLS_SPEC:
        if _spec["name"] == "back_project":
            # From the slanted fixed camera, a height error shifts x and y as well.
            _spec["description"] = (
                _spec["description"].replace(
                    "; a wrong z does not make x and y wrong", ""
                )
                + _BACK_PROJECT_HEIGHT
            )
            _spec["input_schema"]["properties"]["height_m"] = {
                "type": ["number", "null"]
            }
    TOOLS_SPEC = TOOLS_SPEC + FLAT_TOOLS_SPEC

FINGER_GAP_TOOL_SPEC = {
    "name": "set_finger_gap",
    "description": (
        "Bring the two fingers to width_m apart (0.02 to 0.08 m) WITHOUT grasping, so that the fingertips fit into narrow gaps on "
        "both sides of an object; fully open they are 0.08 m apart and may land on neighbouring objects. Only the fingers move, "
        "the arm stays. Afterwards gripper_open is true, holding_object is false and gripper_width_m shows the distance. Then "
        "descend and call close_gripper to grasp. open_gripper returns to the full opening."
    ),
    "input_schema": {
        "type": "object",
        "properties": {"width_m": {"type": "number"}},
        "required": ["width_m"],
    },
}
if FINGER_GAP:
    TOOLS_SPEC = TOOLS_SPEC + [FINGER_GAP_TOOL_SPEC]


def _round(values: Any, digits: int = 4) -> list[float]:
    return [round(float(v), digits) for v in values]


def action_problem(name: str, out: Any) -> str | None:
    """Why a finished action must stop the rest of a chain of actions; None when it ended as planned."""
    if not isinstance(out, dict):
        return "returned no result"
    if out.get("dry_run"):
        return "ran on the dry-run backend (nothing moved)"
    if out.get("robot_exception"):
        return "raised a robot error"
    if out.get("stopped_by_contact"):
        return "stopped on an unexpected contact"
    if name in ("move_to", "rotate_wrist") and not out.get("reached"):
        return "did not reach its target"
    if name == "lower_until_contact" and not out.get("contact"):
        return "ended without touching anything"
    if name == "close_gripper" and not (out.get("done") and out.get("holding_object")):
        return "closed on nothing"
    if name == "open_gripper" and not out.get("done"):
        return "did not open"
    if name == "set_finger_gap" and not out.get("done"):
        return "did not reach the requested finger distance"
    if name == "grasp_here" and not out.get("grasped"):
        return "did not end with the object held"
    if name == "place_here" and not out.get("placed"):
        return "did not put the object down"
    if name == "pick_flat" and not out.get("grasped"):
        return "did not end with the object held"
    if name == "place_flat" and not out.get("placed"):
        return "did not put the object down"
    return None


def _tracked(name: str):
    """Record on the primitives object how this action ended: ``last_action = (name, problem or None)``."""

    def deco(fn):
        @functools.wraps(fn)
        def wrapper(self, *args, **kwargs):
            self.last_action = (name, "did not finish")
            try:
                out = fn(self, *args, **kwargs)
            except Exception as exc:
                self.last_action = (name, f"was refused ({str(exc)[:160]})")
                raise
            self.last_action = (name, action_problem(name, out))
            return out

        return wrapper

    return deco


class Fr3Primitives(FrankaPrimitives):
    """Planner-facing operations on the FR3 backend. Every limit is also enforced by the backend itself."""

    #: (tool name, problem or None) of the most recent motion or gripper call; None before the first one.
    last_action: tuple[str, str | None] | None = None

    # ---- helpers
    def _limits(self) -> dict[str, Any]:
        return self.env.limits

    def _dry(self, *results: dict[str, Any]) -> bool:
        return any(bool(r.get("dry_run")) for r in results)

    def _check_box(self, xyz: np.ndarray) -> None:
        box = self._limits().get("workspace_tool_m") or {}
        for value, axis in zip(xyz, "xyz"):
            if axis in box:
                lo, hi = (float(v) for v in box[axis])
                if not lo <= float(value) <= hi:
                    raise ValueError(
                        f"target {axis} = {float(value):.3f} m is outside the workspace box [{lo}, {hi}] for the tool point"
                        + (
                            " (z is the fingertip height above the table; the lowest allowed is just above it)"
                            if axis == "z" and value < lo
                            else ""
                        )
                    )

    # ---- motion
    @_tracked("move_to")
    def move_to(self, xyz: Sequence[float]) -> dict[str, Any]:
        return self._move_to_raw(xyz)

    def _move_to_raw(self, xyz: Sequence[float]) -> dict[str, Any]:
        self._check_cancelled()
        target = np.asarray(coerce_vec3(xyz, name="xyz"), dtype=float)
        self._check_box(target)
        start = self.env.tool_xyz()
        distance = float(np.linalg.norm(target - start))
        if distance > MAX_MOVE_TO_M + 1e-6:
            raise ValueError(
                f"the target is {distance:.3f} m from the tool point; one move_to may travel at most {MAX_MOVE_TO_M} m. "
                "Go through an intermediate waypoint."
            )
        if distance < 0.0015:
            return {
                "reached": True,
                "target_xyz": _round(target),
                "final_xyz": _round(start),
                "distance_to_target_m": round(distance, 4),
                "sub_moves": 0,
            }
        step_limit = float(self._limits().get("max_move_per_call_m") or 0.15) - 0.002
        n = max(1, math.ceil(distance / step_limit))
        results: list[dict[str, Any]] = []
        stopped = False
        for i in range(1, n + 1):
            self._check_cancelled()
            waypoint = start + (target - start) * i / n
            result = self.env.move_delta(waypoint - self.env.tool_xyz())
            results.append(result)
            if result.get("dry_run"):
                break
            if (
                result.get("stopped_by_contact")
                or "exception" in result
                or not result.get("ok")
            ):
                stopped = True
                break
        final = self.env.tool_xyz()
        error = float(np.linalg.norm(target - final))
        out: dict[str, Any] = {
            "reached": bool(error <= 0.006) and not stopped,
            "target_xyz": _round(target),
            "final_xyz": _round(final),
            "distance_to_target_m": round(error, 4),
            "sub_moves": len(results),
        }
        last = results[-1]
        if last.get("stopped_by_contact"):
            out["stopped_by_contact"] = True
            out["note"] = (
                "the motion stopped early because the arm felt a contact; do not push further in this direction"
            )
        if "exception" in last:
            out["robot_exception"] = last["exception"]
        if self._dry(*results):
            out.update(
                reached=False,
                dry_run=True,
                note="dry-run backend: the command was checked and logged, the arm did not move",
            )
        return out

    @_tracked("rotate_wrist")
    def rotate_wrist(
        self, delta_yaw: float | None = None, target_yaw: float | None = None
    ) -> dict[str, Any]:
        self._check_cancelled()
        if (delta_yaw is None) == (target_yaw is None):
            raise ValueError("give exactly one of delta_yaw or target_yaw")
        current = float(self.env.get_robot_state()["yaw_from_home_rad"] or 0.0)
        delta = (
            float(delta_yaw) if delta_yaw is not None else float(target_yaw) - current
        )
        if not math.isfinite(delta):
            raise ValueError("the yaw must be a finite number")
        if abs(delta) > MAX_ROTATE_RAD + 1e-6:
            raise ValueError(
                f"one rotate_wrist may turn at most {MAX_ROTATE_RAD} rad; requested {delta:.2f} rad"
            )
        lo, hi = (
            float(v) for v in (self._limits().get("yaw_range_rad") or (-1.7, 1.7))
        )
        if not lo <= current + delta <= hi:
            raise ValueError(
                f"the wrist would be at {current + delta:.2f} rad from its home yaw; the allowed range is [{lo}, {hi}]. "
                "The gripper is symmetric: a yaw differing by pi (3.14 rad) gives the same grasp."
            )
        if abs(delta) < 0.005:
            return {
                "reached": True,
                "yaw_from_home_rad": round(current, 4),
                "requested_delta_yaw": round(delta, 4),
                "sub_moves": 0,
            }
        step_limit = float(self._limits().get("max_yaw_per_call_rad") or 0.8) - 0.01
        n = max(1, math.ceil(abs(delta) / step_limit))
        results: list[dict[str, Any]] = []
        for _ in range(n):
            self._check_cancelled()
            result = self.env.rotate_delta([0.0, 0.0, delta / n])
            results.append(result)
            if "exception" in result or not result.get("ok"):
                break
        final = float(self.env.get_robot_state()["yaw_from_home_rad"] or 0.0)
        out: dict[str, Any] = {
            "reached": bool(abs(final - (current + delta)) <= 0.05)
            and len(results) == n
            and bool(results[-1].get("ok")),
            "yaw_from_home_rad": round(final, 4),
            "requested_delta_yaw": round(delta, 4),
            "sub_moves": len(results),
        }
        if "exception" in results[-1]:
            out["robot_exception"] = results[-1]["exception"]
        if self._dry(*results):
            out.update(
                reached=False,
                dry_run=True,
                note="dry-run backend: the command was checked and logged, the arm did not move",
            )
        return out

    @_tracked("lower_until_contact")
    def lower_until_contact(self, max_descent_m: float = 0.05) -> dict[str, Any]:
        self._check_cancelled()
        limit = float(max_descent_m)
        if not 0.0 < limit <= MAX_PROBE_M + 1e-9:
            raise ValueError(
                f"max_descent_m must be greater than 0 and at most {MAX_PROBE_M}"
            )
        result = self.env.lower_until_contact(limit)
        out: dict[str, Any] = {
            "contact": bool(result.get("contact")),
            "stopped_because": result.get("stopped_because"),
            "descended_m": result.get("descended_m"),
            "final_xyz": _round(
                (result.get("final_tcp_pose") or self.env.tool_xyz())[:3]
            ),
        }
        if "exception" in result:
            out["robot_exception"] = result["exception"]
        if result.get("dry_run"):
            out.update(
                dry_run=True,
                note="dry-run backend: the command was checked and logged, the arm did not move",
            )
        return out

    # ---- gripper
    def _gripper(self, open: bool) -> dict[str, Any]:  # noqa: A002
        self._check_cancelled()
        result = self.env.set_gripper(open=open)
        out: dict[str, Any] = {
            "done": bool(result.get("ok")),
            "gripper_width_m": result.get("gripper_width_m"),
            "holding_object": bool(result.get("holding_object")),
        }
        if "exception" in result:
            out["robot_exception"] = result["exception"]
        if result.get("dry_run"):
            out.update(
                done=False,
                dry_run=True,
                note="dry-run backend: the command was checked and logged, the gripper did not move",
            )
        return out

    @_tracked("open_gripper")
    def open_gripper(self) -> dict[str, Any]:
        return self._gripper(True)

    @_tracked("set_finger_gap")
    def set_finger_gap(self, width_m: float) -> dict[str, Any]:
        self._check_cancelled()
        width = float(width_m)
        if not (math.isfinite(width) and 0.02 - 1e-9 <= width <= 0.08 + 1e-9):
            raise ValueError(
                "width_m must be between 0.02 and 0.08 m (the distance between the two fingers)"
            )
        result = self.env.set_gripper_width(width)
        out: dict[str, Any] = {
            "done": bool(result.get("ok")),
            "gripper_width_m": result.get("gripper_width_m"),
            "holding_object": bool(result.get("holding_object")),
        }
        if "exception" in result:
            out["robot_exception"] = result["exception"]
        if result.get("dry_run"):
            out.update(
                done=False,
                dry_run=True,
                note="dry-run backend: the command was checked and logged, the gripper did not move",
            )
        return out

    # ---- bundled actions (FR3_SKILLS=1): the steps between two looks at the scene, in one call. Only the primitives above.
    @staticmethod
    def _carry_flags(out: dict[str, Any], step: dict[str, Any]) -> None:
        for key in ("stopped_by_contact", "robot_exception", "dry_run"):
            if step.get(key):
                out[key] = step[key]

    @_tracked("grasp_here")
    def grasp_here(self, grasp_z: float) -> dict[str, Any]:
        self._check_cancelled()
        z = float(grasp_z)
        if not math.isfinite(z):
            raise ValueError("grasp_z must be a number")
        if z < 0.010 - 1e-9:
            raise ValueError(
                "grasp_z must be at least 0.010 m (the fingertip height above the table)"
            )
        start = self.env.tool_xyz()
        if z > float(start[2]) - 0.010:
            raise ValueError(
                f"grasp_z = {z:.3f} m is not below the tool point (z = {float(start[2]):.3f} m); grasp_here descends from above the object"
            )
        if not self.env.get_robot_state().get("gripper_open"):
            raise ValueError(
                "the gripper is not open; call open_gripper before grasp_here"
            )
        out: dict[str, Any] = {"grasped": False, "steps": {}}
        down = self._move_to_raw([start[0], start[1], z])
        out["steps"]["descend"] = down
        if not down.get("reached"):
            self._carry_flags(out, down)
            out["stopped_in"] = "descend"
            out["note"] = (
                "the descent did not reach grasp_z, so the gripper was not closed; the arm stays where it stopped"
            )
            out["final_xyz"] = _round(self.env.tool_xyz())
            return out
        closed = self._gripper(False)
        out["steps"]["close"] = closed
        out["gripper_width_m"] = closed.get("gripper_width_m")
        if not closed.get("holding_object"):
            self._carry_flags(out, closed)
            out["steps"]["reopen"] = self._gripper(True)
            out["steps"]["return_up"] = self._move_to_raw(
                [start[0], start[1], start[2]]
            )
            out["stopped_in"] = "close"
            out["note"] = (
                "the fingers closed on nothing; the gripper was opened again and the arm moved back up. Check x, y and grasp_z"
            )
            out["final_xyz"] = _round(self.env.tool_xyz())
            return out
        z_max = float(
            (self._limits().get("workspace_tool_m") or {}).get("z", (0.0, 0.38))[1]
        )
        up = self._move_to_raw(
            [start[0], start[1], min(max(float(start[2]), LIFT_Z_M), z_max)]
        )
        out["steps"]["lift"] = up
        held = bool(self.env.get_robot_state().get("holding_object"))
        out["holding_object"] = held
        out["grasped"] = held and bool(up.get("reached"))
        if not up.get("reached"):
            self._carry_flags(out, up)
            out["stopped_in"] = "lift"
        elif not held:
            out["stopped_in"] = "lift"
            out["note"] = "the gripper no longer holds anything after the lift"
        out["final_xyz"] = _round(self.env.tool_xyz())
        return out

    @_tracked("place_here")
    def place_here(self, approach_z: float | None = None) -> dict[str, Any]:
        self._check_cancelled()
        if not self.env.get_robot_state().get("holding_object"):
            raise ValueError(
                "the gripper holds nothing; place_here puts down a held object"
            )
        start = self.env.tool_xyz()
        out: dict[str, Any] = {"placed": False, "steps": {}}
        az = PLACE_APPROACH_Z_M if approach_z is None else float(approach_z)
        if not math.isfinite(az) or az < 0.03 - 1e-9:
            raise ValueError("approach_z must be a fingertip height of at least 0.03 m")
        if az < float(start[2]) - 0.005:
            down = self._move_to_raw([start[0], start[1], az])
            out["steps"]["approach"] = down
            if not down.get("reached"):
                self._carry_flags(out, down)
                out["stopped_in"] = "approach"
                out["note"] = (
                    "the approach was stopped before the approach height; the object is still held. If it already rests "
                    "on the surface (check the images), open_gripper and move up"
                )
                out["final_xyz"] = _round(self.env.tool_xyz())
                return out
        self._check_cancelled()
        result = self.env.lower_until_contact(MAX_PROBE_M)
        contact = bool(result.get("contact"))
        out["steps"]["lower"] = {
            "contact": contact,
            "stopped_because": result.get("stopped_because"),
            "descended_m": result.get("descended_m"),
        }
        if result.get("dry_run"):
            out["dry_run"] = True
        if "exception" in result:
            out["robot_exception"] = result["exception"]
        if not contact:
            out["stopped_in"] = "lower"
            out["note"] = (
                "no surface was felt; the object is still held. Look at the images before deciding"
            )
            out["final_xyz"] = _round(self.env.tool_xyz())
            return out
        here = self.env.tool_xyz()
        out["released_at_z"] = round(float(here[2]), 4)
        opened = self._gripper(True)
        out["steps"]["open"] = opened
        z_max = float(
            (self._limits().get("workspace_tool_m") or {}).get("z", (0.0, 0.38))[1]
        )
        up = self._move_to_raw([here[0], here[1], min(LIFT_Z_M, z_max)])
        out["steps"]["lift"] = up
        out["placed"] = bool(opened.get("done")) and bool(up.get("reached"))
        if not up.get("reached"):
            self._carry_flags(out, up)
            out["stopped_in"] = "lift"
        out["final_xyz"] = _round(self.env.tool_xyz())
        return out

    @_tracked("close_gripper")
    def close_gripper(self) -> dict[str, Any]:
        return self._gripper(False)

    # ---- bundled actions for flat objects (FR3_FLAT=1). Only the primitives above, plus a look at the wrist camera's picture.
    def _look_below(self, top_z: float):
        """The wrist camera's present picture laid onto the plane at top_z: (View or None, what lies below the tool point)."""
        from robots.fr3 import vision
        from robots.franka import perception as franka_perception

        observation = self.env.get_observation()
        rgb = np.asarray(observation.get("main_images"))
        if rgb.ndim == 4:
            rgb = rgb[0]
        meta = self.env.get_camera_meta() or {}
        name = (meta.get("observation_camera_map") or {}).get("main")
        intrinsics = np.asarray(
            ((meta.get("cameras") or {}).get(name) or {}).get("intrinsic_K"),
            dtype=float,
        )
        if intrinsics.shape != (3, 3):
            return (
                None,
                {"found": False, "reason": "the wrist camera reports no intrinsics"},
                rgb,
            )
        state = self.env.get_robot_state()
        pose = state["raw_base_state"]["tcp_pose"]
        hand_eye = franka_perception.load_calibration_bundle()["wrist"]["matrix"]
        view, found = vision.look_below(
            rgb,
            intrinsics,
            vision.pose7_to_matrix(pose) @ hand_eye,
            pose[:3],
            float(state["finger_line_angle_rad"]),
            top_z,
        )
        return view, found, rgb

    def _save_look(
        self, rgb: np.ndarray, view: Any, found: dict[str, Any], gap: float | None
    ) -> None:
        """Keep what pick_flat saw, for reading a run afterwards: <run>/pick_flat/look_NNN.png. Never fails the action."""
        try:
            from PIL import Image
            from robots.fr3 import vision

            folder = get_output_dir() / "pick_flat"
            folder.mkdir(parents=True, exist_ok=True)
            picture = np.array(rgb[..., :3], dtype=np.uint8)
            if view is not None:
                window = picture[view.r0 : view.r1, view.c0 : view.c1]
                window[~view.inside] = (0.6 * window[~view.inside]).astype(np.uint8)
                blob = found.get("_blob")
                if blob is not None:
                    window[blob] = (0.5 * window[blob] + 127).astype(np.uint8)
                if gap:
                    for sign in (-1.0, 1.0):
                        a = view.along * sign
                        strip = (
                            (np.abs(view.across) <= vision.PAD_HALF_WIDTH_M)
                            & (a >= gap / 2 - vision.TIP_INNER_M)
                            & (a <= gap / 2 + vision.TIP_OUTER_M)
                        )
                        window[strip] = (
                            0.4 * window[strip] + np.array([153, 0, 153])
                        ).astype(np.uint8)
                r = int(round(view.ref_px[0]))
                c = int(round(view.ref_px[1]))
                picture[max(0, r - 6) : r + 7, max(0, c - 1) : c + 2] = (255, 0, 0)
                picture[max(0, r - 1) : r + 2, max(0, c - 6) : c + 7] = (255, 0, 0)
            number = len(list(folder.glob("look_*.png"))) + 1
            Image.fromarray(picture).save(folder / f"look_{number:03d}.png")
        except Exception:  # noqa: BLE001  (a debug picture must never stop the robot's action)
            pass

    @staticmethod
    def _describe(found: dict[str, Any]) -> dict[str, Any]:
        return {
            "colour": found.get("colour"),
            "length_m": round(float(found["length_along_m"]), 3),
            "width_m": round(float(found["width_across_m"]), 3),
        }

    def _lift(self, x: float, y: float, z: float) -> dict[str, Any]:
        """Straight up. Pulling a tight object out of its recess and finger pad rebound alter the vertical force estimate
        and can trigger a contact stop even in free space. The move is re-issued up to FLAT_LIFT_RESENDS times while each
        attempt continues gaining height."""
        up = self._move_to_raw([x, y, z])
        resends = 0
        while (
            not up.get("reached")
            and up.get("stopped_by_contact")
            and not up.get("robot_exception")
            and not up.get("dry_run")
            and resends < FLAT_LIFT_RESENDS
        ):
            self._check_cancelled()
            before = float(self.env.tool_xyz()[2])
            up = self._move_to_raw([x, y, z])
            resends += 1
            up["resent_after_contact"] = resends
            if not up.get("reached") and float(self.env.tool_xyz()[2]) - before < 0.001:
                break  # no height gained: something really is in the way
        return up

    @_tracked("pick_flat")
    def pick_flat(self, top_z: float = 0.009) -> dict[str, Any]:
        self._check_cancelled()
        top = float(top_z)
        if not (math.isfinite(top) and 0.004 <= top <= 0.05):
            raise ValueError(
                "top_z must be the height of the object's top above the table, between 0.004 and 0.05 m"
            )
        state = self.env.get_robot_state()
        if state.get("holding_object"):
            raise ValueError(
                "the gripper already holds something; put it down before pick_flat"
            )
        if not state.get("gripper_open"):
            raise ValueError(
                "the gripper is closed; call open_gripper before pick_flat"
            )
        start = self.env.tool_xyz()
        if not 0.095 <= float(start[2]) <= 0.205:
            raise ValueError(
                f"the tool point is at z = {float(start[2]):.3f} m; call pick_flat from above the object, z between 0.10 and 0.20 m"
            )
        out: dict[str, Any] = {"grasped": False, "steps": {}}

        def stop(
            where: str, reason: str, what_to_do: str, step: dict[str, Any] | None = None
        ) -> dict[str, Any]:
            if step is not None:
                self._carry_flags(out, step)
            out.update(
                stopped_in=where,
                reason=reason,
                what_to_do=what_to_do,
                final_xyz=_round(self.env.tool_xyz()),
            )
            return out

        # 1. to the height the wrist camera looks from
        if abs(float(start[2]) - FLAT_LOOK_Z_M) > 0.004:
            move = self._move_to_raw([start[0], start[1], FLAT_LOOK_Z_M])
            out["steps"]["to_look_height"] = move
            if not move.get("reached"):
                return stop(
                    "to_look_height",
                    "the move to the looking height did not finish",
                    "read the result, look at the images, decide again",
                    move,
                )

        # 2. look, centre the fingers on the object, look again
        found: dict[str, Any] = {}
        view = None
        gap = None
        for attempt in range(3):
            self._check_cancelled()
            view, found, rgb = self._look_below(top)
            if not found.get("found"):
                self._save_look(rgb, view, found, None)
                return stop(
                    "look",
                    "no object below: " + str(found.get("reason")),
                    "the object is not below the tool point: measure it again with back_project on the LATEST image_cam and move_to that x, y at z = 0.12",
                )
            along, across = (
                float(found["offset_along_m"]),
                float(found["offset_across_m"]),
            )
            out["object"] = self._describe(found)
            if attempt == 0:
                out["object_offset_m"] = {
                    "along_fingers": round(along, 4),
                    "across_fingers": round(across, 4),
                }
            if not (
                0.012 <= found["length_along_m"] <= 0.066
                and found["width_across_m"] >= 0.008
            ):
                self._save_look(rgb, view, found, None)
                return stop(
                    "look",
                    "the object below is %.3f m long along the finger line and %.3f m wide: not one graspable flat object"
                    % (found["length_along_m"], found["width_across_m"]),
                    "two objects of one colour may touch, or the finger line is turned the wrong way; look at image_wrist",
                )
            if attempt == 0 and (
                abs(along) > FLAT_MAX_OFFSET_ALONG_M
                or abs(across) > FLAT_MAX_OFFSET_ACROSS_M
            ):
                self._save_look(rgb, view, found, None)
                target = view.offset_to_xy(along, across)
                out["object_xy"] = _round(target)
                return stop(
                    "look",
                    "the nearest object (%s) is %.3f m from the tool point: too far to be sure it is the wanted one"
                    % (found.get("colour"), math.hypot(along, across)),
                    "check in image_cam which object is at object_xy; if it is the wanted one, move_to object_xy at z = 0.12 and call pick_flat again; else measure again with back_project",
                )
            cut = int(found.get("cut_px") or 0) > 0
            shift_along = along if abs(along) > FLAT_ALONG_TOL_M else 0.0
            shift_across = (
                across if (abs(across) > FLAT_ACROSS_DEADBAND_M and not cut) else 0.0
            )
            if shift_along == 0.0 and shift_across == 0.0:
                break
            target = view.offset_to_xy(shift_along, shift_across)
            if float(np.linalg.norm(target - start[:2])) > FLAT_MAX_TOTAL_SHIFT_M:
                self._save_look(rgb, view, found, None)
                return stop(
                    "centre",
                    "centring on the object would move the arm more than %.3f m from where it was called"
                    % FLAT_MAX_TOTAL_SHIFT_M,
                    "measure the object again with back_project on the LATEST image_cam and move_to that x, y at z = 0.12",
                )
            if attempt == 2:
                self._save_look(rgb, view, found, None)
                return stop(
                    "centre",
                    "the fingers could not be centred on the object in two corrections (last offset %.4f m)"
                    % along,
                    "look at image_wrist; the object may be moving or partly hidden",
                )
            self._save_look(rgb, view, found, None)
            move = self._move_to_raw(
                [float(target[0]), float(target[1]), FLAT_LOOK_Z_M]
            )
            out["steps"][f"centre_{attempt + 1}"] = {
                "shift_along_m": round(shift_along, 4),
                "shift_across_m": round(shift_across, 4),
                "reached": move.get("reached"),
            }
            if not move.get("reached"):
                return stop(
                    "centre",
                    "the centring move did not finish",
                    "read the result, look at the images, decide again",
                    move,
                )
        here = self.env.tool_xyz()
        out["moved_xy_m"] = _round(here[:2] - start[:2])

        # 3. the finger gap: each fingertip a few millimetres beyond its end of the object, on free surface
        tried = []
        for clearance in FLAT_CLEARANCES_M:
            candidate = round(
                min(0.078, max(0.020, float(found["length_along_m"]) + 2 * clearance)),
                3,
            )
            landing = view.landing(candidate)
            tried.append(
                {
                    "gap_m": candidate,
                    "occupied": [landing["minus"]["share"], landing["plus"]["share"]],
                }
            )
            if landing["free"]:
                gap = candidate
                break
        self._save_look(rgb, view, found, gap or tried[0]["gap_m"])
        out["fingertip_check"] = tried
        if gap is None:
            return stop(
                "finger_gap",
                "a fingertip would come down on another object, not on free surface",
                "turn the finger line (rotate_wrist) so that both ends of the object have free surface beside them, then call pick_flat again",
            )
        gripper = self.env.set_gripper_width(gap)
        out["finger_gap_m"] = gap
        if not gripper.get("ok") or gripper.get("dry_run"):
            return stop(
                "finger_gap",
                "the fingers did not reach the gap of %.3f m" % gap,
                "look at the state; open_gripper and call pick_flat again",
                gripper,
            )

        # 4. down: fast to the approach height, then the slow contact probe to the surface
        self._check_cancelled()
        down = self._move_to_raw([here[0], here[1], FLAT_APPROACH_Z_M])
        out["steps"]["descend"] = down
        if not down.get("reached"):
            return stop(
                "descend",
                "the descent was stopped before the approach height",
                "do not push further: move up, look at the images, decide again",
                down,
            )
        self._check_cancelled()
        probe = self.env.lower_until_contact(FLAT_APPROACH_Z_M)
        tip_z = float(self.env.tool_xyz()[2])
        out["steps"]["lower"] = {
            "contact": bool(probe.get("contact")),
            "stopped_because": probe.get("stopped_because"),
            "fingertips_at_z": round(tip_z, 4),
        }
        out["fingertips_at_z"] = round(tip_z, 4)
        if "exception" in probe or probe.get("dry_run"):
            if "exception" in probe:
                out["robot_exception"] = probe["exception"]
            if probe.get("dry_run"):
                out["dry_run"] = True
            return stop("lower", "the slow descent did not run", "look at the state")
        if tip_z > top - FLAT_MIN_BELOW_TOP_M:
            up = self._lift(here[0], here[1], FLAT_LOOK_Z_M)
            out["steps"]["back_up"] = up
            return stop(
                "lower",
                "a fingertip came down on top of something (fingertips stopped at z = %.4f m, the object's top is at %.3f m); the fingers were NOT closed"
                % (tip_z, top),
                "call pick_flat again: it looks and centres again. After two such stops in a row, look at image_wrist and re-plan",
                up if not up.get("reached") else None,
            )

        # 5. close and lift
        self._check_cancelled()
        closed = self._gripper(False)
        out["steps"]["close"] = closed
        out["gripper_width_m"] = closed.get("gripper_width_m")
        if not closed.get("holding_object"):
            self._carry_flags(out, closed)
            out["steps"]["reopen"] = self._gripper(True)
            out["steps"]["back_up"] = self._lift(here[0], here[1], FLAT_LOOK_Z_M)
            return stop(
                "close",
                "the fingers closed on nothing",
                "call pick_flat again: it looks and centres again",
            )
        self._check_cancelled()
        up = self._lift(here[0], here[1], LIFT_Z_M)
        out["steps"]["lift"] = up
        held = bool(self.env.get_robot_state().get("holding_object"))
        out["holding_object"] = held
        if not up.get("reached") and held:
            # Object is held even though the lift stopped below target height: report a successful grasp with lift_incomplete
            # so the planner continues upward rather than releasing the grasped piece.
            here_z = float(self.env.tool_xyz()[2])
            out["grasped"] = True
            out["lift_incomplete"] = True
            out["note"] = (
                "The object IS held (holding_object true). Only the lift stopped early, at z = %.3f m. Do NOT open the gripper and "
                "do NOT call pick_flat again: move_to straight up to z = 0.15 from here, then carry the object to its place."
                % here_z
            )
            out["final_xyz"] = _round(self.env.tool_xyz())
            return out
        if not up.get("reached"):
            return stop(
                "lift",
                "the lift was stopped and the gripper holds nothing",
                "look at the images before deciding",
                up,
            )
        if not held:
            out["steps"]["reopen"] = self._gripper(True)
            return stop(
                "lift",
                "the object slipped out of the fingers during the lift",
                "it fell back near where it was: measure it again with back_project on the LATEST image_cam, move there and call pick_flat again",
            )
        out["grasped"] = True
        out["final_xyz"] = _round(self.env.tool_xyz())
        return out

    @_tracked("place_flat")
    def place_flat(self) -> dict[str, Any]:
        self._check_cancelled()
        if not self.env.get_robot_state().get("holding_object"):
            raise ValueError(
                "the gripper holds nothing; place_flat puts down a held object"
            )
        start = self.env.tool_xyz()
        out: dict[str, Any] = {"placed": False, "steps": {}}

        def stop(
            where: str, reason: str, step: dict[str, Any] | None = None
        ) -> dict[str, Any]:
            if step is not None:
                self._carry_flags(out, step)
            out.update(
                stopped_in=where, reason=reason, final_xyz=_round(self.env.tool_xyz())
            )
            return out

        if float(start[2]) > FLAT_APPROACH_Z_M + 0.005:
            down = self._move_to_raw([start[0], start[1], FLAT_APPROACH_Z_M])
            out["steps"]["descend"] = down
            if not down.get("reached"):
                return stop(
                    "descend",
                    "the descent was stopped before the approach height; the object is still held. If it already rests "
                    "on something (look at the images), decide whether to open_gripper there or to move up",
                    down,
                )
        self._check_cancelled()
        probe = self.env.lower_until_contact(FLAT_APPROACH_Z_M)
        here = self.env.tool_xyz()
        reason = probe.get("stopped_because")
        out["steps"]["lower"] = {
            "contact": bool(probe.get("contact")),
            "stopped_because": reason,
            "fingertips_at_z": round(float(here[2]), 4),
        }
        if "exception" in probe:
            out["robot_exception"] = probe["exception"]
        if probe.get("dry_run"):
            out["dry_run"] = True
        if (
            "exception" in probe
            or probe.get("dry_run")
            or not (probe.get("contact") or reason == "floor")
        ):
            return stop(
                "lower", "the surface was not reached; the object is still held"
            )
        if float(here[2]) > FLAT_MAX_RELEASE_Z_M:
            up = self._lift(here[0], here[1], LIFT_Z_M)
            out["steps"]["back_up"] = up
            return stop(
                "lower",
                "something lies below: the surface was felt at z = %.3f m, higher than the table. The object was NOT let go and is "
                "held at z = 0.15 again; choose a free spot" % float(here[2]),
                up if not up.get("reached") else None,
            )
        out["released_at_z"] = round(float(here[2]), 4)
        opened = self._gripper(True)
        out["steps"]["open"] = opened
        self._check_cancelled()
        up = self._lift(here[0], here[1], LIFT_Z_M)
        out["steps"]["lift"] = up
        out["placed"] = bool(opened.get("done")) and bool(up.get("reached"))
        if not up.get("reached"):
            self._carry_flags(out, up)
            out["stopped_in"] = "lift"
        out["final_xyz"] = _round(self.env.tool_xyz())
        return out
