"""Offline test of pick_flat / place_flat and of back_project with a known height, driving Fr3Toolkit over a fake
backend that replays recorded wrist-camera observations. No model calls, no robot motion.

The fake backend holds one recorded look from z = 0.12 m (picture + tool pose). When the fake arm moves sideways, the picture
is shifted by what the same move does to the plane of the letter tops, so that a second look sees the letter where it would
be. The fake board has the letter where the fixed camera saw it: a fingertip lands on a letter (contact at z 0.0092) when the
fingers are more than 5 mm off along their line, and the gripper holds only when the fingertips reached the board.

Run with the RPent checkout on PYTHONPATH:
    FR3_FLAT=1 FR3_FINGER_GAP=1 FR3_MAX_MOVE_TO_M=0.6 PYTHONPATH=/path/to/RPent RPENT_REPO_ROOT=/path/to/RPent python3 -B flat_test.py <deploy_root> <recorded_run_dir>
and once without FR3_FLAT (the tools must then be absent and every other tool unchanged)."""

import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
if sys.path and os.path.abspath(sys.path[0] or os.getcwd()) == HERE:
    sys.path.pop(0)
PKG = os.path.abspath(sys.argv[1])
RUN = Path(sys.argv[2]).expanduser()
import robots  # noqa: E402

robots.__path__.append(os.path.join(PKG, "robots_fr3"))
from robots.fr3 import tools as T  # noqa: E402
from robots.fr3 import vision  # noqa: E402
from robots.fr3.env_client import Fr3EnvClient  # noqa: E402
from robots.fr3.robot_spec import _resolve_robot_config_path  # noqa: E402
from robots.fr3.toolkit import Fr3Toolkit  # noqa: E402
from robots.franka import perception as franka_perception  # noqa: E402
from robots.franka.runtime_config import set_robot_config_path  # noqa: E402
from rpent.dashboard.events import NullDashboardEventSink  # noqa: E402
from rpent.memory import MemoryManager  # noqa: E402
from rpent.utils.logging import init_output_dir  # noqa: E402

ROOT = Path(PKG)
set_robot_config_path(_resolve_robot_config_path(ROOT / "configs" / "fr3_thor.yaml"))
fails = []
LIMITS = {
    "workspace_tool_m": {"x": [0.25, 0.75], "y": [-0.45, 0.45], "z": [0.004, 0.38]},
    "max_move_per_call_m": 0.15,
    "max_yaw_per_call_rad": 0.8,
    "yaw_range_rad": [-1.7, 1.7],
    "allow_tilt": False,
}
STATES = {int(s["step_idx"]): s for s in json.load(open(RUN / "states.json"))["steps"]}
META = json.load(open(RUN / "camera_meta.json" / "00.json"))
K = np.array(
    META["cameras"][META["observation_camera_map"]["main"]]["intrinsic_K"], float
)
HAND_EYE = franka_perception.load_calibration_bundle()["wrist"]["matrix"]
TOP = 0.009


def check(name, cond, detail=""):
    print(
        ("  ok   " if cond else "  FAIL ") + name + (f"  [{detail}]" if detail else "")
    )
    if not cond:
        fails.append(name)


class FakeRpc:
    """Kinematics of the arm + one recorded look; the letter's true centre is given relative to the recorded tool point."""

    def __init__(self, step, letter_offset_xy=None, holds=True):
        st = STATES[step]["state"]
        self.pose0 = np.array(st["raw_base_state"]["tcp_pose"], float)
        self.pose = self.pose0.copy()
        self.width = 0.08
        self.gap_cmd = None
        self.image0 = np.asarray(
            Image.open(RUN / "wrist.png" / f"{step:02d}.png").convert("RGB")
        )
        self.letter = (
            None
            if letter_offset_xy is None
            else self.pose0[:2] + np.asarray(letter_offset_xy, float)
        )
        self.holds = holds
        self.force_contact_z = None
        self.slip_above_z = None
        self.calls = []
        self.looks = 0
        t = vision.pose7_to_matrix(self.pose0) @ HAND_EYE
        self.r_cam, self.c_cam = t[:3, :3], t[:3, 3]

    # the picture after a sideways move d of the camera: a plane point X is seen where X - d was seen before
    def _picture(self):
        d = self.pose[:2] - self.pose0[:2]
        if np.linalg.norm(d) < 1e-5:
            return self.image0
        p = np.array([self.pose0[0], self.pose0[1], TOP])

        def px(point):
            q = self.r_cam.T @ (point - self.c_cam)
            uvw = K @ q
            return np.array([uvw[0] / uvw[2], uvw[1] / uvw[2]])

        du, dv = px(p - np.array([d[0], d[1], 0.0])) - px(p)
        return ndi.shift(self.image0, (dv, du, 0), order=1, mode="nearest")

    def _along_offset(self):
        """how far the fingers are from the letter's centre along their line (base x here), metres; None without a letter"""
        return None if self.letter is None else float(self.letter[0] - self.pose[0])

    def call(self, method, args=(), kwargs=None, timeout_s=None, **_):
        kwargs = kwargs or {}
        if method != "env.get_robot_state":
            self.calls.append(method)
        if method == "env.get_env_meta":
            return {
                "ok": True,
                "dry_run": False,
                "limits": LIMITS,
                "gripper_width_command": True,
            }
        if method == "env.reset":
            return {"ok": True, "states": None}
        if method == "env.get_robot_state":
            gap_set = (
                self.gap_cmd is not None and abs(self.width - self.gap_cmd) < 0.004
            )
            return {
                "raw_base_state": {
                    "tcp_pose": self.pose.tolist(),
                    "yaw_from_home_rad": -1.3066,
                    "gripper_position": self.width,
                    "gripper_open": self.width >= 0.07 or gap_set,
                    "gripper_holding_object": (0.006 < self.width < 0.07)
                    and not gap_set,
                    "has_errors": False,
                }
            }
        if method == "env.get_observation":
            self.looks += 1
            return {
                "main_images": self._picture(),
                "main_depths": np.ones((480, 640), np.float32),
                "extra_view_images": np.zeros((1, 48, 64, 3), np.uint8),
                "extra_view_depths": np.ones((1, 48, 64), np.float32),
            }
        if method == "env.get_camera_meta":
            return META
        if method == "env.move_delta":
            d = np.asarray(kwargs["delta_xyz"], float)
            if (
                d[2] > 0.01
                and getattr(self, "lift_stops", 0) > 0
                and 0.006 < self.width < 0.07
                and self.gap_cmd is None
            ):
                self.lift_stops -= (
                    1  # pulled out of a tight recess: stopped as a "contact"
                )
                self.pose[2] += getattr(self, "lift_gain", 0.02)
                return {"ok": False, "stopped_by_contact": True, "states": None}
            self.pose[:3] = self.pose[:3] + d
            if (
                self.slip_above_z is not None
                and self.pose[2] > self.slip_above_z
                and 0.006 < self.width < 0.07
                and self.gap_cmd is None
            ):
                self.width = 0.0002  # the letter slips out during the lift
            return {"ok": True, "states": None}
        if method == "env.set_gripper":
            self.gap_cmd = None
            if kwargs["open"]:
                self.width = 0.08
            else:
                off = self._along_offset()
                grips = (
                    self.holds
                    and off is not None
                    and abs(off) <= 0.005
                    and self.pose[2] <= 0.006
                )
                self.width = 0.0245 if grips else 0.0001
            return {
                "ok": True,
                "gripper_width_m": self.width,
                "holding_object": 0.006 < self.width < 0.07,
                "states": None,
            }
        if method == "env.set_gripper_width":
            self.width = float(kwargs["width_m"])
            self.gap_cmd = self.width
            return {
                "ok": True,
                "gripper_width_m": self.width,
                "holding_object": False,
                "states": None,
            }
        if method == "env.lower_until_contact":
            lim = float(kwargs["max_descent_m"])
            floor = LIMITS["workspace_tool_m"]["z"][0]
            contact_z = self.force_contact_z
            off = self._along_offset()
            if (
                contact_z is None
                and off is not None
                and 0.005 < abs(off) < 0.03
                and self.gap_cmd is not None
            ):
                contact_z = 0.0092  # a fingertip comes down on a letter of the next row
            stop = max(
                self.pose[2] - lim, floor, contact_z if contact_z is not None else -1
            )
            reason = (
                "contact"
                if (contact_z is not None and stop == contact_z)
                else ("floor" if stop == floor else "limit")
            )
            done = float(self.pose[2] - stop)
            self.pose[2] = stop
            return {
                "ok": True,
                "contact": reason == "contact",
                "stopped_because": reason,
                "descended_m": round(done, 4),
                "final_tcp_pose": self.pose.tolist(),
            }
        raise ValueError(f"unknown RPC method {method}")


OUT = Path(tempfile.mkdtemp(prefix="fr3_flat_test_"))
init_output_dir(OUT)
os.environ.pop("RPENT_CALL_LOG", None)
MEM = next(
    p
    for p in (os.path.join(str(ROOT), "memory_fr3"), os.path.join(HERE, "memory_fr3"))
    if os.path.isdir(p)
)
LOG = OUT / "escalation.jsonl"
n_reply = [0]


def toolkit(rpc):
    return Fr3Toolkit(
        runtime_kwargs={
            "env": Fr3EnvClient(rpc),
            "task_description": "test",
            "model": None,
        },
        dashboard_events=NullDashboardEventSink(),
        memory=MemoryManager(root=MEM),
    )


def new_reply():
    n_reply[0] += 1
    with open(LOG, "a") as f:
        f.write(
            json.dumps(
                {
                    "request": n_reply[0],
                    "role": "worker",
                    "tools": [],
                    "model": "test",
                    "latency_s": 1.0,
                }
            )
            + "\n"
        )


RAW = {}


def unwrap(r):
    """A motion or gripper tool returns the snapshot {step_idx, state, command, result}; the checks read the tool's own result."""
    if not isinstance(r, dict):
        return {"value": r}
    RAW["last"] = r
    return r["result"] if isinstance(r.get("result"), dict) and "command" in r else r


def run(tk, name, **kw):
    new_reply()
    return unwrap(tk.execute_tool(name, kw).result)


names = [t["name"] for t in T.TOOLS_SPEC]
print(
    f"mode under test: FR3_FLAT={int(T.FLAT)} FR3_FINGER_GAP={int(T.FINGER_GAP)} | tools: {names}"
)
if not T.FLAT:
    rpc = FakeRpc(56, (0.0072, 0.0))
    tk = toolkit(rpc)
    a = run(tk, "pick_flat")
    b = run(tk, "place_flat")
    check(
        "without FR3_FLAT the two tools do not exist for the planner",
        "unknown tool" in str(a.get("error")) and "unknown tool" in str(b.get("error")),
        str(a)[:80],
    )
    bp = next(t for t in T.TOOLS_SPEC if t["name"] == "back_project")
    check(
        "without FR3_FLAT back_project is described as before (no height_m)",
        "height_m" not in json.dumps(bp),
        "",
    )
    print("RESULT:", "ALL CHECKS PASSED" if not fails else f"FAILED {fails}")
    sys.exit(1 if fails else 0)

# ---- A. the three letters of the run, from the looks the run really had (fingers 3.4, 4.3 and 7.2 mm short of the letter in x)
for step, name, off in ((7, "D", 0.0034), (24, "A", 0.0043), (56, "I", 0.0072)):
    rpc = FakeRpc(step, (off, 0.0))
    tk = toolkit(rpc)
    x0 = rpc.pose[0]
    r = run(tk, "pick_flat")
    moved = r.get("moved_xy_m") or [0, 0]
    check(
        f"{name}: pick_flat ends with the letter held at z = 0.15",
        r.get("grasped") is True
        and abs(rpc.pose[2] - 0.15) < 1e-6
        and 0.006 < rpc.width < 0.07,
        f"object {r.get('object')}, moved {moved}, gap {r.get('finger_gap_m')}, fingertips at z {r.get('fingertips_at_z')}, looks {rpc.looks - 1}",
    )
    check(
        f"{name}: the fingers were moved onto the letter along their line (within 1.5 mm of the fixed camera's reading)",
        abs(moved[0] - off) <= 0.0015 and abs(moved[1]) <= 0.0015,
        f"moved x {1000 * moved[0]:+.1f} mm (letter was {1000 * off:+.1f} mm away), y {1000 * moved[1]:+.1f} mm",
    )
    check(
        f"{name}: finger gap = letter length + about 12 mm, and both fingertip strips were free",
        0.046 <= (r.get("finger_gap_m") or 0) <= 0.054
        and r["fingertip_check"][0]["occupied"] == [0.0, 0.0],
        str(r.get("fingertip_check")),
    )
    check(
        f"{name}: what the planner receives is plain JSON and carries the state the routing rule reads",
        "robot0_eef_pos" in json.dumps(RAW["last"], default=str)
        and "_blob" not in json.dumps(r),
        "",
    )
looks = sorted((OUT / "pick_flat").glob("look_*.png"))
check(
    "each look is kept as a picture in the run folder",
    len(looks) >= 6,
    f"{len(looks)} files in {OUT / 'pick_flat'}",
)

# ---- B. where the run failed: without the correction the fingertip lands on a letter; with it the letter is taken
rpc = FakeRpc(56, (0.0072, 0.0))
tk = toolkit(rpc)
run(tk, "set_finger_gap", width_m=0.05)
run(tk, "move_to", xyz=[float(rpc.pose[0]), float(rpc.pose[1]), 0.04])
r = run(tk, "lower_until_contact", max_descent_m=0.04)
check(
    "I as the run did it (no correction): the fake board stops the fingertips on a letter, as the real one did (z 0.0092)",
    r.get("contact") and abs(rpc.pose[2] - 0.0092) < 1e-6,
    str(r.get("final_xyz")),
)

# ---- C. the tool point between two letters (the run's second try on A): refused, nothing lowered
rpc = FakeRpc(36, None)
tk = toolkit(rpc)
z0 = rpc.pose[2]
r = run(tk, "pick_flat")
check(
    "between two letters: refused as too far, with the object's position and colour, no descent",
    r.get("grasped") is False
    and "too far" in str(r.get("reason"))
    and abs(rpc.pose[2] - z0) < 0.004
    and "env.lower_until_contact" not in rpc.calls
    and "env.set_gripper" not in rpc.calls
    and r.get("object_xy"),
    f"{r.get('reason')} | object {r.get('object')} at {r.get('object_xy')}",
)

# ---- D. nothing below
rpc = FakeRpc(31, None)
tk = toolkit(rpc)
r = run(tk, "pick_flat")
check(
    "bare table: 'no object below', no descent, a hint to measure again",
    r.get("grasped") is False
    and "no object below" in str(r.get("reason"))
    and "env.lower_until_contact" not in rpc.calls
    and "LATEST" in str(r.get("what_to_do")),
    str(r.get("reason")),
)

# ---- E. a fingertip lands on something although the picture looked free: the fingers are not closed
rpc = FakeRpc(56, (0.0072, 0.0))
rpc.force_contact_z = 0.0085
tk = toolkit(rpc)
r = run(tk, "pick_flat")
check(
    "fingertip on top of something: NOT closed, back up at z = 0.12, gap kept",
    r.get("grasped") is False
    and "NOT closed" in str(r.get("reason"))
    and "env.set_gripper" not in rpc.calls
    and abs(rpc.pose[2] - 0.12) < 1e-6,
    f"{r.get('reason')}",
)
rpc.force_contact_z = None
r = run(tk, "pick_flat")
check(
    "calling it again after that works (the fingers still at the set gap count as open)",
    r.get("grasped") is True,
    f"{r.get('reason')} {r.get('object')}",
)

# ---- F. the fingers close on nothing
rpc = FakeRpc(56, (0.0072, 0.0), holds=False)
tk = toolkit(rpc)
r = run(tk, "pick_flat")
check(
    "closed on nothing: reopened fully, back up at z = 0.12",
    r.get("grasped") is False
    and "closed on nothing" in str(r.get("reason"))
    and rpc.width == 0.08
    and abs(rpc.pose[2] - 0.12) < 1e-6,
    str(r.get("reason")),
)

# ---- G. the letter slips out during the lift
rpc = FakeRpc(56, (0.0072, 0.0))
rpc.slip_above_z = 0.05
tk = toolkit(rpc)
r = run(tk, "pick_flat")
check(
    "slipped during the lift: reported, gripper opened again",
    r.get("grasped") is False
    and "slipped" in str(r.get("reason"))
    and rpc.width == 0.08,
    str(r.get("reason")),
)

# ---- G2. the lift is stopped as a contact several times while the letter is held (recess friction + pad rebound)
rpc = FakeRpc(56, (0.0072, 0.0))
rpc.lift_stops = 3
tk = toolkit(rpc)
r = run(tk, "pick_flat")
check(
    "lift stopped 3 times, each a little higher: re-sent, the letter ends at z = 0.15, grasped",
    r.get("grasped") is True
    and abs(rpc.pose[2] - 0.15) < 1e-6
    and not r.get("lift_incomplete")
    and r["steps"]["lift"].get("resent_after_contact") == 3,
    str(r["steps"]["lift"])[:160],
)
rpc = FakeRpc(56, (0.0072, 0.0))
rpc.lift_stops = 99
rpc.lift_gain = 0.004
tk = toolkit(rpc)
r = run(tk, "pick_flat")
check(
    "lift never completes but the letter is held: grasped TRUE with lift_incomplete, gripper NOT opened, told to move up",
    r.get("grasped") is True
    and r.get("lift_incomplete") is True
    and 0.006 < rpc.width < 0.07
    and "NOT open" in str(r.get("note"))
    and rpc.pose[2] < 0.15,
    f"z {rpc.pose[2]:.3f}, {str(r.get('note'))[:90]}",
)
rpc.lift_stops = 0
r = run(tk, "move_to", xyz=[float(rpc.pose[0]), float(rpc.pose[1]), 0.15])
check(
    "the planner's own move up then finishes the lift with the letter still held",
    r.get("reached") is True and 0.006 < rpc.width < 0.07,
    str(r)[:100],
)
rpc = FakeRpc(56, (0.0072, 0.0))
rpc.lift_stops = 99
rpc.lift_gain = 0.0
tk = toolkit(rpc)
n0 = len(rpc.calls)
r = run(tk, "pick_flat")
check(
    "a lift that gains no height is not re-sent for ever (one re-send, then stop)",
    rpc.calls[n0:].count("env.move_delta") <= 4 and r.get("lift_incomplete") is True,
    f"{rpc.calls[n0:].count('env.move_delta')} moves",
)

# ---- H. preconditions are tool errors (refused before anything moves)
rpc = FakeRpc(56, (0.0072, 0.0))
tk = toolkit(rpc)
run(tk, "close_gripper")
n = len(rpc.calls)
r = run(tk, "pick_flat")
check(
    "gripper closed: refused",
    "error" in r
    and "closed" in str(r.get("error"))
    and "env.move_delta" not in rpc.calls[n:],
    str(r.get("error"))[:90],
)
run(tk, "open_gripper")
run(tk, "move_to", xyz=[float(rpc.pose[0]), float(rpc.pose[1]), 0.05])
r = run(tk, "pick_flat")
check(
    "tool point too low: refused",
    "error" in r and "0.10" in str(r.get("error")),
    str(r.get("error"))[:110],
)
r = run(tk, "place_flat")
check(
    "place_flat with an empty gripper: refused",
    "error" in r and "holds nothing" in str(r.get("error")),
    str(r.get("error"))[:90],
)
rpc = FakeRpc(56, (0.0072, 0.0))
tk = toolkit(rpc)
run(tk, "move_to", xyz=[float(rpc.pose[0]), float(rpc.pose[1]), 0.15])
r = run(tk, "pick_flat")
check(
    "called from z = 0.15: it goes down to the looking height first and then takes the letter",
    r.get("grasped") is True and "to_look_height" in r["steps"],
    str(sorted(r["steps"])),
)

# ---- I. place_flat
r = run(tk, "move_to", xyz=[0.50, -0.13, 0.15])
r = run(tk, "place_flat")
check(
    "place_flat: down to the table (floor at 0.004), let go, back at z = 0.15",
    r.get("placed") is True
    and r.get("released_at_z") == 0.004
    and rpc.width == 0.08
    and abs(rpc.pose[2] - 0.15) < 1e-6,
    f"released at z {r.get('released_at_z')}, steps {sorted(r['steps'])}",
)
check(
    "the carry was one move of more than 0.30 m",
    T.MAX_MOVE_TO_M >= 0.6,
    f"limit {T.MAX_MOVE_TO_M} m",
)
rpc = FakeRpc(56, (0.0072, 0.0))
tk = toolkit(rpc)
run(tk, "pick_flat")
rpc.force_contact_z = 0.03
r = run(tk, "place_flat")
check(
    "place_flat onto something (surface felt at z 0.03): NOT let go, back at z = 0.15 with the letter",
    r.get("placed") is False
    and "NOT let go" in str(r.get("reason"))
    and 0.006 < rpc.width < 0.07
    and abs(rpc.pose[2] - 0.15) < 1e-6,
    str(r.get("reason"))[:110],
)

# ---- J. several calls in one reply: a failed pick stops the rest of that reply
rpc = FakeRpc(31, None)
tk = toolkit(rpc)
new_reply()
a = unwrap(tk.execute_tool("pick_flat", {}).result)
b = unwrap(tk.execute_tool("move_to", {"xyz": [0.5, -0.13, 0.15]}).result)
check(
    "a pick that fails stops the following calls of the same reply",
    a.get("grasped") is False and b.get("skipped") is True,
    str(b)[:120],
)

# ---- K. back_project with a known height (fixed camera)
rpc = FakeRpc(56, (0.0072, 0.0))
tk = toolkit(rpc)
state = tk._state
for nm in (
    "camera_depth.npy",
    "camera_meta.json",
):  # give step 0 of the fake run the recorded fixed-camera data
    src = RUN / nm / ("00.npy" if nm.endswith("npy") else "00.json")
    state.save(nm, np.load(src) if nm.endswith("npy") else json.load(open(src)), step=0)
flat = run(
    tk, "back_project", camera="third_person", row=158, col=457, step=0, height_m=0.009
)
deep = run(tk, "back_project", camera="third_person", row=158, col=457, step=0)
check(
    "back_project with height_m: the point lies at that height",
    "point_base" in flat and abs(flat["point_base"][2] - 0.009) < 1e-6,
    str(flat.get("point_base")),
)
check(
    "back_project without height_m is the depth-based one, as before",
    "point_base" in deep and deep.get("source") == "single_view_rgbd",
    str(deep.get("point_base")),
)
if "point_base" in flat and "point_base" in deep:
    dx, dy = (1000 * (flat["point_base"][i] - deep["point_base"][i]) for i in (0, 1))
    check(
        "for the run's D pixel the known height moves x by about +3 mm (the depth put the letter 3.7 mm too low)",
        1.5 <= dx <= 5.0 and abs(dy) <= 2.0,
        f"x {dx:+.1f} mm, y {dy:+.1f} mm; depth z {deep['point_base'][2]}",
    )
w = run(tk, "back_project", camera="wrist", row=60, col=336, height_m=0.009)
check(
    "height_m with the wrist camera: an error message, not a number",
    "error" in w and "third_person" in str(w.get("error")),
    str(w.get("error"))[:90],
)
print("RESULT:", "ALL CHECKS PASSED" if not fails else f"FAILED {fails}")
sys.exit(1 if fails else 0)
