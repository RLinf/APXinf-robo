"""Offline self-test of the FR3 robot package (no model calls, no robot motion).

  part 1  import the package through the same path trick as fr3_main.py, render both prompts
  part 2  drive the primitives against a FAKE backend (a few lines of kinematics): limits, splitting, contact stop, dry-run
  part 3  (only with --backend URL, which must be the DRY-RUN backend) build the real toolkit and call each tool once

Run with the RPent checkout on PYTHONPATH:
  PYTHONPATH=/path/to/RPent RPENT_REPO_ROOT=/path/to/RPent python3 -B pkg_selftest.py [--backend http://127.0.0.1:18910 --robot-config configs/fr3_thor.yaml]
"""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if sys.path and os.path.abspath(sys.path[0] or os.getcwd()) == HERE:
    sys.path.pop(0)
import robots  # noqa: E402

robots.__path__.append(os.path.join(HERE, "robots_fr3"))

ap = argparse.ArgumentParser()
ap.add_argument("--backend", default=None)
ap.add_argument("--robot-config", default=None)
A = ap.parse_args()
fails = []


def check(name, cond, detail=""):
    print(
        ("  ok   " if cond else "  FAIL ") + name + (f"  [{detail}]" if detail else "")
    )
    if not cond:
        fails.append(name)


def raises(name, fn, needle=""):
    try:
        fn()
    except Exception as exc:  # noqa: BLE001
        check(name, needle.lower() in str(exc).lower(), str(exc)[:110])
    else:
        check(name, False, "no error raised")


# ------------------------------------------------------------------ part 1
print("part 1: import + prompts")
from robots.fr3 import get_robot_spec  # noqa: E402
from robots.fr3 import robot_spec as rs  # noqa: E402
from robots.fr3 import tools as T  # noqa: E402
from robots.fr3.env_client import Fr3EnvClient, finger_line_angle  # noqa: E402
from robots.fr3.tasks import FR3_TASKS, SCENE_NOTES  # noqa: E402
from rpent.robots import enumerate_robots  # noqa: E402

spec = get_robot_spec()
check(
    "robot spec name / real robot",
    spec.name == "fr3" and spec.is_real_robot and not spec.supports_exploration,
)
check(
    "planner registry lists fr3 next to franka",
    {"fr3", "franka"} <= set(enumerate_robots()),
    str(enumerate_robots()),
)
check(
    "tasks loaded",
    0 in FR3_TASKS and len(FR3_TASKS) >= 2,
    f"{sorted(FR3_TASKS)}; scene notes {len(SCENE_NOTES)}",
)
LIMITS = {
    "workspace_tool_m": {"x": [0.25, 0.75], "y": [-0.45, 0.45], "z": [0.004, 0.38]},
    "max_move_per_call_m": 0.15,
    "max_yaw_per_call_rad": 0.8,
    "yaw_range_rad": [-1.7, 1.7],
    "allow_tilt": False,
}
names = [t["name"] for t in T.TOOLS_SPEC]
base_names = [
    "view_env_state",
    "back_project",
    "move_to",
    "rotate_wrist",
    "lower_until_contact",
    "open_gripper",
    "close_gripper",
]
check(
    "tool names",
    names
    == base_names
    + (["grasp_here", "place_here"] if T.SKILLS else [])
    + (["set_finger_gap"] if T.FINGER_GAP else []),
    str(names),
)
from rpent.planner.escalation import MOTION_TOOLS  # noqa: E402

check(
    "motion tools known to the routing rule",
    {"move_to", "rotate_wrist"} <= set(MOTION_TOOLS),
)
q_home = [0.99111, -0.13189, 0.00656, 0.01626]
check(
    "finger line angle at the start pose is about 1.31 rad",
    abs(finger_line_angle(q_home) - 1.306) < 0.01,
    f"{finger_line_angle(q_home):.3f}",
)

box = LIMITS["workspace_tool_m"]
for tid, task in sorted(FR3_TASKS.items()):
    pv = {
        "task_name": task.name,
        "instruction": task.instruction,
        "success_criteria": task.success_criteria,
        "constraints": rs._numbered(task.constraints),
        "objects": "\n".join(f"- {o}" for o in task.objects),
        "scene_notes": "\n".join(f"- {n}" for n in SCENE_NOTES),
        "memory_dir": "/MEM",
        "x_min": box["x"][0],
        "x_max": box["x"][1],
        "y_min": box["y"][0],
        "y_max": box["y"][1],
        "z_min": box["z"][0],
        "z_max": box["z"][1],
        "max_move_to_m": T.MAX_MOVE_TO_M,
        "actions_per_reply": T.ACTIONS_PER_REPLY,
        "yaw_min": -1.7,
        "yaw_max": 1.7,
        "session_number": 1,
        "session_max": 1,
    }
    sys_text = spec.prompts.render("system", variables=pv)
    usr_text = spec.prompts.render("user", variables=pv)
    check(
        f"task {tid} prompts render without leftover braces",
        "{{" not in sys_text + usr_text,
        f"system {len(sys_text)} chars, user {len(usr_text)} chars",
    )
    if tid == max(FR3_TASKS):
        if os.environ.get("SELFTEST_PROMPT_OUT"):
            open(os.environ["SELFTEST_PROMPT_OUT"], "w").write(
                sys_text + "\n=====USER=====\n" + usr_text
            )
        elif os.environ.get("SELFTEST_SHOW_PROMPT"):
            print(
                "------ SYSTEM PROMPT ------\n"
                + sys_text
                + "------ USER PROMPT (task %d) ------\n" % tid
                + usr_text
                + "------"
            )
print(
    f"mode under test: one move_to up to {T.MAX_MOVE_TO_M} m, up to {T.ACTIONS_PER_REPLY} motion or gripper call(s) per reply"
)


# ------------------------------------------------------------------ part 2
print("part 2: primitives against a fake backend")


class FakeRpc:
    """Kinematics only: the tool point goes where it is told, unless a horizontal plane at contact_z is in the way."""

    def __init__(self, dry_run=False):
        self.pose = np.array([0.45, 0.0, 0.20, *q_home])
        self.yaw = 0.0
        self.width = 0.08
        self.dry = dry_run
        self.contact_z = None
        self.calls = []
        self.object_width = None

    def call(self, method, args=(), kwargs=None, timeout_s=None, **_):
        kwargs = kwargs or {}
        self.calls.append((method, kwargs))
        if method == "env.get_env_meta":
            return {"ok": True, "dry_run": self.dry, "limits": LIMITS}
        if method == "env.reset":
            return {"ok": True, "states": None}
        if method == "env.get_robot_state":
            gap = getattr(self, "gap", None)
            return {
                "raw_base_state": {
                    "tcp_pose": self.pose.tolist(),
                    "yaw_from_home_rad": self.yaw,
                    "gripper_position": self.width,
                    "gripper_open": self.width >= 0.07 or bool(gap),
                    "gripper_holding_object": 0.006 < self.width < 0.07 and not gap,
                    "has_errors": False,
                }
            }
        if method == "env.move_delta":
            d = np.asarray(kwargs["delta_xyz"], float)
            if np.linalg.norm(d) > LIMITS["max_move_per_call_m"] + 1e-6:
                raise ValueError(
                    f"delta_xyz is {np.linalg.norm(d):.3f} m long; one call may move at most 0.15 m"
                )
            if self.dry:
                return {"ok": True, "dry_run": True, "states": None}
            target = self.pose[:3] + d
            if self.contact_z is not None and target[2] < self.contact_z:
                frac = (self.pose[2] - self.contact_z) / max(
                    1e-9, self.pose[2] - target[2]
                )
                self.pose[:3] = self.pose[:3] + d * frac
                return {"ok": False, "stopped_by_contact": True, "states": None}
            self.pose[:3] = target
            return {"ok": True, "states": None}
        if method == "env.rotate_delta":
            r = np.asarray(kwargs["delta_rpy"], float)
            if abs(r[2]) > LIMITS["max_yaw_per_call_rad"] + 1e-6:
                raise ValueError("one call may rotate at most 0.8 rad")
            if self.dry:
                return {"ok": True, "dry_run": True, "states": None}
            self.yaw += float(r[2])
            return {"ok": True, "states": None}
        if method == "env.set_gripper":
            if self.dry:
                return {
                    "ok": True,
                    "dry_run": True,
                    "gripper_width_m": self.width,
                    "holding_object": False,
                    "states": None,
                }
            self.width = 0.08 if kwargs["open"] else (self.object_width or 0.0)
            self.gap = None
            return {
                "ok": True,
                "gripper_width_m": self.width,
                "holding_object": 0.006 < self.width < 0.07,
                "states": None,
            }
        if method == "env.set_gripper_width":
            w = float(kwargs["width_m"])
            if not 0.02 <= w <= 0.08:
                raise ValueError(
                    "width_m must be between 0.02 and 0.08 m (the distance between the two fingers)"
                )
            if self.dry:
                return {
                    "ok": True,
                    "dry_run": True,
                    "gripper_width_m": self.width,
                    "holding_object": False,
                    "states": None,
                }
            if (
                0.006 < self.width < 0.07
                and not getattr(self, "gap", None)
                and w < self.width + 0.002
            ):
                raise ValueError(
                    "the gripper holds an object; a narrower finger distance would squeeze it. Open the gripper first."
                )
            self.width = w
            self.gap = w
            return {
                "ok": True,
                "target_width_m": w,
                "gripper_width_m": w,
                "holding_object": False,
                "states": None,
            }
        if method == "env.lower_until_contact":
            if self.dry:
                return {
                    "ok": True,
                    "dry_run": True,
                    "contact": False,
                    "descended_m": 0.0,
                    "final_tcp_pose": self.pose.tolist(),
                }
            lim = float(kwargs["max_descent_m"])
            floor = LIMITS["workspace_tool_m"]["z"][0]
            stop = max(
                self.pose[2] - lim,
                floor,
                self.contact_z if self.contact_z is not None else -1,
            )
            reason = (
                "contact"
                if (self.contact_z is not None and stop == self.contact_z)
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


def prims(rpc):
    return T.Fr3Primitives(
        env=Fr3EnvClient(rpc),
        model=None,
        task_description="test",
        check_cancelled=lambda: None,
    )


rpc = FakeRpc()
p = prims(rpc)
st = p.env.get_robot_state()
check(
    "state carries robot0_eef_pos and the raw pose",
    st["robot0_eef_pos"] == [0.45, 0.0, 0.2]
    and len(st["raw_base_state"]["tcp_pose"]) == 7,
    json.dumps(st)[:150],
)
r = p.move_to([0.45, 0.25, 0.20])
check(
    "move_to 0.25 m is split into two guarded moves and reaches",
    r["reached"] and r["sub_moves"] == 2 and r["final_xyz"] == [0.45, 0.25, 0.2],
    str(r),
)
raises(
    f"move_to farther than {T.MAX_MOVE_TO_M} m is refused",
    lambda: p.move_to([0.45, 0.25 - T.MAX_MOVE_TO_M - 0.05, 0.20]),
    "at most",
)
check(
    "the refusal is recorded as the last action's problem",
    p.last_action[0] == "move_to" and "refused" in str(p.last_action[1]),
    str(p.last_action),
)
if T.MAX_MOVE_TO_M >= 0.45:
    r = p.move_to([0.45, -0.20, 0.20])
    check(
        "a 0.45 m move_to is split into four guarded moves of at most 0.15 m and reaches",
        r["reached"] and r["sub_moves"] == 4,
        str(r),
    )
    over = [
        np.linalg.norm(np.asarray(k["delta_xyz"], float))
        for m, k in rpc.calls
        if m == "env.move_delta"
    ]
    check(
        "no backend move was longer than 0.15 m",
        max(over) <= 0.15 + 1e-9,
        f"longest {max(over):.4f} m",
    )
r = p.move_to([0.45, 0.25, 0.20])
check(
    "a clean move leaves no problem behind",
    r["reached"] and p.last_action == ("move_to", None),
    str(p.last_action),
)
raises(
    "move_to outside the box is refused",
    lambda: p.move_to([0.45, 0.25, 0.0]),
    "outside the workspace",
)
raises(
    "move_to with a bad vector is refused", lambda: p.move_to([0.4, 0.2]), "3 values"
)
rpc.contact_z = 0.05
r = p.move_to([0.45, 0.25, 0.02])
check(
    "a descent into a surface stops by contact and is not reported as reached",
    (not r["reached"])
    and r.get("stopped_by_contact")
    and abs(r["final_xyz"][2] - 0.05) < 1e-6,
    str(r),
)
check(
    "... and counts as a problem for a chain of actions",
    p.last_action == ("move_to", "stopped on an unexpected contact"),
    str(p.last_action),
)
r = p.move_to([0.45, 0.25, 0.12])
rpc.contact_z = 0.03
r = p.lower_until_contact(0.08)
check(
    "lower_until_contact stops at its limit above a far surface",
    r["stopped_because"] == "limit"
    and not r["contact"]
    and abs(r["final_xyz"][2] - 0.04) < 1e-6,
    str(r),
)
r = p.lower_until_contact()
check(
    "lower_until_contact finds the surface",
    r["contact"] and abs(r["final_xyz"][2] - 0.03) < 1e-6,
    str(r),
)
check(
    "... contact = ended as planned; the one before (no contact) was a problem",
    p.last_action == ("lower_until_contact", None),
    str(p.last_action),
)
raises(
    "lower_until_contact beyond 0.08 m is refused",
    lambda: p.lower_until_contact(0.2),
    "at most",
)
rpc.object_width = 0.03
r = p.close_gripper()
check(
    "close_gripper on a 3 cm object reports holding",
    r["done"] and r["holding_object"] and r["gripper_width_m"] == 0.03,
    str(r),
)
check(
    "... holding = ended as planned",
    p.last_action == ("close_gripper", None),
    str(p.last_action),
)
r = p.open_gripper()
check("open_gripper", r["done"] and not r["holding_object"], str(r))
rpc.object_width = None
r = p.close_gripper()
check(
    "close_gripper on nothing is a problem for a chain",
    p.last_action == ("close_gripper", "closed on nothing"),
    str(p.last_action),
)
p.open_gripper()
r = p.rotate_wrist(delta_yaw=1.2)
check(
    "rotate_wrist 1.2 rad is split in two and reaches",
    r["reached"] and r["sub_moves"] == 2 and abs(r["yaw_from_home_rad"] - 1.2) < 1e-6,
    str(r),
)
r = p.rotate_wrist(target_yaw=0.0)
check(
    "rotate_wrist to an absolute yaw",
    r["reached"] and abs(r["yaw_from_home_rad"]) < 1e-6,
    str(r),
)
raises(
    "rotate_wrist with both arguments is refused",
    lambda: p.rotate_wrist(delta_yaw=0.1, target_yaw=0.2),
    "exactly one",
)
raises(
    "rotate_wrist with no argument is refused", lambda: p.rotate_wrist(), "exactly one"
)
p.rotate_wrist(delta_yaw=1.5)
raises(
    "rotate_wrist beyond the yaw range is refused",
    lambda: p.rotate_wrist(delta_yaw=0.5),
    "allowed range",
)
# ---- bundled actions (always tested as code; offered to the planner only with FR3_SKILLS=1)
print(f"bundled actions (offered to the planner: {T.SKILLS})")
g = FakeRpc()
pg = prims(g)
g.object_width = 0.0175
g.contact_z = None
pg.move_to([0.45, 0.06, 0.12])
r = pg.grasp_here(0.015)
check(
    "grasp_here: descends, closes on the cube, lifts to 0.15 m, reports grasped",
    r["grasped"]
    and r["holding_object"]
    and abs(g.pose[2] - 0.15) < 1e-6
    and list(r["steps"]) == ["descend", "close", "lift"],
    json.dumps(r)[:230],
)
check(
    "... and counts as ended as planned",
    pg.last_action == ("grasp_here", None),
    str(pg.last_action),
)
raises(
    "grasp_here with a closed gripper is refused",
    lambda: pg.grasp_here(0.015),
    "not open",
)
g.contact_z = 0.03
r = pg.place_here()
check(
    "place_here from 0.15 m: approach to 0.09 m, one slow probe to the surface, opens, lifts, reports placed",
    r["placed"]
    and abs(r["released_at_z"] - 0.03) < 1e-6
    and g.width == 0.08
    and abs(g.pose[2] - 0.15) < 1e-6
    and list(r["steps"]) == ["approach", "lower", "open", "lift"]
    and abs(r["steps"]["lower"]["descended_m"] - 0.06) < 1e-6,
    json.dumps(r)[:260],
)
n_probe = sum(1 for m, k in g.calls if m == "env.lower_until_contact")
check("... with exactly one slow probe", n_probe == 1, str(n_probe))
raises(
    "place_here with nothing held is refused", lambda: pg.place_here(), "holds nothing"
)
g.contact_z = None
g.object_width = None
pg.move_to([0.45, 0.06, 0.12])
r = pg.grasp_here(0.015)
check(
    "grasp_here on nothing: reopens, returns to the start height, grasped false",
    (not r["grasped"])
    and r["stopped_in"] == "close"
    and g.width == 0.08
    and abs(g.pose[2] - 0.12) < 1e-6,
    json.dumps(r)[:200],
)
check(
    "... and is a problem for anything chained after it",
    pg.last_action == ("grasp_here", "did not end with the object held"),
    str(pg.last_action),
)
g.contact_z = 0.05
r = pg.grasp_here(0.015)
check(
    "grasp_here whose descent hits something: stops there, gripper stays open",
    (not r["grasped"])
    and r["stopped_in"] == "descend"
    and r.get("stopped_by_contact")
    and g.width == 0.08
    and abs(g.pose[2] - 0.05) < 1e-6,
    json.dumps(r)[:200],
)
raises(
    "grasp_here below 1 cm is refused", lambda: pg.grasp_here(0.004), "at least 0.010"
)
g.contact_z = None
pg.move_to([0.45, 0.06, 0.12])
raises(
    "grasp_here not below the tool point is refused",
    lambda: pg.grasp_here(0.115),
    "not below",
)
g.object_width = 0.0175
pg.grasp_here(0.015)
g.contact_z = 0.03
r = pg.place_here(approach_z=0.07)
check(
    "place_here with approach_z 0.07: fast move to 0.07 m, then a 4 cm probe, placed",
    r["placed"]
    and r["steps"]["approach"]["final_xyz"][2] == 0.07
    and abs(r["steps"]["lower"]["descended_m"] - 0.04) < 1e-6
    and abs(r["released_at_z"] - 0.03) < 1e-6,
    json.dumps(r)[:200],
)
g.object_width = 0.0175
pg.move_to([0.45, 0.06, 0.12])
g.contact_z = None
pg.grasp_here(0.015)
g.contact_z = 0.015
r = pg.place_here()
check(
    "place_here onto the table itself (surface felt at 1.5 cm) works from the default approach height",
    r["placed"] and abs(r["released_at_z"] - 0.015) < 1e-6,
    json.dumps(r["steps"]["lower"]),
)
g.contact_z = None
pg.move_to([0.45, 0.06, 0.12])
g.object_width = 0.0175
pg.grasp_here(0.015)
pg.move_to([0.45, 0.06, 0.30])
r = pg.place_here()
check(
    "place_here that feels no surface keeps holding and stays low",
    (not r["placed"])
    and r["stopped_in"] == "lower"
    and g.width == 0.0175
    and abs(g.pose[2] - 0.01) < 1e-6,
    json.dumps(r)[:200],
)
raises(
    "place_here with an approach height below 3 cm is refused",
    lambda: pg.place_here(approach_z=0.01),
    "at least 0.03",
)
gd = FakeRpc(dry_run=True)
pgd = prims(gd)
r = pgd.grasp_here(0.015)
check(
    "dry-run grasp_here says so and claims nothing",
    r.get("dry_run") and not r["grasped"] and r["stopped_in"] == "descend",
    json.dumps(r)[:160],
)
# ---- finger gap (always tested as code; offered to the planner only with FR3_FINGER_GAP=1)
print(f"finger gap (offered to the planner: {T.FINGER_GAP})")
fg = FakeRpc()
pf = prims(fg)
r = pf.set_finger_gap(0.048)
check(
    "set_finger_gap(0.048): done, fingers 4.8 cm apart, not holding",
    r["done"] and r["gripper_width_m"] == 0.048 and not r["holding_object"],
    str(r),
)
check(
    "... counts as ended as planned; the state says open and not holding",
    pf.last_action == ("set_finger_gap", None)
    and pf.env.get_robot_state()["gripper_open"]
    and not pf.env.get_robot_state()["holding_object"],
    str(pf.last_action),
)
raises(
    "set_finger_gap below 2 cm is refused",
    lambda: pf.set_finger_gap(0.01),
    "between 0.02 and 0.08",
)
raises(
    "set_finger_gap above 8 cm is refused",
    lambda: pf.set_finger_gap(0.12),
    "between 0.02 and 0.08",
)
fg.object_width = 0.038
fg.contact_z = 0.006
pf.move_to([0.45, 0.0, 0.04])
pf.lower_until_contact(0.04)
r = pf.close_gripper()
check(
    "after the gap: close on a 3.8 cm letter holds it",
    r["holding_object"] and r["gripper_width_m"] == 0.038,
    str(r),
)
raises(
    "narrowing the gap while holding is refused (tool error)",
    lambda: pf.set_finger_gap(0.03),
    "squeeze",
)
check(
    "... and is a problem for anything chained after it",
    pf.last_action[0] == "set_finger_gap" and "refused" in str(pf.last_action[1]),
    str(pf.last_action),
)
if T.SKILLS:
    fg2 = FakeRpc()
    pf2 = prims(fg2)
    fg2.object_width = 0.038
    pf2.move_to([0.45, 0.0, 0.12])
    pf2.set_finger_gap(0.048)
    r = pf2.grasp_here(0.012)
    check(
        "grasp_here accepts a narrowed (not fully open) gripper",
        r["grasped"],
        json.dumps(r)[:120],
    )
fgd = FakeRpc(dry_run=True)
r = prims(fgd).set_finger_gap(0.048)
check(
    "dry-run set_finger_gap says so and does not claim to be done",
    r.get("dry_run") and not r["done"],
    str(r),
)
dry = FakeRpc(dry_run=True)
pd = prims(dry)
r = pd.move_to([0.45, 0.25, 0.20])
check(
    "dry-run move_to says so and does not claim to have arrived",
    r.get("dry_run") and not r["reached"] and r["sub_moves"] == 1,
    str(r),
)
r = pd.rotate_wrist(delta_yaw=0.3)
check("dry-run rotate_wrist says so", r.get("dry_run") and not r["reached"], str(r))
r = pd.close_gripper()
check("dry-run gripper says so", r.get("dry_run") and not r["done"], str(r))

# ------------------------------------------------------------------ part 3
if A.backend:
    print("part 3: the real toolkit against the dry-run backend")
    from rpent.utils.rpc import make_rpc_client

    meta = make_rpc_client(A.backend).call("env.get_env_meta", timeout_s=10.0)
    if not meta.get("dry_run"):
        sys.exit("part 3 refused: the backend is NOT in dry-run mode")
    from argparse import Namespace

    from robots.fr3 import get_toolkit
    from rpent.dashboard.events import NullDashboardEventSink
    from rpent.utils.logging import init_output_dir

    out = Path(tempfile.mkdtemp(prefix="fr3_selftest_"))
    init_output_dir(out)
    args = Namespace(
        robot_config=A.robot_config,
        task_id=0,
        env_endpoint=A.backend,
        output_dir=str(out),
        memory_dir=os.path.join(HERE, "memory_fr3"),
    )
    cfg = spec.parse_config(args)
    check(
        "parse_config reads the limits from the backend",
        cfg.prompt_vars["x_min"] == meta["limits"]["workspace_tool_m"]["x"][0],
        str(
            {
                k: cfg.prompt_vars[k]
                for k in ("x_min", "x_max", "z_min", "z_max", "memory_dir")
            }
        ),
    )
    daemons, kwargs = spec.init_runtime(args, out, NullDashboardEventSink(), None)
    check(
        "runtime attaches without owning any process",
        daemons == [] and set(kwargs) == {"env", "task_description", "model"},
    )
    tk = get_toolkit(
        runtime_kwargs=kwargs, dashboard_events=NullDashboardEventSink(), config=cfg
    )
    tool_names = [t["name"] for t in tk.get_tools_spec()]
    check(
        "toolkit exposes the common tools and the FR3 tools",
        {
            "read_text_file",
            "finish",
            "move_to",
            "rotate_wrist",
            "lower_until_contact",
            "back_project",
            "view_env_state",
        }
        <= set(tool_names)
        and "vla_grasp" not in tool_names,
        str(tool_names),
    )

    def run(name, **kw):
        res = tk.execute_tool(name, kw).result
        return res if isinstance(res, dict) else {"value": res}

    r = run("view_env_state", step=0)
    check(
        "view_env_state returns the state and two images",
        "robot0_eef_pos" in (r.get("state") or {})
        and "_image_wrist_bytes" in r
        and "_image_cam_bytes" in r,
        str(
            {
                k: (v if not isinstance(v, bytes) else len(v))
                for k, v in r.items()
                if k != "state"
            }
        )[:230],
    )
    xyz = r["state"]["robot0_eef_pos"]
    r = run("move_to", xyz=[xyz[0], xyz[1], xyz[2] + 0.02])
    check(
        "move_to through the toolkit: snapshot with result.dry_run and the eef position",
        (r.get("result") or {}).get("dry_run") is True
        and "robot0_eef_pos" in (r.get("state") or {})
        and "error" not in r,
        str(r.get("result")),
    )
    r = run("move_to", xyz=[xyz[0], xyz[1], -0.05])
    check(
        "a refused move_to surfaces as a top-level tool error",
        "error" in r and "outside the workspace" in r["error"],
        r.get("error", "")[:120],
    )
    r = run("rotate_wrist", delta_yaw=0.2)
    check(
        "rotate_wrist through the toolkit",
        (r.get("result") or {}).get("dry_run") is True and "error" not in r,
        str(r.get("result")),
    )
    r = run("lower_until_contact", max_descent_m=0.03)
    check(
        "lower_until_contact through the toolkit",
        (r.get("result") or {}).get("dry_run") is True and "error" not in r,
        str(r.get("result")),
    )
    r = run("close_gripper")
    check(
        "close_gripper through the toolkit",
        (r.get("result") or {}).get("dry_run") is True and "error" not in r,
        str(r.get("result")),
    )
    r = run("back_project", row=240, col=320, camera="third_person")
    check(
        "back_project answers (provisional calibration: numbers are not meaningful)",
        "point_base" in r or "error" in r,
        str({k: r[k] for k in ("point_base", "depth_m", "error") if k in r}),
    )
    r = run(
        "read_text_file", path=os.path.join(cfg.prompt_vars["memory_dir"], "MEMORY.md")
    )
    check(
        "the memory file is readable through the planner's file tool",
        "content" in r,
        str(r)[:120],
    )
    print("   output folder:", out)

print(
    "\nRESULT:", "ALL CHECKS PASSED" if not fails else f"{len(fails)} FAILED: {fails}"
)
sys.exit(1 if fails else 0)
