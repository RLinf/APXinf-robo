"""Offline test of the guard for several motion / gripper calls in one model reply (Fr3Toolkit.execute_tool), with the REAL
toolkit class over a fake backend (kinematics + blank camera pictures). No model calls, no robot.

Run with the RPent checkout on PYTHONPATH:
  PYTHONPATH=/path/to/RPent RPENT_REPO_ROOT=/path/to/RPent python3 -B chain_test.py
with and without  FR3_ACTIONS_PER_REPLY=4 FR3_MAX_MOVE_TO_M=0.6"""

import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if sys.path and os.path.abspath(sys.path[0] or os.getcwd()) == HERE:
    sys.path.pop(0)
import robots  # noqa: E402

robots.__path__.append(os.path.join(HERE, "robots_fr3"))
from robots.fr3 import tools as T  # noqa: E402
from robots.fr3.env_client import Fr3EnvClient  # noqa: E402
from robots.fr3.toolkit import Fr3Toolkit  # noqa: E402
from rpent.dashboard.events import NullDashboardEventSink  # noqa: E402
from rpent.memory import MemoryManager  # noqa: E402
from rpent.utils.logging import init_output_dir  # noqa: E402

fails = []
LIMITS = {
    "workspace_tool_m": {"x": [0.25, 0.75], "y": [-0.45, 0.45], "z": [0.004, 0.38]},
    "max_move_per_call_m": 0.15,
    "max_yaw_per_call_rad": 0.8,
    "yaw_range_rad": [-1.7, 1.7],
    "allow_tilt": False,
}
Q = [0.99111, -0.13189, 0.00656, 0.01626]


def check(name, cond, detail=""):
    print(
        ("  ok   " if cond else "  FAIL ") + name + (f"  [{detail}]" if detail else "")
    )
    if not cond:
        fails.append(name)


class FakeRpc:
    def __init__(self):
        self.pose = np.array([0.45, 0.0, 0.20, *Q])
        self.width = 0.08
        self.contact_z = None
        self.object_width = None
        self.moves = 0

    def call(self, method, args=(), kwargs=None, timeout_s=None, **_):
        kwargs = kwargs or {}
        if method == "env.get_env_meta":
            return {"ok": True, "dry_run": False, "limits": LIMITS}
        if method == "env.reset":
            return {"ok": True, "states": None}
        if method == "env.get_robot_state":
            return {
                "raw_base_state": {
                    "tcp_pose": self.pose.tolist(),
                    "yaw_from_home_rad": 0.0,
                    "gripper_position": self.width,
                    "gripper_open": self.width >= 0.07,
                    "gripper_holding_object": 0.006 < self.width < 0.07,
                    "has_errors": False,
                }
            }
        if method == "env.get_observation":
            return {
                "main_images": np.zeros((48, 64, 3), np.uint8),
                "main_depths": np.ones((48, 64), np.float32),
                "extra_view_images": np.zeros((1, 48, 64, 3), np.uint8),
                "extra_view_depths": np.ones((1, 48, 64), np.float32),
            }
        if method == "env.get_camera_meta":
            return None
        if method == "env.move_delta":
            d = np.asarray(kwargs["delta_xyz"], float)
            self.moves += 1
            target = self.pose[:3] + d
            if self.contact_z is not None and target[2] < self.contact_z:
                frac = (self.pose[2] - self.contact_z) / max(
                    1e-9, self.pose[2] - target[2]
                )
                self.pose[:3] = self.pose[:3] + d * frac
                return {"ok": False, "stopped_by_contact": True, "states": None}
            self.pose[:3] = target
            return {"ok": True, "states": None}
        if method == "env.set_gripper":
            self.width = 0.08 if kwargs["open"] else (self.object_width or 0.0)
            return {
                "ok": True,
                "gripper_width_m": self.width,
                "holding_object": 0.006 < self.width < 0.07,
                "states": None,
            }
        if method == "env.set_gripper_width":
            self.width = float(kwargs["width_m"])
            return {
                "ok": True,
                "gripper_width_m": self.width,
                "holding_object": False,
                "states": None,
            }
        if method == "env.lower_until_contact":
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


out = Path(tempfile.mkdtemp(prefix="fr3_chain_test_"))
init_output_dir(out)
os.environ.pop("RPENT_CALL_LOG", None)
rpc = FakeRpc()
tk = Fr3Toolkit(
    runtime_kwargs={
        "env": Fr3EnvClient(rpc),
        "task_description": "test",
        "model": None,
    },
    dashboard_events=NullDashboardEventSink(),
    memory=MemoryManager(
        root=next(
            p
            for p in (
                os.path.join(HERE, "memory_fr3"),
                os.path.join(os.path.dirname(HERE), "memory_fr3"),
            )
            if os.path.isdir(p)
        )
    ),
)
LOG = out / "escalation.jsonl"
check(
    "the toolkit reads the reply log in the run folder",
    Path(tk._reply_log) == LOG,
    str(tk._reply_log),
)
n_reply = [0]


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


def steps():
    return tk._state.get(-1).step_idx


def run(name, **kw):
    r = tk.execute_tool(name, kw).result
    return r if isinstance(r, dict) else {"value": r}


LIMIT = T.ACTIONS_PER_REPLY
print(
    f"mode under test: up to {LIMIT} motion or gripper call(s) per reply, one move_to up to {T.MAX_MOVE_TO_M} m"
)
s0 = steps()
new_reply()
a = run("move_to", xyz=[0.45, 0.10, 0.20])
b = run("move_to", xyz=[0.45, 0.20, 0.20])
check(
    "two clean moves in one reply are both executed, in order",
    "skipped" not in a
    and "skipped" not in b
    and abs(rpc.pose[1] - 0.20) < 1e-6
    and steps() == s0 + 2,
    f"y {rpc.pose[1]:.3f}, steps +{steps() - s0}",
)
check(
    "a motion result carries the state the routing rule reads",
    "robot0_eef_pos" in json.dumps(a, default=str),
    str(sorted(a))[:120],
)
new_reply()
s1 = steps()
y1 = rpc.pose[1]
a = run("move_to", xyz=[0.45, 0.20, 0.50])  # outside the box: refused
b = run("move_to", xyz=[0.45, 0.00, 0.20])
c = run("close_gripper")
check("a refused call is a tool error", "error" in a, str(a.get("error"))[:90])
check(
    "the following calls of the SAME reply are not executed",
    b.get("skipped") is True
    and c.get("skipped") is True
    and abs(rpc.pose[1] - y1) < 1e-9
    and rpc.width == 0.08,
    str(b)[:200],
)
check(
    "a skipped call is not a tool error and records no new step",
    "error" not in b and "error" not in c and steps() == s1 + 1,
    f"steps +{steps() - s1} (the refused call records one)",
)
check(
    "the reason names the call that went wrong",
    "move_to" in b["reason"] and "refused" in b["reason"],
    b["reason"][:160],
)
new_reply()
a = run("move_to", xyz=[0.45, 0.00, 0.20])
check(
    "the next reply starts afresh",
    "skipped" not in a and abs(rpc.pose[1]) < 1e-6,
    str(a)[:100],
)
new_reply()
rpc.contact_z = 0.05
a = run("move_to", xyz=[0.45, 0.00, 0.02])
b = run("close_gripper")
c = run("move_to", xyz=[0.45, 0.00, 0.15])
check(
    "descent stopped by a contact: close_gripper and the lift of the same reply are not executed",
    b.get("skipped")
    and c.get("skipped")
    and rpc.width == 0.08
    and abs(rpc.pose[2] - 0.05) < 1e-6,
    b.get("reason", "")[:150],
)
new_reply()
rpc.contact_z = None
a = run("move_to", xyz=[0.45, 0.00, 0.15])
new_reply()
a = run("move_to", xyz=[0.45, 0.00, 0.02])
b = run("close_gripper")
c = run("move_to", xyz=[0.45, 0.00, 0.15])
check(
    "grasp on nothing: the lift of the same reply is not executed",
    "skipped" not in b and c.get("skipped") and abs(rpc.pose[2] - 0.02) < 1e-6,
    c.get("reason", "")[:150],
)
new_reply()
run("open_gripper")
rpc.object_width = 0.03
new_reply()
a = run("close_gripper")
b = run("move_to", xyz=[0.45, 0.00, 0.15])
check(
    "grasp that holds: the lift of the same reply IS executed",
    "skipped" not in b and abs(rpc.pose[2] - 0.15) < 1e-6 and rpc.width == 0.03,
    str(b)[:100],
)
new_reply()
rpc.contact_z = 0.03
a = run("move_to", xyz=[0.45, -0.20, 0.10])
b = run("lower_until_contact", max_descent_m=0.08)
c = run("open_gripper")
d = run("move_to", xyz=[0.45, -0.20, 0.15])
check(
    "place chain (move, lower until contact, open, move up): all four executed",
    all("skipped" not in r for r in (a, b, c, d))
    and rpc.width == 0.08
    and abs(rpc.pose[2] - 0.15) < 1e-6,
    str(d)[:100],
)
new_reply()
rpc.contact_z = None
rpc.object_width = 0.03
run("move_to", xyz=[0.45, -0.20, 0.03])
new_reply()
run("close_gripper")
new_reply()
a = run("move_to", xyz=[0.45, -0.20, 0.20])
b = run("lower_until_contact", max_descent_m=0.08)
c = run("open_gripper")
check(
    "lower_until_contact that touches nothing: the gripper is NOT opened in the same reply",
    "skipped" not in b and c.get("skipped") and rpc.width == 0.03,
    c.get("reason", "")[:150],
)
new_reply()
run("open_gripper")
new_reply()
k0 = rpc.moves
rs = [run("move_to", xyz=[0.45, -0.20 + 0.02 * i, 0.20]) for i in range(6)]
done = [r for r in rs if "skipped" not in r]
if LIMIT > 1:
    check(
        f"more than {LIMIT} calls in one reply: only the first {LIMIT} are executed",
        len(done) == LIMIT
        and all(r.get("skipped") for r in rs[LIMIT:])
        and "at most" in rs[LIMIT]["reason"],
        rs[LIMIT].get("reason", "")[:150],
    )
else:
    check(
        "default mode: no limit on the number of clean calls in a reply (as before)",
        len(done) == 6,
    )
# ---- the reply log cannot be read: fall back to the pause between calls
LOG.rename(out / "gone.jsonl")
time.sleep(1.0)
a = run("move_to", xyz=[0.45, 0.20, 0.50])
b = run("move_to", xyz=[0.45, 0.0, 0.20])
check(
    "without the reply log: a call right after a problem is still skipped",
    "error" in a and b.get("skipped"),
    str(b)[:100],
)
time.sleep(1.0)
c = run("move_to", xyz=[0.45, 0.0, 0.20])
check(
    "without the reply log: a call after the pause of a model reply is executed",
    "skipped" not in c,
    str(c)[:100],
)
# ---- a stale reply log (no new line) must not block the episode for ever
(out / "gone.jsonl").rename(LOG)
time.sleep(1.0)
new_reply()
a = run("move_to", xyz=[0.45, 0.20, 0.50])
time.sleep(1.6)
b = run("move_to", xyz=[0.45, 0.10, 0.20])
check(
    "stale reply log: after 1.5 s without a new line the next call is executed",
    "error" in a and "skipped" not in b,
    str(b)[:100],
)
# ---- the finger-gap tool (only offered with FR3_FINGER_GAP=1) is a gripper action like the others: a refusal stops the rest of the reply
if T.FINGER_GAP:
    new_reply()
    a = run("set_finger_gap", width_m=0.2)
    b = run("move_to", xyz=[0.45, 0.1, 0.10])
    check(
        "a refused set_finger_gap stops the following calls of the same reply",
        "error" in a and b.get("skipped") is True,
        str(b)[:120],
    )
    new_reply()
    a = run("set_finger_gap", width_m=0.048)
    b = run("move_to", xyz=[0.45, 0.1, 0.10])
    check(
        "set_finger_gap followed by a move in one reply: both executed",
        "skipped" not in a and "skipped" not in b and abs(rpc.width - 0.048) < 1e-9,
        str(a)[:100],
    )
else:
    new_reply()
    a = run("set_finger_gap", width_m=0.048)
    check(
        "without FR3_FINGER_GAP the tool does not exist for the planner",
        "unknown tool" in str(a.get("error")),
        str(a)[:80],
    )
# ---- other tools are untouched
new_reply()
a = run("move_to", xyz=[0.45, 0.20, 0.50])
v = run("view_env_state", step=-1)
check("read-only tools are never skipped", "skipped" not in v, str(sorted(v))[:100])
print("RESULT:", "ALL CHECKS PASSED" if not fails else f"FAILED {fails}")
sys.exit(1 if fails else 0)
