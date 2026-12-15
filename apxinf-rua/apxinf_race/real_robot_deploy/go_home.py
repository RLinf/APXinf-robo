"""go_home.py - bring the FR3 to its start pose through the backend. Operator tool; it never asks questions itself
(go_home.sh and live_episode.sh do the asking). The motion is the backend's guarded go_home: 5% speed, every sub-move
stops on contact, position AND orientation are restored. Path: straight up to the travel height -> across -> turn the
gripper upright -> start height; then the gripper opens.

  go_home.py --check           where the arm is relative to the start pose. No motion.
                               exit 0 = at the start pose | 1 = not there | 3 = not there and the gripper holds something
                                    2 = backend not ready | 6 = the robot reports an error
  go_home.py                   go to the start pose, then open the gripper.
                               exit 0 = done | 2 / 6 as above | 3 = holding something (refused) | 4 = stopped on the way | 5 = not at the pose afterwards
  go_home.py --release-first   open the gripper in place first (the operator has a hand under the held object)
  go_home.py --recover         clear a robot error first (the operator released the emergency stop and checked the area)
"""

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fr3_rpc import Env, RpcError  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--check", action="store_true")
ap.add_argument("--release-first", action="store_true")
ap.add_argument("--recover", action="store_true")
ap.add_argument(
    "--allow-dry-run",
    action="store_true",
    help="for wiring tests against a dry-run backend (nothing moves)",
)
ap.add_argument("--port", type=int, default=18910)
A = ap.parse_args()
LEG = {
    "up": "上升",
    "across": "平移",
    "turn": "摆正夹爪",
    "to the home height": "到起始高度",
}


def say(*a):
    print(*a, flush=True)


try:
    env = Env(A.port)
except Exception as exc:  # noqa: BLE001
    say(
        f"起始位: 后端没有应答（127.0.0.1:{A.port}）：{type(exc).__name__}。先运行 bash services.sh status 看看。"
    )
    sys.exit(2)
dry = bool(env.meta.get("dry_run"))
if dry and not A.allow_dry_run:
    say(
        "起始位: 后端是空跑模式（不会给机械臂发动作）。真机请用 bash services.sh restart-backend --live"
    )
    sys.exit(2)
h = env.call("env.home_status")
if not h.get("configured"):
    say("起始位: 后端没有配置起始位（需要带 configs/backend_thor.json 重启后端）。")
    sys.exit(2)
if h["has_errors"]:
    if A.recover and not A.check:
        r = env.call("env.recover_errors")
        say(
            "清除报错:",
            "已清除" if not r.get("has_errors") else "没有清掉（急停是否已松开？）",
        )
        h = env.call("env.home_status")
    if h["has_errors"]:
        say(
            "起始位: 机械臂处于报错状态（急停或碰撞保护）。松开急停、确认周围安全后运行:  bash go_home.sh --recover"
        )
        sys.exit(6)

p, hp, travel = h["tool_pose"], h["home_tool_pose"], h["travel_z_m"]
grip = (
    "张开"
    if h["gripper_open"]
    else (
        "夹着东西（%.0f mm）" % (1000 * h["gripper_width_m"])
        if h["holding_object"]
        else "合着"
    )
)
say(
    "起始位: 指尖在 x %.2f、y %+.2f、离桌面 %.0f cm，夹爪朝下并张开。"
    % (hp[0], hp[1], 100 * hp[2])
)
say(
    "现在  : 指尖在 x %.2f、y %+.2f、离桌面 %.1f cm，夹爪%s；离起始位 %.1f cm，姿态差 %.1f°%s"
    % (
        p[0],
        p[1],
        100 * p[2],
        grip,
        100 * h["position_error_m"],
        math.degrees(h["turn_rad"]),
        "  -> 已在起始位" if h["at_home"] else "",
    )
)
if not h["at_home"]:
    steps = []
    if h["holding_object"]:
        steps.append("先原地张开夹爪（东西会掉，请用手接住）")
    if p[2] < travel - 0.002:
        steps.append(
            "竖直上升 %.0f cm（到离桌面 %.0f cm）"
            % (100 * (travel - p[2]), 100 * travel)
        )
    d = math.hypot(hp[0] - p[0], hp[1] - p[1])
    if d > 0.0015:
        steps.append(
            "在这个高度平移 %.0f cm" % (100 * d)
            if d >= 0.01
            else "平移 %.0f mm" % (1000 * d)
        )
    if h["turn_rad"] > 0.003:
        steps.append(
            "把夹爪摆正（转 %.0f°）" % math.degrees(h["turn_rad"])
            if h["turn_rad"] >= 0.0175
            else "微调姿态"
        )
    if abs(hp[2] - max(travel, p[2] if p[2] > travel else travel)) > 0.0015:
        steps.append("到离桌面 %.0f cm" % (100 * hp[2]))
    if not h["gripper_open"] and not h["holding_object"]:
        steps.append("张开夹爪")
    say("归位路径: " + " → ".join(steps) + "。全程 5% 速度，碰到东西自动停。")
if A.check:
    sys.exit(0 if h["at_home"] else (3 if h["holding_object"] else 1))
if h["at_home"]:
    say("已经在起始位，不需要动。")
    sys.exit(0)

if h["holding_object"]:
    if not A.release_first:
        say(
            "夹爪里夹着东西：没有归位。请运行  bash go_home.sh  （它会让你先用手接住，再张开夹爪）。"
        )
        sys.exit(3)
    r = env.call("env.set_gripper", open=True)
    say("夹爪已张开（宽 %.0f mm）。" % (1000 * float(r.get("gripper_width_m") or 0)))
try:
    r = env.call("env.go_home", timeout=300)
except RpcError as exc:
    say("后端拒绝归位:", str(exc).replace("env.go_home: ", ""))
    say("机械臂没有动。请检查后端日志与关节限位。")
    sys.exit(4)
if not r.get("ok"):
    f = r.get("final_tcp_pose") or [float("nan")] * 3
    why = (
        "碰到东西（受力变化）自动停下"
        if "contact" in str(r.get("reason"))
        else "机械臂报了异常: " + str(r.get("reason"))
    )
    say(
        "归位在「%s」这一段停下了：%s。"
        % (LEG.get(r.get("stopped_in"), r.get("stopped_in")), why)
    )
    say(
        "机械臂停在 x %.2f、y %+.2f、离桌面 %.1f cm。移开挡住的东西后重新运行即可。"
        % (f[0], f[1], 100 * f[2])
    )
    sys.exit(4)
if not env.call("env.home_status")["gripper_open"]:
    env.call("env.set_gripper", open=True)
h = env.call("env.home_status")
if dry:
    say("空跑：命令都检查过了，机械臂没有动（经过 %d 段）。" % r.get("sub_moves", 0))
    sys.exit(0)
say(
    "已到起始位：位置误差 %.1f mm，姿态误差 %.2f°，夹爪%s。（走了 %d 小段%s）"
    % (
        1000 * h["position_error_m"],
        math.degrees(h["turn_rad"]),
        "张开" if h["gripper_open"] else "没有张开",
        r.get("sub_moves", 0),
        "；起步时有负载释放" if r.get("load_released_first") else "",
    )
)
sys.exit(0 if h["at_home"] else 5)
