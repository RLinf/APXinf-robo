"""Markerless 3D camera-to-robot self-calibration using a 3 cm blue cube.
Runs on the Thor against the LIVE backend (no --dry-run); a person must be at the E-stop. No printed target, no ROS.

  1. find the cube on the table with the head camera, estimate the camera's rotation from two 5 cm test moves, align above the cube
  2. grasp it (fingertips 12 mm above the table) and lift
  3. HEAD camera (eye-to-hand): carry the held cube through a 3-D grid; cube seen by the camera <-> known tool point  -> rigid fit
  4. put the cube back where it was picked; its position is then known in the base frame
  5. WRIST camera (eye-in-hand): look at the resting cube from several tool poses                                   -> rigid fit
  6. check both calibrations from a pose not used in the fits, return to the start pose, write the easy_handeye YAMLs + a report

All motion goes through the backend's bounded, force-guarded calls (5% dynamics). Any failed step aborts and leaves the arm where it is.
Usage: calibrate.py [--out DIR] [--port 18910]"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
from fr3_rpc import Env, blob_point, blobs, kabsch, mask_blue, mask_orange  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(_HERE / "calib"))
ap.add_argument("--port", type=int, default=18910)
ap.add_argument(
    "--from-grasp",
    action="store_true",
    help="the operator put the cube between the fingers on the table and the gripper is closed on it: skip steps 1-2",
)
A = ap.parse_args()
OUT = Path(A.out)
OUT.mkdir(parents=True, exist_ok=True)
CUBE = 0.030
GRASP_Z = 0.012
CARRY_Z = 0.10
env = Env(A.port)
log = {"started": time.strftime("%Y-%m-%dT%H:%M:%S"), "steps": []}


def abort(msg):
    print("ABORT:", msg, "| tool at", np.round(env.pose()[:3], 4).tolist(), flush=True)
    log["aborted"] = msg
    json.dump(
        log,
        open(OUT / "calibration_report.json", "w"),
        indent=1,
        default=lambda o: np.asarray(o).tolist(),
    )
    sys.exit(3)


def need(ok, msg):
    if not ok:
        abort(msg)


def head_points():
    """-> (cube point, finger point, cube blob) in the head camera frame; cube = the blue blob nearest to the fingers when held, else the largest"""
    fr, intr = env.frames()
    rgb, dep = fr["head"]
    fb = list(blobs(mask_orange(rgb), 100))[:2]
    pf = None
    if fb:
        m = np.zeros(rgb.shape[:2], bool)
        for b in fb:
            m |= b["mask"]
        pf = blob_point(m, dep, intr["head"], 40)
    return rgb, dep, intr["head"], pf, fb


def cube_in(view, near=None, min_area=60):
    fr, intr = env.frames()
    rgb, dep = fr[view]
    bl = blobs(mask_blue(rgb), min_area)
    if not bl:
        return None, None
    b = (
        min(bl, key=lambda b: (b["u"] - near[0]) ** 2 + (b["v"] - near[1]) ** 2)
        if near is not None
        else bl[0]
    )
    h, w = rgb.shape[:2]
    v, u = np.nonzero(b["mask"])
    if u.min() <= 1 or v.min() <= 1 or u.max() >= w - 2 or v.max() >= h - 2:
        return None, b  # cut by the image border: centroid would be biased
    return blob_point(b["mask"], dep, intr[view]), b


st = env.state()
P0 = env.pose()
print(
    "start tool pose",
    np.round(P0, 4).tolist(),
    "| gripper open",
    st["gripper_open"],
    "| errors",
    st["has_errors"],
    flush=True,
)
need(not env.meta.get("dry_run"), "the backend is in dry-run mode")
if A.from_grasp:
    # The operator put the cube between the fingertips on the table and the gripper is closed on it: skip the search and the grasp.
    need(
        not st["has_errors"]
        and st["gripper_holding_object"]
        and 0.006 <= P0[2] <= 0.03,
        "from-grasp needs no errors and the gripper closed on the cube resting on the table",
    )
    print(
        "1-2. skipped (from-grasp): gripper width %.4f m, fingertips %.1f mm above the table"
        % (st["gripper_position"], 1000 * P0[2]),
        flush=True,
    )
    rgb, dep, hin, pf, _ = head_points()
    bl = blobs(mask_blue(rgb), 60)
    need(bl, "the head camera does not see the cube between the fingers")
    cube0 = bl[0]
    print(
        "   cube at head pixel (%.0f, %.0f), area %d px"
        % (cube0["u"], cube0["v"], cube0["area"]),
        flush=True,
    )
    pick = env.pose()
    GRASP_Z = float(pick[2])
    need(env.move_to([pick[0], pick[1], CARRY_Z], "lift", step=0.05), "lift failed")
    need(env.state()["gripper_holding_object"], "the cube was lost during the lift")
    P0 = np.array(
        [pick[0], pick[1], 0.15, *pick[3:]]
    )  # end above the cube instead of going back down onto it
    log["mode"] = "from_grasp"
else:
    need(
        not st["has_errors"] and st["gripper_open"] and P0[2] >= 0.05,
        "needs no errors, an open gripper and the fingertips >= 5 cm above the table",
    )

    # ---- 1. rotation from two test moves, then align above the cube
    print("1. test moves for the head camera rotation", flush=True)
    obs = {}
    for name, d in (
        ("S", None),
        ("X", [0.05, 0, 0]),
        ("S2", [-0.05, 0, 0]),
        ("Y", [0, 0.05, 0]),
        ("S3", [0, -0.05, 0]),
    ):
        if d is not None:
            need(env.move(d, name).get("ok"), f"test move {name} failed")
        time.sleep(0.4)
        _, _, _, pf, _ = head_points()
        need(pf is not None, "the head camera does not see the fingers")
        obs[name] = pf
    dX, dY = obs["X"] - obs["S"], obs["Y"] - obs["S2"]
    print(
        "   camera saw %.1f and %.1f mm for the two 50 mm moves; angle %.1f deg"
        % (
            1000 * np.linalg.norm(dX),
            1000 * np.linalg.norm(dY),
            np.degrees(
                np.arccos(
                    np.clip(dX @ dY / np.linalg.norm(dX) / np.linalg.norm(dY), -1, 1)
                )
            ),
        ),
        flush=True,
    )
    need(
        abs(np.linalg.norm(dX) - 0.05) < 0.012
        and abs(np.linalg.norm(dY) - 0.05) < 0.012,
        "the test moves were not seen as 5 cm",
    )
    Am = np.stack([dX, dY, np.cross(dX, dY)])
    Bm = np.stack([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]])
    Am /= np.linalg.norm(Am, axis=1, keepdims=True)
    U, _, Vt = np.linalg.svd(Bm.T @ Am)
    R0 = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    rgb, dep, hin, pf, _ = head_points()
    bl = list(blobs(mask_blue(rgb), 120))
    need(bl, "no blue cube seen by the head camera")
    cube0 = bl[0]
    pc = blob_point(cube0["mask"], dep, hin)
    need(pc is not None, "no depth on the cube")
    print(
        "   cube at head pixel (%.0f, %.0f), area %d px"
        % (cube0["u"], cube0["v"], cube0["area"]),
        flush=True,
    )
    for it in range(5):
        rgb, dep, hin, pf, _ = head_points()
        b2 = blobs(mask_blue(rgb), 60)
        need(
            b2 and pf is not None,
            "lost sight of the cube or the fingers while aligning",
        )
        c = min(
            b2, key=lambda b: (b["u"] - cube0["u"]) ** 2 + (b["v"] - cube0["v"]) ** 2
        )
        pc = blob_point(c["mask"], dep, hin)
        need(pc is not None, "no depth on the cube while aligning")
        rel = R0 @ (pc - pf)
        print(
            "   align %d: cube is dx %+.1f dy %+.1f mm from the fingers"
            % (it, 1000 * rel[0], 1000 * rel[1]),
            flush=True,
        )
        if np.hypot(rel[0], rel[1]) < 0.004:
            break
        step = np.array([rel[0], rel[1], 0.0])
        n = np.linalg.norm(step)
        need(
            env.move(step if n <= 0.12 else step * 0.12 / n, "toward the cube").get(
                "ok"
            ),
            "alignment move failed",
        )
    need(
        np.hypot(rel[0], rel[1]) < 0.012, "could not align above the cube within 12 mm"
    )

    # ---- 2. grasp and lift
    print("2. grasp", flush=True)
    p = env.pose()
    need(
        env.move_to([p[0], p[1], GRASP_Z], "down to the grasp height", step=0.03),
        "the descent stopped (contact?)",
    )
    g = env.gripper(False)
    need(
        g.get("holding_object") and 0.015 < g["gripper_width_m"] < 0.045,
        "the cube is not between the fingers (width %.4f)" % g["gripper_width_m"],
    )
    pick = env.pose()
    need(env.move_to([pick[0], pick[1], CARRY_Z], "lift", step=0.05), "lift failed")
    need(env.state()["gripper_holding_object"], "the cube was lost during the lift")
log["pick_tool_pose"] = pick

# ---- 3. head camera: grid with the held cube
print("3. head camera grid", flush=True)
xs, ys = (0.38, 0.47, 0.56), (-0.22, -0.05, 0.12)
grid = [(x, y, 0.13) for x in xs for y in ys] + [
    (0.47, -0.05, 0.06),
    (0.38, 0.12, 0.06),
    (0.56, -0.22, 0.06),
    (0.47, -0.05, 0.20),
    (0.38, -0.22, 0.20),
    (0.56, 0.12, 0.20),
]
Pc, Pb = [], []
for i, tgt in enumerate(grid):
    need(env.move_to(tgt, f"grid {i + 1}/{len(grid)}"), f"grid move {i + 1} failed")
    need(env.state()["gripper_holding_object"], "the cube was dropped")
    time.sleep(0.4)
    rgb, dep, hin, pf, fb = head_points()
    if not fb:
        continue
    fu, fv = np.mean([b["u"] for b in fb]), np.mean([b["v"] for b in fb])
    bl = [
        b for b in blobs(mask_blue(rgb), 60) if np.hypot(b["u"] - fu, b["v"] - fv) < 110
    ]
    if not bl:
        print("   (cube not visible here)", flush=True)
        continue
    pc = blob_point(bl[0]["mask"], dep, hin)
    if pc is None:
        continue
    Pc.append(pc)
    Pb.append(
        env.pose()[:3] + np.array([0.0, 0.0, CUBE / 2 - GRASP_Z])
    )  # cube centre = tool point + (half cube - grasp height)
need(len(Pc) >= 8, f"only {len(Pc)} usable grid observations")
Pc, Pb = np.array(Pc), np.array(Pb)
Rh, th, res = kabsch(Pc, Pb)
for _ in range(
    2
):  # the camera sees the cube's near surfaces, about 11 mm toward the camera from its centre
    toward = th - Pb
    toward /= np.linalg.norm(toward, axis=1, keepdims=True)
    Rh, th, res = kabsch(Pc, Pb + 0.011 * toward)
keep = res < max(0.008, 2.5 * np.median(res))
if keep.sum() >= 8 and keep.sum() < len(res):
    toward = th - Pb[keep]
    toward /= np.linalg.norm(toward, axis=1, keepdims=True)
    Rh, th, res2 = kabsch(Pc[keep], Pb[keep] + 0.011 * toward)
else:
    res2 = res
print(
    "   head camera fit: %d points (%d kept), residual median %.1f mm, max %.1f mm; camera is at %s in the base frame"
    % (
        len(res),
        int(keep.sum()),
        1000 * np.median(res2),
        1000 * np.max(res2),
        np.round(th, 3).tolist(),
    ),
    flush=True,
)
log["head"] = {
    "n": len(res),
    "kept": int(keep.sum()),
    "residual_median_mm": 1000 * float(np.median(res2)),
    "residual_max_mm": 1000 * float(np.max(res2)),
    "R": Rh,
    "t": th,
}
need(
    np.median(res2) < 0.012, "the head camera fit is poor (median residual above 12 mm)"
)

# ---- 4. put the cube back where it was picked
print("4. put the cube back", flush=True)
need(
    env.move_to([pick[0], pick[1], CARRY_Z], "above the pick place"),
    "return move failed",
)
need(
    env.move_to([pick[0], pick[1], GRASP_Z + 0.002], "down", step=0.03),
    "the descent stopped (contact?)",
)
env.gripper(True)
place = env.pose()
need(env.move_to([place[0], place[1], 0.14], "up", step=0.05), "retreat failed")
P_top = np.array(
    [place[0], place[1], CUBE]
)  # centre of the cube's top face, base frame
log["cube_top_base"] = P_top

# ---- 5. wrist camera: views of the resting cube
print("5. wrist camera views", flush=True)
Qc, Qt = [], []


def wrist_obs(tag):
    time.sleep(0.4)
    pc, b = cube_in("wrist", min_area=400)
    if pc is None:
        print(f"   {tag}: cube not fully in the wrist view", flush=True)
        return
    T = env.pose()
    Rt = Rotation.from_quat(T[3:]).as_matrix()
    Qc.append(pc)
    Qt.append(Rt.T @ (P_top - T[:3]))
    print(
        f"   {tag}: cube at wrist pixel ({b['u']:.0f}, {b['v']:.0f}), {pc[2]:.3f} m away",
        flush=True,
    )


for dx, dy, z in (
    (0, 0, 0.14),
    (0.04, 0, 0.14),
    (-0.04, 0, 0.14),
    (0, 0.04, 0.14),
    (0, -0.04, 0.14),
    (0.03, 0.03, 0.18),
    (-0.03, -0.03, 0.18),
    (0, 0, 0.20),
    (0.03, -0.03, 0.11),
    (-0.03, 0.03, 0.11),
):
    need(
        env.move_to([place[0] + dx, place[1] + dy, z], "wrist view"),
        "wrist-view move failed",
    )
    wrist_obs(f"offset ({dx:+.2f}, {dy:+.2f}, z {z:.2f})")
need(env.move_to([place[0], place[1], 0.15], "centre"), "move failed")
for yaw in (0.35, -0.70, 0.35):
    need(env.yaw(yaw).get("ok"), "yaw failed")
    if abs(env.state()["yaw_from_home_rad"]) > 0.05:
        wrist_obs("yaw %+.2f" % env.state()["yaw_from_home_rad"])
need(len(Qc) >= 6, f"only {len(Qc)} usable wrist observations")
Rw, tw, resw = kabsch(np.array(Qc), np.array(Qt))
print(
    "   wrist camera fit: %d points, residual median %.1f mm, max %.1f mm; camera sits at %s in the tool frame"
    % (
        len(resw),
        1000 * np.median(resw),
        1000 * np.max(resw),
        np.round(tw, 3).tolist(),
    ),
    flush=True,
)
log["wrist"] = {
    "n": len(resw),
    "residual_median_mm": 1000 * float(np.median(resw)),
    "residual_max_mm": 1000 * float(np.max(resw)),
    "R": Rw,
    "t": tw,
}
need(
    np.median(resw) < 0.012,
    "the wrist camera fit is poor (median residual above 12 mm)",
)

# ---- 6. check from a pose not used in the fits, go back, write the files
print("6. check and write", flush=True)
need(env.yaw(0.2).get("ok"), "yaw failed")
need(env.move_to([place[0] + 0.03, place[1] - 0.04, 0.16], "check pose"), "move failed")
time.sleep(0.4)
T = env.pose()
Rt = Rotation.from_quat(T[3:]).as_matrix()
pw, _ = cube_in("wrist", min_area=400)
ph, _ = cube_in("head", near=(cube0["u"], cube0["v"]))
chk = {}
if pw is not None:
    e = T[:3] + Rt @ (Rw @ pw + tw) - P_top
    chk["wrist_error_mm"] = (1000 * e).tolist()
    print(
        "   wrist camera puts the cube top at an error of (%.1f, %.1f, %.1f) mm"
        % tuple(1000 * e),
        flush=True,
    )
if ph is not None:
    e = Rh @ ph + th - P_top
    chk["head_error_mm"] = (1000 * e).tolist()
    print(
        "   head camera puts the cube top at an error of (%.1f, %.1f, %.1f) mm (unoccluded cube; the fit used the held cube)"
        % tuple(1000 * e),
        flush=True,
    )
log["check"] = chk
need(env.yaw(-env.state()["yaw_from_home_rad"]).get("ok"), "yaw back failed")
need(
    env.move_to([P0[0], P0[1], max(P0[2], 0.10)], "back toward the start"),
    "return failed",
)
env.move_to(P0[:3], "start pose")


def yaml_text(name, eye_on_hand, R, t):
    q = Rotation.from_matrix(R).as_quat()
    return (
        "parameters:\n  eye_on_hand: %s\n  robot_base_frame: fr3_link0\n  robot_effector_frame: fr3_tool_point\n  tracking_base_frame: %s_color_optical_frame\n"
        "  tracking_marker_frame: blue_cube\n  namespace: fr3_thor_self_calibration\n"
        % ("true" if eye_on_hand else "false", name)
        + "transformation:\n  x: %.6f\n  y: %.6f\n  z: %.6f\n  qx: %.8f\n  qy: %.8f\n  qz: %.8f\n  qw: %.8f\n"
        % (t[0], t[1], t[2], q[0], q[1], q[2], q[3])
    )


(OUT / "fr3_external_cube_eye_on_base.yaml").write_text(
    yaml_text("third_person", False, Rh, th)
)
(OUT / "fr3_wrist_cube_eye_on_hand.yaml").write_text(yaml_text("wrist_1", True, Rw, tw))
log["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
log["end_tool_pose"] = env.pose()
json.dump(
    log,
    open(OUT / "calibration_report.json", "w"),
    indent=1,
    default=lambda o: np.asarray(o).tolist(),
)
print(
    "DONE: wrote",
    OUT / "fr3_external_cube_eye_on_base.yaml",
    "and",
    OUT / "fr3_wrist_cube_eye_on_hand.yaml",
    "| has_errors",
    env.state()["has_errors"],
)
