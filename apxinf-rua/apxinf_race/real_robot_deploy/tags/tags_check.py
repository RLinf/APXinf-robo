"""tags_check.py - the four printed tags stuck on the table (ArUco 4x4, ids 0-3, black square 60 mm) as fixed reference marks.

  tags_check.py look                 detect the tags in the fixed camera's picture and print what is found (changes nothing)
  tags_check.py reference            store the present picture as the reference (tags/reference.json + reference_frame.png)
  tags_check.py check [--quiet]      compare the present picture with the reference: has the camera (or a tag) moved?
        exit 0 = same as the reference | 1 = the camera (or the table) moved | 4 = single tags were moved, camera fine
             2 = fewer than two reference tags visible, cannot judge | 3 = no reference / backend not reachable

Read-only for the robot: it only asks the backend for camera pictures (env.get_observation). Runs in venv_cv (OpenCV), not in the
planner's environment. The table positions it prints come from the camera calibration (calib/fr3_external_cube_eye_on_base.yaml)."""

import json
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import fr3_rpc  # noqa: E402

DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
IDS = (0, 1, 2, 3)
TAG_MM = 60.0
DESIGN = {
    0: (0.26, -0.26),
    1: (0.26, 0.20),
    2: (0.71, 0.19),
    3: (0.70, 0.03),
}  # where the layout sheet asked for them (base frame, m)
SHIFT_PX = 2.0  # a tag whose corners sit more than this far from the reference counts as displaced
REF = HERE / "reference.json"


def calibration():
    text = (ROOT / "calib" / "fr3_external_cube_eye_on_base.yaml").read_text()
    v = {
        k: float(re.search(rf"^\s*{k}:\s*([-0-9.eE]+)", text, re.M).group(1))
        for k in ("x", "y", "z", "qx", "qy", "qz", "qw")
    }
    x, y, z, w = v["qx"], v["qy"], v["qz"], v["qw"]
    n = (x * x + y * y + z * z + w * w) ** 0.5
    x, y, z, w = x / n, y / n, z / n, w / n
    R = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    return np.array([v["x"], v["y"], v["z"]]), R


def grab(env, n):
    """n colour frames of the fixed camera (RGB) and its intrinsic matrix"""
    cm = env.call("env.get_camera_meta")
    names = cm["observation_camera_map"]
    K = np.array(cm["cameras"][names["extra_0"]]["intrinsic_K"], float)
    frames = []
    for _ in range(n):
        ob = env.call("env.get_observation")
        frames.append(np.asarray(ob["extra_view_images"][0]))
        time.sleep(0.15)
    return frames, K


def detect(frames):
    """-> {id: mean corner pixels (4 x 2) over the frames in which it was found}, {id: number of frames}"""
    p = cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det = cv2.aruco.ArucoDetector(DICT, p)
    acc = {}
    cnt = {}
    for f in frames:
        gray = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
        corners, ids, _ = det.detectMarkers(gray)
        if ids is None:
            continue
        for c, i in zip(corners, ids.flatten()):
            i = int(i)
            if i in IDS:
                acc.setdefault(i, []).append(c.reshape(4, 2))
                cnt[i] = cnt.get(i, 0) + 1
    return {i: np.mean(v, 0) for i, v in acc.items()}, cnt


def table_xy(px, K, t, R):
    ray = R @ (np.linalg.inv(K) @ np.array([px[0], px[1], 1.0]))
    s = (0.0 - t[2]) / ray[2]
    return (t + s * ray)[:2]


def describe(found, K, t, R):
    out = {}
    for i, c in sorted(found.items()):
        xy = np.array([table_xy(p, K, t, R) for p in c])
        sides = [
            float(np.linalg.norm(xy[k] - xy[(k + 1) % 4])) * 1000 for k in range(4)
        ]
        diag = [
            float(np.linalg.norm(xy[0] - xy[2])) * 1000,
            float(np.linalg.norm(xy[1] - xy[3])) * 1000,
        ]
        centre = xy.mean(0)
        top = (
            xy[1] - xy[0]
        )  # the marker picture's top edge: from its top-left to its top-right corner
        out[i] = {
            "corner_px": [[round(float(a), 2) for a in p] for p in c],
            "side_px": round(
                float(
                    np.mean([np.linalg.norm(c[k] - c[(k + 1) % 4]) for k in range(4)])
                ),
                1,
            ),
            "centre_table_m": [round(float(centre[0]), 4), round(float(centre[1]), 4)],
            "corner_table_m": [[round(float(a), 4) for a in p] for p in xy],
            "side_mm": [round(s, 1) for s in sides],
            "diagonal_mm": [round(s, 1) for s in diag],
            "top_edge_direction_deg": round(
                float(np.degrees(np.arctan2(top[0], top[1]))), 1
            ),
            "off_design_cm": round(
                float(np.linalg.norm(centre - np.array(DESIGN[i]))) * 100, 1
            ),
        }
    return out


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "look"
    quiet = "--quiet" in sys.argv
    try:
        env = fr3_rpc.Env()
        frames, K = grab(env, 8 if mode != "check" else 4)
    except Exception as e:  # noqa: BLE001
        print(f"定位码检查：读不到相机画面（{type(e).__name__}: {str(e)[:120]}）")
        return 3
    t, R = calibration()
    found, cnt = detect(frames)
    info = describe(found, K, t, R)
    if mode in ("look", "reference"):
        print(
            f"fixed camera: {len(frames)} frames, tags found: {sorted(found)} (frames in which each was seen: {cnt})"
        )
        for i in IDS:
            if i not in info:
                print(f"  tag {i}: NOT FOUND")
                continue
            d = info[i]
            print(
                f"  tag {i}: centre on the table x {d['centre_table_m'][0]:.3f}, y {d['centre_table_m'][1]:+.3f} m ({d['off_design_cm']:.1f} cm from the sheet's spot) | measured sides "
                f"{d['side_mm']} mm (printed 60.0), diagonals {d['diagonal_mm']} (84.9) | {d['side_px']} px per side | top edge turned {d['top_edge_direction_deg']:+.1f} deg"
            )
        if info:
            allsides = [s for d in info.values() for s in d["side_mm"]]
            print(
                f"  all sides: mean {np.mean(allsides):.2f} mm, min {min(allsides):.1f}, max {max(allsides):.1f} (printed: 60.0) -> scale error of the camera calibration on the table {100 * (np.mean(allsides) / TAG_MM - 1):+.1f}%"
            )
        vis = cv2.cvtColor(frames[-1], cv2.COLOR_RGB2BGR)
        for i, c in found.items():
            cv2.polylines(
                vis, [np.round(c).astype(np.int32)], True, (0, 200, 0), 1, cv2.LINE_AA
            )
            cv2.putText(
                vis,
                str(i),
                (int(c[:, 0].mean()) - 4, int(c[:, 1].max()) + 14),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 160, 0),
                1,
                cv2.LINE_AA,
            )
        cv2.imwrite(
            str(
                HERE
                / (
                    "reference_frame_marked.png"
                    if mode == "reference"
                    else "look_marked.png"
                )
            ),
            vis,
        )
        cv2.imwrite(
            str(HERE / ("reference_frame.png" if mode == "reference" else "look.png")),
            cv2.cvtColor(frames[-1], cv2.COLOR_RGB2BGR),
        )
        if mode == "reference":
            if len(found) < 2:
                print("fewer than two tags found: NO reference stored")
                return 2
            if REF.exists():
                REF.rename(
                    HERE / f"reference_{time.strftime('%Y%m%d_%H%M%S')}.json.bak"
                )
            json.dump(
                {
                    "stored_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    "tag_mm": TAG_MM,
                    "dictionary": "DICT_4X4_50",
                    "camera_K": K.tolist(),
                    "camera_position_m": t.tolist(),
                    "tool_point_m": [round(float(a), 4) for a in env.pose()[:3]],
                    "tags": {str(i): d for i, d in info.items()},
                },
                open(REF, "w"),
                indent=1,
            )
            print(f"reference stored: {REF} ({len(found)} tags)")
        return 0
    # ---- check
    if not REF.exists():
        print("定位码检查：还没有基准（先运行 tags_check.py reference）")
        return 3
    ref = json.load(open(REF))["tags"]
    shifts = {}
    for i, c in found.items():
        if str(i) in ref:
            r = np.array(ref[str(i)]["corner_px"])
            # corners in the same order (the tag is not turned); use the mean corner displacement
            shifts[i] = float(np.mean(np.linalg.norm(c - r, axis=1)))
    json.dump(
        {
            "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "shift_px": {str(k): round(v, 2) for k, v in shifts.items()},
            "found": sorted(found),
        },
        open(HERE / "last_check.json", "w"),
    )
    txt = "，".join(f"{i} 号 {v:.1f}" for i, v in sorted(shifts.items()))
    if len(shifts) < 2:
        print(
            f"定位码检查：只看到 {len(shifts)} 个基准里的码（机械臂挡住了，或光线变了），这次无法判断相机有没有动。"
        )
        return 2
    moved = [i for i, v in shifts.items() if v > SHIFT_PX]
    still = [i for i in shifts if i not in moved]
    if not moved:
        if not quiet:
            print(
                f"定位码检查：相机位置与基准一致（看到 {len(shifts)} 个码，偏移 {txt} 像素，都在 {SHIFT_PX:.0f} 像素以内）"
            )
        return 0
    if len(still) >= 2:
        print(
            f"定位码检查：相机没动，但 {'、'.join(str(i) for i in sorted(moved))} 号码的位置变了（偏移 {txt} 像素）。把它贴回原处，或重新记录基准。"
        )
        return 4
    print(
        f"定位码检查：相机（或桌子）相对基准移动了：偏移 {txt} 像素（允许 {SHIFT_PX:.0f}）。标定可能已失效：请先运行 calibrate.py 重新标定或运行 tags_check.py record 重新记录基准。"
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
