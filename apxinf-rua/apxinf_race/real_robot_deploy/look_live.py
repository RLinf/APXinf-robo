"""Read-only: what pick_flat would SEE right now. Takes one wrist picture and the tool pose from the running backend (no motion,
no gripper command) and runs the same vision code. usage: look_live.py <pkg_root> [top_z] [out.png]     (planner venv)"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = HERE
if sys.path and os.path.abspath(sys.path[0] or os.getcwd()) == HERE:
    sys.path.pop(0)
sys.path.insert(0, R)
import fr3_rpc  # noqa: E402
import robots  # noqa: E402

pkg_root = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else HERE
robots.__path__.append(os.path.join(pkg_root, "robots_fr3"))
from robots.fr3 import vision  # noqa: E402
from robots.fr3.env_client import finger_line_angle  # noqa: E402
from robots.fr3.robot_spec import _resolve_robot_config_path  # noqa: E402
from robots.franka import perception as franka_perception  # noqa: E402
from robots.franka.runtime_config import set_robot_config_path  # noqa: E402

set_robot_config_path(
    _resolve_robot_config_path(os.path.join(R, "configs", "fr3_thor.yaml"))
)
top = float(sys.argv[2]) if len(sys.argv) > 2 else 0.009
env = fr3_rpc.Env()
ob = env.call("env.get_observation")
cm = env.call("env.get_camera_meta")
st = env.state()
rgb = np.asarray(ob["main_images"])
pose = [float(v) for v in st["tcp_pose"]]
K = np.asarray(
    cm["cameras"][cm["observation_camera_map"]["main"]]["intrinsic_K"], float
)
ang = finger_line_angle(pose[3:])
print(
    f"wrist picture {rgb.shape} {rgb.dtype} | tool point x {pose[0]:.4f} y {pose[1]:+.4f} z {pose[2]:.4f} | finger line {ang:+.3f} rad | gripper width {st['gripper_position']:.4f} holding {st['gripper_holding_object']}"
)
view, found = vision.look_below(
    rgb,
    K,
    vision.pose7_to_matrix(pose)
    @ franka_perception.load_calibration_bundle()["wrist"]["matrix"],
    pose[:3],
    ang,
    top,
)
print(
    {
        k: (round(v, 4) if isinstance(v, float) else v)
        for k, v in found.items()
        if not k.startswith("_")
    }
)
if view is not None and found.get("found"):
    for c in (0.006, 0.004, 0.008):
        g = round(found["length_along_m"] + 2 * c, 3)
        print("  finger gap", g, view.landing(g, found["offset_along_m"], 0.0))
if len(sys.argv) > 3:
    from PIL import Image

    pic = np.array(rgb[..., :3], dtype=np.uint8)
    if view is not None:
        w = pic[view.r0 : view.r1, view.c0 : view.c1]
        w[~view.inside] = (0.6 * w[~view.inside]).astype(np.uint8)
        if found.get("_blob") is not None:
            w[found["_blob"]] = (0.5 * w[found["_blob"]] + 127).astype(np.uint8)
        r, c = int(round(view.ref_px[0])), int(round(view.ref_px[1]))
        pic[max(0, r - 6) : r + 7, max(0, c - 1) : c + 2] = (255, 0, 0)
        pic[max(0, r - 1) : r + 2, max(0, c - 6) : c + 7] = (255, 0, 0)
    Image.fromarray(pic).save(sys.argv[3])
    print("saved", sys.argv[3])
