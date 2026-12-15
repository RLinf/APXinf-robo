"""Read-only check of the camera calibration THROUGH THE PLANNER'S OWN TOOLS (no motion command is sent).

Builds the FR3 toolkit against the live backend with the real calibration files, takes one state snapshot, finds the
blue cube in both images and calls the planner's back_project on its pixel. Compares with where the cube is known to be.

  PYTHONPATH=/path/to/RPent RPENT_REPO_ROOT=/path/to/RPent python3 -B calib_check.py --expect 0.4798 0.1049 0.030
"""

import argparse
import os
import sys
import tempfile
from argparse import Namespace
from pathlib import Path

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
if sys.path and os.path.abspath(sys.path[0] or os.getcwd()) == HERE:
    sys.path.pop(0)
import robots  # noqa: E402

robots.__path__.append(os.path.join(HERE, "robots_fr3"))

ap = argparse.ArgumentParser()
ap.add_argument("--backend", default="http://127.0.0.1:18910")
ap.add_argument("--robot-config", default=os.path.join(HERE, "configs/fr3_thor.yaml"))
ap.add_argument(
    "--expect",
    type=float,
    nargs=3,
    required=True,
    help="known x y z of the centre of the cube's top face, base frame",
)
A = ap.parse_args()

from robots.fr3 import get_robot_spec, get_toolkit  # noqa: E402
from rpent.dashboard.events import NullDashboardEventSink  # noqa: E402
from rpent.utils.logging import init_output_dir  # noqa: E402

out = Path(tempfile.mkdtemp(prefix="fr3_calibcheck_"))
init_output_dir(out)
spec = get_robot_spec()
args = Namespace(
    robot_config=A.robot_config,
    task_id=0,
    env_endpoint=A.backend,
    output_dir=str(out),
    memory_dir=os.path.join(HERE, "memory_fr3"),
)
cfg = spec.parse_config(args)
_, kwargs = spec.init_runtime(args, out, NullDashboardEventSink(), None)
tk = get_toolkit(
    runtime_kwargs=kwargs, dashboard_events=NullDashboardEventSink(), config=cfg
)


def run(name, **kw):
    res = tk.execute_tool(name, kw).result
    return res if isinstance(res, dict) else {"value": res}


snap = run("view_env_state", step=0)
state = snap["state"]
print(
    "tool point",
    state["robot0_eef_pos"],
    "| gripper open",
    state["gripper_open"],
    "| finger line angle",
    state["finger_line_angle_rad"],
    "rad",
)
expect = np.array(A.expect)


def cube_pixel(path):
    rgb = np.asarray(Image.open(path).convert("RGB")).astype(np.int32)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    s = r + g + b + 1
    mask = (b - r > 45) & (g - r > 15) & (b * 100 // s > 36) & (s > 150)
    v, u = np.nonzero(mask)
    if len(v) < 60:
        return None
    mu, mv = np.median(u), np.median(v)
    keep = (np.abs(u - mu) < 45) & (np.abs(v - mv) < 45)
    return int(round(v[keep].mean())), int(round(u[keep].mean())), int(keep.sum())


for camera, key in (("wrist", "image_wrist_path"), ("third_person", "image_cam_path")):
    px = cube_pixel(snap[key])
    if px is None:
        print(f"{camera}: the cube is not visible in this image")
        continue
    row, col, n = px
    r = run("back_project", row=row, col=col, camera=camera)
    if "point_base" not in r:
        print(
            f"{camera}: pixel (row {row}, col {col}), {n} px -> back_project error: {r.get('error')}"
        )
        continue
    p = np.array(r["point_base"], float)
    e = 1000 * (p - expect)
    print(
        f"{camera}: pixel (row {row}, col {col}), {n} px, depth {r.get('depth_m')} m -> point {np.round(p, 4).tolist()} | error vs the known cube top: "
        f"dx {e[0]:+.1f} dy {e[1]:+.1f} dz {e[2]:+.1f} mm (horizontal {np.hypot(e[0], e[1]):.1f} mm)"
    )
print("images:", snap["image_wrist_path"], snap["image_cam_path"])
