"""Read-only snapshot of both cameras through the running backend (no motion). usage: snap.py <out_dir>   (run with venv_cv)"""

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import fr3_rpc  # noqa: E402

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
env = fr3_rpc.Env()
frames, intr = env.frames()
st = env.state()
for name, (rgb, depth) in frames.items():
    cv2.imwrite(
        str(out / f"{name}.png"), cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)
    )
    np.save(out / f"{name}_depth.npy", np.asarray(depth, np.float32))
    d = np.asarray(depth)
    ok = np.isfinite(d) & (d > 0.05)
    print(
        f"{name}: image {np.asarray(rgb).shape}, depth valid {100 * ok.mean():.0f}%, median depth {np.median(d[ok]):.3f} m, K {tuple(round(float(v), 1) for v in intr[name])}"
    )
p = st["tcp_pose"]
print(
    "tool point x %.3f y %.3f z %.3f | gripper %s | errors %s | time %s"
    % (
        p[0],
        p[1],
        p[2],
        "open" if st["gripper_open"] else "closed",
        st["has_errors"],
        time.strftime("%H:%M:%S"),
    )
)
json.dump(
    {
        "tcp_pose": [float(v) for v in p],
        "intrinsics": {k: [float(x) for x in v] for k, v in intr.items()},
        "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    },
    open(out / "meta.json", "w"),
)
