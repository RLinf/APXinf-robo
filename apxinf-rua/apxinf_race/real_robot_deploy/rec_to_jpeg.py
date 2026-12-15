"""rec_to_jpeg.py <recording dir> [--keep]  - turn a backend recording (frames.bin + frames.jsonl) into JPEG pictures.
Writes <dir>/head/000000.jpg ..., <dir>/wrist/000000.jpg ... and <dir>/times.json; deletes frames.bin unless --keep.
Run with the planner's python (it has Pillow):  venv/bin/python -B rec_to_jpeg.py runs/<run>_video"""

import json
import os
import sys
import zlib

import numpy as np
from PIL import Image

d = sys.argv[1].rstrip("/")
keep = "--keep" in sys.argv
rows = [json.loads(line) for line in open(d + "/frames.jsonl") if line.strip()]
names = {"third_person": "head", "wrist_1": "wrist"}
out = {}
n = {}
with open(d + "/frames.bin", "rb") as f:
    for r in rows:
        cam = names.get(r["cam"], r["cam"])
        os.makedirs(f"{d}/{cam}", exist_ok=True)
        f.seek(r["off"])
        img = np.frombuffer(zlib.decompress(f.read(r["len"])), dtype=np.uint8).reshape(
            r["shape"]
        )
        i = n.get(cam, 0)
        Image.fromarray(img).save(f"{d}/{cam}/{i:06d}.jpg", quality=90)
        out.setdefault(cam, []).append(r["t"])
        n[cam] = i + 1
json.dump(out, open(d + "/times.json", "w"))
if not keep:
    os.remove(d + "/frames.bin")
span = {c: (round(t[-1] - t[0], 1), len(t)) for c, t in out.items() if t}
print(
    "converted:",
    {
        c: f"{k} frames over {s} s = {k / max(s, 0.1):.1f} fps"
        for c, (s, k) in span.items()
    },
    "| folder size MB:",
    round(
        sum(
            os.path.getsize(os.path.join(dp, fn))
            for dp, _, fs in os.walk(d)
            for fn in fs
        )
        / 1e6,
        1,
    ),
)
