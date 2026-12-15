"""Minimal client for the FR3 backend (RPent wire format), stdlib + numpy. Used by the smoke test and the calibration routine on the Thor."""

import base64
import json
import urllib.request

import numpy as np

_OP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _enc(o):
    if isinstance(o, np.ndarray):
        return {
            "__ndarray__": base64.b64encode(np.ascontiguousarray(o).tobytes()).decode(
                "ascii"
            ),
            "dtype": str(o.dtype),
            "shape": list(o.shape),
        }
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o).__name__)


def _dec(o):
    if isinstance(o, dict):
        if "__ndarray__" in o:
            return (
                np.frombuffer(base64.b64decode(o["__ndarray__"]), dtype=o["dtype"])
                .reshape(o["shape"])
                .copy()
            )
        if "__npscalar__" in o:
            return o["__npscalar__"]
        return {k: _dec(v) for k, v in o.items()}
    return [_dec(v) for v in o] if isinstance(o, list) else o


class RpcError(RuntimeError):
    pass


class Env:
    def __init__(self, port=18910, host="127.0.0.1"):
        self.url = f"http://{host}:{port}/call"
        self.meta = self.call("env.get_env_meta")

    def call(self, method, *args, timeout=180, **kwargs):
        body = json.dumps(
            {
                "method": method,
                "args": list(args),
                "kwargs": kwargs,
                "session_id": None,
            },
            default=_enc,
        ).encode()
        with _OP.open(
            urllib.request.Request(
                self.url, data=body, headers={"Content-Type": "application/json"}
            ),
            timeout=timeout,
        ) as r:
            d = _dec(json.loads(r.read()))
        if not d.get("ok"):
            raise RpcError(f"{method}: {d.get('error')}")
        return d["result"]

    # ---- reading
    def pose(self):
        return np.array(
            self.call("env.get_robot_state")["raw_base_state"]["tcp_pose"], float
        )

    def state(self):
        return self.call("env.get_robot_state")["raw_base_state"]

    def frames(self):
        """-> {'wrist': (rgb, depth_m), 'head': (rgb, depth_m)} and the camera intrinsics (fx, fy, cx, cy) per view"""
        ob = self.call("env.get_observation")
        cm = self.call("env.get_camera_meta")
        names = cm["observation_camera_map"]
        K = {
            k: cm["cameras"][names[m]]["intrinsic_K"]
            for k, m in (("wrist", "main"), ("head", "extra_0"))
        }
        intr = {k: (v[0][0], v[1][1], v[0][2], v[1][2]) for k, v in K.items()}
        return {
            "wrist": (ob["main_images"], ob["main_depths"]),
            "head": (ob["extra_view_images"][0], ob["extra_view_depths"][0]),
        }, intr

    # ---- motion (each call is bounded and guarded by the server)
    def move(self, delta, note=""):
        r = self.call("env.move_delta", delta_xyz=np.asarray(delta, dtype=np.float32))
        tag = (
            "ok"
            if r.get("ok")
            else ("CONTACT" if r.get("stopped_by_contact") else "FAILED")
        )
        print(
            f"  move {note} {np.round(np.asarray(delta, float), 4).tolist()} -> {tag}; tool now {np.round(r['final_tcp_pose'][:3], 4).tolist()}"
            + (f" | {r.get('exception')}" if r.get("exception") else ""),
            flush=True,
        )
        return r

    def move_to(self, xyz, note="", step=0.12):
        """Straight line to an absolute tool position in segments of at most `step` metres. Stops at the first failed segment."""
        while True:
            cur = self.pose()[:3]
            d = np.asarray(xyz, float) - cur
            n = float(np.linalg.norm(d))
            if n < 0.0015:
                return True
            r = self.move(d if n <= step else d * step / n, note)
            if not r.get("ok"):
                return False

    def yaw(self, rad, note=""):
        r = self.call(
            "env.rotate_delta", delta_rpy=np.asarray([0.0, 0.0, rad], dtype=np.float32)
        )
        print(
            f"  yaw {note} {rad:+.3f} rad -> {'ok' if r.get('ok') else 'FAILED'}"
            + (f" | {r.get('exception')}" if r.get("exception") else ""),
            flush=True,
        )
        return r

    def gripper(self, open):  # noqa: A002
        r = self.call("env.set_gripper", open=bool(open))
        print(
            f"  gripper {'open' if open else 'close'} -> ok {r.get('ok')}, width {r.get('gripper_width_m')}, holding {r.get('holding_object')}",
            flush=True,
        )
        return r


# ---- small vision helpers shared by the routines
def mask_blue(rgb):
    r, g, b = [rgb[..., i].astype(np.int32) for i in range(3)]
    s = r + g + b + 1
    return (b - r > 45) & (g - r > 15) & (b * 100 // s > 36) & (s > 150)


def mask_orange(rgb):
    r, g, b = [rgb[..., i].astype(np.int32) for i in range(3)]
    return (r > 140) & (r - g > 55) & (g > b + 15) & (b < 140)


def blobs(mask, min_area=60):
    from scipy import ndimage

    lab, n = ndimage.label(mask)
    out = []
    for i in range(1, n + 1):
        m = lab == i
        a = int(m.sum())
        if a >= min_area:
            v, u = np.nonzero(m)
            out.append(
                {"area": a, "u": float(u.mean()), "v": float(v.mean()), "mask": m}
            )
    return sorted(out, key=lambda b: -b["area"])


def blob_point(mask, depth, intr, min_px=25):
    """robust 3D centroid (camera frame, metres) of the visible surface of a blob, or None"""
    fx, fy, cx, cy = intr
    v, u = np.nonzero(mask & (depth > 0.08) & (depth < 2.0))
    if len(v) < min_px:
        return None
    z = depth[v, u]
    keep = np.abs(z - np.median(z)) < 0.02
    if keep.sum() < min_px:
        return None
    u, v, z = u[keep], v[keep], z[keep]
    return np.array(
        [np.mean((u - cx) * z / fx), np.mean((v - cy) * z / fy), np.mean(z)]
    )


def kabsch(A, B):
    """rigid transform with B ~= R @ A + t (rows are points); returns R, t, residual norms"""
    A, B = np.asarray(A, float), np.asarray(B, float)
    ca, cb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((B - cb).T @ (A - ca))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    t = cb - R @ ca
    return R, t, np.linalg.norm((A @ R.T + t) - B, axis=1)
