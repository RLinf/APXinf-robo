"""Find the coloured object straight below the gripper in the wrist camera's picture (numpy + scipy only, no OpenCV).

Used by the planner tool ``pick_flat``. Everything here is read-only arithmetic on one picture:

  1. every pixel of a window is intersected with the horizontal plane of the object's top face, using the camera intrinsics,
     the hand-eye calibration and the tool pose (the same chain as the planner's back_project, without the depth image);
  2. coloured pixels are objects (the objects on this rig are painted; table, board and tags are white, pale wood, grey or
     black); the orange fingers lie below the window;
  3. the blob of ONE colour nearest to the point below the tool point is the object (a neighbour of another colour is not
     merged into it);
  4. along the line on which the fingers close, the MIDDLE between the blob's two ends is what the fingertips must straddle;
     across that line its centre of area is where the finger pads find material.

Calibration note: the wrist camera's hand-eye calibration places objects about
11 mm too far from the camera relative to the fixed camera and fingertip touch
measurements. The camera sits beside the finger line, so this systematic offset
lies ACROSS the finger line; ALONG the finger line the two cameras agree within
2 mm. ``AWAY_BIAS_M`` compensates for it so all results are relative to the true
tool axis.

Along the finger line a smaller error remains: the same letter, seen from z = 0.12 m and then from z = 0.04 m while the arm
went straight down, read 0.3 to 0.9 mm (mean 0.6 mm, six descents) further along the hand's -y axis from the lower height. So
the line the camera takes for "straight below" leans by about 0.0075 rad; ``ALONG_LEAN_RAD`` removes it (0.8 mm from z = 0.12).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import ndimage as ndi

#: Minimum HSV saturation (0..1) and value (0..1) for painted objects under wrist lighting
#: (palest pink letters sit around 0.35-0.39 saturation, bare wood ~0.11, white table ~0.08).
MIN_SATURATION = 0.27
MIN_VALUE = 0.20
#: Grey tape (the board is taped to the table) looks bluish to the camera: hue 180 to 194, saturation up to 0.28 in its shaded
#: parts. In that hue range a pixel must be more saturated to count; the light-blue and blue letters are at 0.49 and above.
BLUISH_HUE_DEG = (160.0, 225.0)
MIN_SATURATION_BLUISH = 0.34
#: Two pixels belong to the same object when hue and saturation are this close to the seed colour.
HUE_TOLERANCE_DEG = 22.0
SATURATION_TOLERANCE = 0.24
#: Smallest blob (pixels) that counts as an object.
MIN_BLOB_PX = 150
#: The window on the top plane, relative to the tool axis (metres): along the finger line, and across it towards / away from the camera.
WINDOW_ALONG_M = 0.062
WINDOW_NEAR_M = 0.050
WINDOW_FAR_M = 0.045
#: The wrist camera sees objects this much too far from itself (see the module docstring).
AWAY_BIAS_M = 0.011
#: Lean (rad) of the camera's "straight below" along the finger line, towards the hand's +y axis (see the module docstring).
ALONG_LEAN_RAD = 0.0075
#: Width of a finger pad across the finger line, and where a fingertip touches down relative to half the finger gap (metres).
PAD_HALF_WIDTH_M = 0.013
TIP_INNER_M = 0.001
TIP_OUTER_M = 0.003
#: A fingertip's landing strip counts as occupied when more than this share of it is coloured.
MAX_OCCUPIED_SHARE = 0.10

_COLOUR_NAMES = (
    (15, "red"),
    (40, "orange"),
    (68, "yellow"),
    (160, "green"),
    (200, "light blue"),
    (255, "blue"),
    (290, "purple"),
    (345, "pink"),
    (361, "red"),
)


def rgb_to_hsv(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hue (degrees, 0..360), saturation (0..1) and value (0..1) of an RGB image."""
    a = np.asarray(rgb, dtype=np.float32)[..., :3] / 255.0
    mx = a.max(-1)
    mn = a.min(-1)
    d = mx - mn
    safe = np.maximum(d, 1e-6)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    h = (
        np.where(
            mx == r,
            ((g - b) / safe) % 6.0,
            np.where(mx == g, (b - r) / safe + 2.0, (r - g) / safe + 4.0),
        )
        * 60.0
    )
    h = np.where(d > 1e-6, h, 0.0)
    s = np.where(mx > 1e-6, d / np.maximum(mx, 1e-6), 0.0)
    return h, s, mx


def colour_name(hue_deg: float, saturation: float) -> str:
    """A rough name, for the planner to compare with what it sees. Pink, magenta and red shade into each other, as do light blue
    and blue: the name is a hint, not an identification."""
    if hue_deg >= 290 or hue_deg < 15:
        if saturation < 0.45:
            return "pink"
        if 300 <= hue_deg < 358:
            return "magenta"
        return "red"
    for limit, name in _COLOUR_NAMES:
        if hue_deg < limit:
            return name
    return "red"


def quat_xyzw_to_matrix(q) -> np.ndarray:
    x, y, z, w = (float(v) for v in q)
    n = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def pose7_to_matrix(pose) -> np.ndarray:
    """4 x 4 matrix of a pose [x, y, z, qx, qy, qz, qw]."""
    t = np.eye(4)
    t[:3, :3] = quat_xyzw_to_matrix(pose[3:7])
    t[:3, 3] = [float(v) for v in pose[:3]]
    return t


def _hue_diff(h: np.ndarray, h0: float) -> np.ndarray:
    d = np.abs(h - h0) % 360.0
    return np.minimum(d, 360.0 - d)


class View:
    """One wrist picture laid onto the plane of the object's top face, in coordinates relative to the true tool axis."""

    def __init__(
        self,
        rgb: np.ndarray,
        k_matrix: np.ndarray,
        t_base_camera: np.ndarray,
        tool_xyz,
        finger_angle_rad: float,
        top_z: float,
        away_bias_m: float = AWAY_BIAS_M,
        along_lean_rad: float = ALONG_LEAN_RAD,
    ) -> None:
        rgb = np.asarray(rgb)
        if rgb.ndim != 3 or rgb.shape[2] < 3:
            raise ValueError("the wrist picture is not a colour image")
        self.height, self.width = rgb.shape[:2]
        k = np.asarray(k_matrix, dtype=np.float64)
        t = np.asarray(t_base_camera, dtype=np.float64)
        self.tool = np.asarray(tool_xyz, dtype=np.float64)[:3]
        r_cam, c_cam = t[:3, :3], t[:3, 3]
        if c_cam[2] - top_z < 0.05:
            raise ValueError("the wrist camera is too low to see the object")
        self.f = np.array(
            [math.cos(finger_angle_rad), math.sin(finger_angle_rad)]
        )  # along the finger line
        self.g = np.array([-self.f[1], self.f[0]])  # across it
        s_far = (
            1.0 if float(self.g @ (self.tool[:2] - c_cam[:2])) >= 0 else -1.0
        )  # sign of 'across' that points away from the camera
        self.s_far = s_far
        # where an object that lies exactly on the tool axis is SEEN: the calibration puts it away_bias_m too far from the camera,
        # across the finger line (the camera sits beside the finger line); the along coordinate is left as measured
        self.ref = self.tool[:2] + away_bias_m * s_far * self.g
        # ... and, along the finger line, lean * height towards the hand's +y axis. The hand's x axis points from the tool axis to
        # the camera (horizontally), its z axis down, so its y axis is (b, -a) for an x axis (a, b).
        x_hand = -s_far * self.g
        self.ref = self.ref + along_lean_rad * max(
            0.0, float(self.tool[2]) - top_z
        ) * np.array([x_hand[1], -x_hand[0]])
        # the window: corners on the plane -> pixels
        corners = []
        for a in (-WINDOW_ALONG_M, WINDOW_ALONG_M):
            for b in (-WINDOW_NEAR_M * s_far, WINDOW_FAR_M * s_far):
                p = np.array([*(self.ref + a * self.f + b * self.g), top_z])
                q = r_cam.T @ (p - c_cam)
                if q[2] <= 0.02:
                    raise ValueError(
                        "the point below the gripper is behind the wrist camera"
                    )
                uvw = k @ q
                corners.append((uvw[0] / uvw[2], uvw[1] / uvw[2]))
        us, vs = zip(*corners)
        q = r_cam.T @ (np.array([*self.ref, top_z]) - c_cam)
        uvw = k @ q
        self.ref_px = (
            float(uvw[1] / uvw[2]),
            float(uvw[0] / uvw[2]),
        )  # (row, col) of the tool axis on the plane
        self.c0, self.c1 = (
            max(0, int(math.floor(min(us)))),
            min(self.width, int(math.ceil(max(us))) + 1),
        )
        self.r0, self.r1 = (
            max(0, int(math.floor(min(vs)))),
            min(self.height, int(math.ceil(max(vs))) + 1),
        )
        if (
            self.r1 - self.r0 < 20
            or self.c1 - self.c0 < 20
            or not (
                self.r0 <= self.ref_px[0] < self.r1
                and self.c0 <= self.ref_px[1] < self.c1
            )
        ):
            raise ValueError(
                "the point below the gripper is outside the wrist picture at this height"
            )
        win = ndi.uniform_filter(
            rgb[self.r0 : self.r1, self.c0 : self.c1, :3].astype(np.float32),
            size=(3, 3, 1),
        )
        self.hue, self.sat, self.val = rgb_to_hsv(win)
        bluish = (self.hue >= BLUISH_HUE_DEG[0]) & (self.hue <= BLUISH_HUE_DEG[1])
        coloured = (
            self.sat >= np.where(bluish, MIN_SATURATION_BLUISH, MIN_SATURATION)
        ) & (self.val >= MIN_VALUE)
        self.coloured = ndi.binary_opening(coloured, structure=np.ones((3, 3), bool))
        rows, cols = np.mgrid[self.r0 : self.r1, self.c0 : self.c1]
        pix = np.stack([cols.ravel(), rows.ravel(), np.ones(rows.size)], 0).astype(
            np.float64
        )
        rays = r_cam @ (np.linalg.inv(k) @ pix)
        scale = (top_z - c_cam[2]) / rays[2]
        rel = (c_cam[:2, None] + rays[:2] * scale) - self.ref[:, None]
        shape = rows.shape
        self.along = (self.f @ rel).reshape(
            shape
        )  # metres from the tool axis, along the finger line
        self.across = (self.g @ rel).reshape(
            shape
        )  # metres from the tool axis, across the finger line
        inside = (
            (np.abs(self.along) <= WINDOW_ALONG_M)
            & (self.across * s_far <= WINDOW_FAR_M)
            & (self.across * s_far >= -WINDOW_NEAR_M)
        )
        self.inside = inside
        self.coloured &= inside

    # ---- the object
    def find_object(self, max_seed_m: float = 0.03) -> dict[str, Any]:
        """The coloured object below the tool axis. Offsets are the object's centre minus the tool axis (metres).

        Several blobs can lie at the axis: a letter and, inside its hole, the print on the board below it (another shade). The
        blob whose outline ENCLOSES the axis wins, the larger one first; when none encloses it, the nearest blob."""
        if not self.coloured.any():
            return {
                "found": False,
                "reason": "no coloured object in view below the gripper",
            }
        rr, cc = np.nonzero(self.coloured)
        dist = np.hypot(self.along[rr, cc], self.across[rr, cc])
        order = np.argsort(dist)
        tried = np.zeros(self.coloured.shape, bool)
        ri = np.arange(self.coloured.shape[0])[:, None]
        ci = np.arange(self.coloured.shape[1])[None, :]
        ar = int(
            np.clip(round(self.ref_px[0]) - self.r0, 0, self.coloured.shape[0] - 1)
        )
        ac = int(
            np.clip(round(self.ref_px[1]) - self.c0, 0, self.coloured.shape[1] - 1)
        )
        candidates = []
        for index in order[:9000:30]:  # seeds going outward from the tool axis
            if dist[index] > max_seed_m or len(candidates) >= 6:
                break
            if candidates and dist[index] > candidates[0][4] + 0.012:
                break  # blobs that start more than 12 mm beyond the nearest one are other objects
            sr, sc = int(rr[index]), int(cc[index])
            if tried[sr, sc]:
                continue
            near = (np.abs(ri - sr) <= 5) & (np.abs(ci - sc) <= 5) & self.coloured
            ang = np.radians(self.hue[near])
            h0 = float(
                np.degrees(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())) % 360.0
            )
            s0 = float(np.median(self.sat[near]))
            same = (
                self.coloured
                & (_hue_diff(self.hue, h0) <= HUE_TOLERANCE_DEG)
                & (np.abs(self.sat - s0) <= SATURATION_TOLERANCE)
            )
            same = (
                ndi.binary_closing(same, structure=np.ones((3, 3), bool))
                & self.coloured
            )
            labels, _ = ndi.label(same)
            label = labels[sr, sc]
            if label == 0:
                tried[sr, sc] = True
                continue
            blob = labels == label
            tried |= blob
            if int(blob.sum()) < MIN_BLOB_PX:
                continue
            filled = ndi.binary_fill_holes(blob)
            encloses = bool(
                filled[max(0, ar - 3) : ar + 4, max(0, ac - 3) : ac + 4].any()
            )
            candidates.append(
                (filled, h0, s0, encloses, float(dist[index]), int(filled.sum()))
            )
        if not candidates:
            return {
                "found": False,
                "reason": "no coloured object within %.0f mm of the point below the gripper"
                % (1000 * max_seed_m),
            }
        enclosing = [c for c in candidates if c[3]]
        filled, h0, s0, encloses, seed_m, area = (
            max(enclosing, key=lambda c: c[5])
            if enclosing
            else min(candidates, key=lambda c: c[4])
        )
        br, bc = np.nonzero(filled)
        along, across = self.along[br, bc], self.across[br, bc]
        a_lo, a_hi = np.percentile(along, [0.7, 99.3])
        b_lo, b_hi = np.percentile(across, [0.7, 99.3])
        # is the blob cut by the border of what the camera can use? (image border, or the window's border towards the fingers).
        # A band of three pixels: cleaning the mask removes a blob's outermost pixels at the border of the picture.
        edge = np.zeros(filled.shape, bool)
        edge[:3, :] = edge[-3:, :] = edge[:, :3] = edge[:, -3:] = True
        edge |= ~ndi.binary_erosion(
            self.inside, structure=np.ones((5, 5), bool), border_value=1
        )
        return {
            "found": True,
            "offset_along_m": float(0.5 * (a_lo + a_hi)),
            "offset_across_m": float(across.mean()),
            "length_along_m": float(a_hi - a_lo),
            "width_across_m": float(b_hi - b_lo),
            "colour": colour_name(h0, s0),
            "hue_deg": h0,
            "saturation": s0,
            "area_px": area,
            "cut_px": int((filled & edge).sum()),
            "encloses_axis": encloses,
            "nearest_point_m": seed_m,
            "_blob": filled,
        }

    def offset_to_xy(self, along_m: float, across_m: float) -> np.ndarray:
        """Base-frame x, y of a point given by its offsets from the tool axis."""
        return self.tool[:2] + along_m * self.f + across_m * self.g

    # ---- where the fingertips would come down
    def landing(
        self, gap_m: float, shift_along_m: float = 0.0, shift_across_m: float = 0.0
    ) -> dict[str, Any]:
        """How much of each fingertip's landing strip is coloured (= occupied by an object), for fingers gap_m apart and the
        tool axis moved by the given shifts. Strip: across the pad width, from just inside to just outside the fingertip."""
        out: dict[str, Any] = {"gap_m": round(float(gap_m), 4)}
        free = True
        across_ok = np.abs(self.across - shift_across_m) <= PAD_HALF_WIDTH_M
        for name, sign in (("minus", -1.0), ("plus", 1.0)):
            a = (self.along - shift_along_m) * sign
            strip = (
                across_ok
                & (a >= gap_m / 2 - TIP_INNER_M)
                & (a <= gap_m / 2 + TIP_OUTER_M)
                & self.inside
            )
            n = int(strip.sum())
            share = float((self.coloured & strip).sum()) / n if n else 1.0
            out[name] = {"share": round(share, 3), "pixels": n}
            if n < 40 or share > MAX_OCCUPIED_SHARE:
                free = False
        out["free"] = free
        return out


def look_below(
    rgb,
    k_matrix,
    t_base_camera,
    tool_xyz,
    finger_angle_rad: float,
    top_z: float,
    away_bias_m: float = AWAY_BIAS_M,
) -> tuple[View | None, dict[str, Any]]:
    """View + object in one call; never raises: problems come back as {"found": False, "reason": ...}."""
    try:
        view = View(
            rgb, k_matrix, t_base_camera, tool_xyz, finger_angle_rad, top_z, away_bias_m
        )
    except ValueError as exc:
        return None, {"found": False, "reason": str(exc)}
    return view, view.find_object()
