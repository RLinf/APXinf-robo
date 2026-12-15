"""Planner-side client of our FR3 backend: the upstream Franka client plus the probe call and a compact state."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from robots.franka.env_client import FrankaEnvClient


def finger_line_angle(quat_xyzw: list[float]) -> float:
    """Angle (rad, in (-pi/2, pi/2]) between the base +x axis and the line along which the fingers close.

    The Franka Hand's fingers move along the y axis of the end-effector frame.
    """
    x, y, z, w = (float(v) for v in quat_xyzw)
    # second column of the rotation matrix = the hand's y axis expressed in the base frame
    yx = 2.0 * (x * y - z * w)
    yy = 1.0 - 2.0 * (x * x + z * z)
    angle = math.atan2(yy, yx)
    if angle > math.pi / 2:
        angle -= math.pi
    elif angle <= -math.pi / 2:
        angle += math.pi
    return angle


class Fr3EnvClient(FrankaEnvClient):
    """Remote client for fr3_env_server.py."""

    _TIMEOUT_S = {**FrankaEnvClient._TIMEOUT_S, "env.lower_until_contact": 120.0}

    @property
    def limits(self) -> dict[str, Any]:
        return dict((self.meta or {}).get("limits") or {})

    @property
    def dry_run(self) -> bool:
        return bool((self.meta or {}).get("dry_run"))

    def get_robot_state(self) -> dict[str, Any]:
        """State for the planner: the tool point first, the raw pose kept for the perception tools.

        ``robot0_eef_pos`` is the name the planner's routing rule reads to detect a stalled arm.
        """
        full = super().get_robot_state()
        raw = dict(full.get("raw_base_state") or {})
        pose = [float(v) for v in raw.get("tcp_pose") or []]
        if len(pose) != 7:
            raise RuntimeError("the backend returned no tool pose")
        return {
            "robot0_eef_pos": [round(v, 4) for v in pose[:3]],
            "yaw_from_home_rad": raw.get("yaw_from_home_rad"),
            "finger_line_angle_rad": round(finger_line_angle(pose[3:]), 3),
            "gripper_open": raw.get("gripper_open"),
            "gripper_width_m": raw.get("gripper_position"),
            "holding_object": raw.get("gripper_holding_object"),
            "has_errors": raw.get("has_errors"),
            "raw_base_state": {"tcp_pose": [round(v, 5) for v in pose]},
        }

    def tool_xyz(self) -> np.ndarray:
        return np.asarray(self.get_robot_state()["robot0_eef_pos"], dtype=float)

    def set_gripper_width(self, width_m: float) -> dict[str, Any]:
        """Fingers to a given distance without grasping (backend command env.set_gripper_width)."""
        return self._client.call(
            "env.set_gripper_width", kwargs={"width_m": float(width_m)}, timeout_s=30.0
        )

    def lower_until_contact(self, max_descent_m: float) -> dict[str, Any]:
        return self._client.call(
            "env.lower_until_contact",
            kwargs={"max_descent_m": float(max_descent_m)},
            timeout_s=self._TIMEOUT_S["env.lower_until_contact"],
        )
