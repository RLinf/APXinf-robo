"""Build LIBERO simulator observations for in-process and WebSocket policies.

The evaluator reads the camera and state layout from deployment metadata and
uses the policy's reported state width when available. The default axis-angle
layout uses one gripper coordinate. The standalone ``scripts/connect_libero.py``
uses both finger joints for its PI0.5-LIBERO Panda deployment.
"""

from __future__ import annotations

import math
import pathlib
from typing import Tuple

import numpy as np

__all__ = [
    "quat_to_axis_angle",
    "libero_images",
    "libero_state",
    "make_env",
    "to_apxinf_observation",
]


def quat_to_axis_angle(quat: np.ndarray) -> np.ndarray:
    quat = np.asarray(quat, dtype=np.float64).copy()
    quat[3] = np.clip(quat[3], -1.0, 1.0)
    denominator = math.sqrt(max(0.0, 1.0 - quat[3] * quat[3]))
    if math.isclose(denominator, 0.0):
        return np.zeros(3, dtype=np.float32)
    return (quat[:3] * 2.0 * math.acos(quat[3]) / denominator).astype(np.float32)


def libero_images(base: np.ndarray, wrist: np.ndarray, *, orientation="rotate-180") -> np.ndarray:
    """Orient native camera frames according to the deployment's convention."""
    if orientation == "rotate-180":
        return np.stack((base[::-1, ::-1], wrist[::-1, ::-1]))
    if orientation == "flip-vertical":
        return np.stack((base[::-1], wrist[::-1]))
    if orientation == "native":
        return np.stack((base, wrist))
    raise ValueError(f"unsupported LIBERO camera orientation {orientation!r}")


def libero_state(observation, *, layout="axis-angle", width=None):
    """Build the deployment's proprioception vector from a LIBERO observation."""
    gripper = np.asarray(observation["robot0_gripper_qpos"]).reshape(-1)
    position = observation["robot0_eef_pos"]
    quaternion = observation["robot0_eef_quat"]
    if gripper.size != 2:
        raise ValueError(f"robot0_gripper_qpos must have 2 values, got {gripper.size}")
    if layout == "named-axis-angle" and width in (None, 8):
        vector = libero_state(observation, width=8)
        return {
            **{key: vector[index:index + 1] for index, key in enumerate(
                ("x", "y", "z", "roll", "pitch", "yaw")
            )},
            "gripper": vector[6:],
        }
    if layout == "quaternion" and width in (None, 9):
        parts = (gripper, position, quaternion)
    elif layout == "axis-angle" and width in (None, 7, 8):
        fingers = 2 if width == 8 else 1
        parts = (position, quat_to_axis_angle(quaternion), gripper[:fingers])
    else:
        raise ValueError(f"unsupported LIBERO state layout {layout!r} with width {width}")
    return np.concatenate(parts).astype(np.float32, copy=False)


def make_env(task, seed: int):
    """Build the same off-screen LIBERO environment used by evaluation."""
    try:
        from libero.libero import get_libero_path
        from libero.libero.envs import OffScreenRenderEnv
    except ImportError as error:
        raise ImportError(
            "native LIBERO observations require the LIBERO and MuJoCo evaluation "
            "dependencies; install them with `pip install apxinf-robo[libero]` plus "
            "LIBERO itself, as described in README.md"
        ) from error

    bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(
        bddl_file_name=str(bddl),
        camera_heights=256,
        camera_widths=256,
    )
    env.seed(seed)
    return env


def to_apxinf_observation(
    observation,
    *,
    prompt: str,
    image_keys: Tuple[str, str],
    prompt_key: str,
    state_key: str,
) -> dict:
    """Convert one raw simulator frame using the evaluation-time convention.

    The keys are passed in rather than read from a preset because a server may
    have been started with overrides; take them from the policy's published
    ``metadata`` so what is sent matches what is served.
    """
    images = libero_images(
        observation["agentview_image"],
        observation["robot0_eye_in_hand_image"],
    )
    state = libero_state(observation)
    return {
        image_keys[0]: images[0],
        image_keys[1]: images[1],
        state_key: state,
        prompt_key: prompt,
    }
