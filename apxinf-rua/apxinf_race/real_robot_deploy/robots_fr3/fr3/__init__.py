"""Franka FR3 on Jetson Thor robot extension package for RPent.

One Franka FR3 with a Franka Hand and two RealSense cameras, driven by our own backend (fr3_env_server.py).
No VLA: the planner works with bounded, force-guarded primitives only. The package lives outside the planner
tree; fr3_main.py adds its folder to the planner's ``robots`` package path, so ``--robot fr3`` resolves here
and no planner file changes.

Tool names follow the planner's LIBERO vocabulary (``move_to``, ``rotate_wrist``) and the state carries
``robot0_eef_pos``, so the routing rule's stall trigger sees the motions exactly as it does in simulation.
"""

from robots.fr3.robot_spec import get_robot_spec, get_toolkit

__all__ = ["get_robot_spec", "get_toolkit"]
