"""FR3-on-the-Thor robot extension: RobotSpec factory, toolkit factory and runtime hook.

The backend (fr3_env_server.py) is always external: ``--env-endpoint`` is required and nothing is spawned here.
"""

from __future__ import annotations

import argparse
import tempfile
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any

import yaml
from robots.fr3 import prompts
from robots.fr3 import tools as fr3_tools
from robots.fr3.tasks import FR3_TASKS, SCENE_NOTES, get_fr3_task
from robots.franka.runtime_config import (
    set_robot_config_path,
    validate_calibration_sources,
)
from rpent.dashboard.events import DashboardEventSink
from rpent.dashboard.spec import DashboardSpec
from rpent.memory import MemoryManager
from rpent.robots.prompt_bundle import PromptBundle
from rpent.robots.robot_spec import RobotSpec, RunConfig
from rpent.robots.runtime import try_spawn_server, try_wait_server
from rpent.utils.config import get_repo_root
from rpent.utils.daemon import ProcessDaemon
from rpent.utils.rpc import make_rpc_client

FR3_DASHBOARD_SPEC: DashboardSpec = {
    "task": {
        "command": "/rpent-task",
        "usage": "/rpent-task <task_id>",
        "fields": (
            {
                "name": "task_id",
                "kind": "integer",
                "minimum": 0,
                "suggestions": tuple(sorted(FR3_TASKS))[:4],
            },
        ),
        "display": "FR3 task {task_id}",
        "output_slug": "fr3_t{task_id}",
    },
    "runtime_components": ({"name": "env", "label": "FR3", "scope": "unique"},),
    "primitives": (
        "move_to",
        "rotate_wrist",
        "lower_until_contact",
        "open_gripper",
        "close_gripper",
    ),
}


def get_robot_spec() -> RobotSpec:
    """Return the FR3 identity, prompts, runtime hooks and dashboard spec."""
    return RobotSpec(
        name="fr3",
        prompts=PromptBundle(system=prompts.system_prompt, user=prompts.user_prompt),
        add_cli_args=_add_cli_args,
        parse_config=_parse_config,
        init_runtime=_init_runtime,
        dashboard=FR3_DASHBOARD_SPEC,
        is_real_robot=True,
        supports_exploration=False,
    )


def get_toolkit(
    *,
    runtime_kwargs: dict[str, Any],
    dashboard_events: DashboardEventSink,
    config: RunConfig,
):
    """Return the FR3 toolkit."""
    from robots.fr3.toolkit import Fr3Toolkit

    memory = MemoryManager(root=config.prompt_vars["memory_dir"])
    return Fr3Toolkit(
        runtime_kwargs=runtime_kwargs, dashboard_events=dashboard_events, memory=memory
    )


def _add_cli_args(parser: argparse.ArgumentParser, use_dashboard: bool) -> None:
    parser.add_argument(
        "--task-id",
        type=int,
        default=None if use_dashboard else 0,
        choices=sorted(FR3_TASKS),
    )
    parser.add_argument("--env-endpoint", default=None)
    parser.add_argument("--robot-config", default=None)


def _numbered(items: tuple[str, ...]) -> str:
    return "\n".join(f"{index}. {item}" for index, item in enumerate(items, 1))


def _backend_limits(endpoint: str) -> dict[str, Any]:
    """Read the motion limits from the live backend, so the prompt can never disagree with what is enforced."""
    try:
        meta = make_rpc_client(endpoint).call("env.get_env_meta", timeout_s=10.0)
    except Exception as exc:
        raise ValueError(
            f"the FR3 backend does not answer at {endpoint}: {exc}"
        ) from exc
    limits = (meta or {}).get("limits") or {}
    if "workspace_tool_m" not in limits:
        raise ValueError(
            f"the backend at {endpoint} reports no workspace limits; is it fr3_env_server.py?"
        )
    return limits


def _resolve_robot_config_path(raw_path: str | Path | None) -> str | Path | None:
    """Resolve relative perception.calibration YAML entries against the robot config file's directory."""
    if not raw_path:
        return raw_path
    cfg_path = Path(raw_path).expanduser().resolve()
    if not cfg_path.is_file():
        return raw_path
    data = yaml.safe_load(cfg_path.read_text(errors="replace"))
    if not isinstance(data, dict):
        return cfg_path
    calib = (data.get("perception") or {}).get("calibration")
    if not isinstance(calib, dict):
        return cfg_path
    changed = False
    resolved_calib: dict[str, str] = {}
    for key, val in calib.items():
        if isinstance(val, (str, Path)):
            p = Path(val).expanduser()
            if not p.is_absolute():
                p = (cfg_path.parent / p).resolve()
                changed = True
            resolved_calib[str(key)] = str(p)
    if not changed:
        return cfg_path
    data = dict(data)
    data["perception"] = {
        **(data.get("perception") or {}),
        "calibration": resolved_calib,
    }
    tmp = tempfile.NamedTemporaryFile(
        mode="w", prefix="fr3_cfg_", suffix=".yaml", delete=False
    )
    yaml.safe_dump(data, tmp)
    tmp.close()
    return tmp.name


def _parse_config(args: argparse.Namespace) -> RunConfig:
    set_robot_config_path(_resolve_robot_config_path(args.robot_config))
    # Fail before the planner starts when the camera calibration files are missing.
    validate_calibration_sources()
    if args.task_id is None:
        raise ValueError("--task-id is required")
    if not args.env_endpoint:
        raise ValueError(
            "--env-endpoint is required: the FR3 backend is started separately (services.sh)"
        )
    task = get_fr3_task(args.task_id)
    limits = _backend_limits(args.env_endpoint)
    box = limits["workspace_tool_m"]
    yaw_lo, yaw_hi = limits.get("yaw_range_rad") or (-1.7, 1.7)
    timestamp = datetime.now().strftime("%Y%m%d-%H:%M:%S")
    output_dir = Path(
        args.output_dir or get_repo_root() / "logs" / f"{timestamp}_fr3_t{args.task_id}"
    )
    memory_dir = (
        Path(
            getattr(args, "memory_dir", None)
            or Path(__file__).resolve().parents[2] / "memory_fr3"
        )
        .expanduser()
        .resolve()
    )
    if not (memory_dir / "MEMORY.md").is_file():
        raise ValueError(f"no MEMORY.md in the memory folder {memory_dir}")
    return RunConfig(
        recipe_tag=f"fr3_t{args.task_id}",
        output_dir=output_dir,
        prompt_vars={
            "task_name": task.name,
            "instruction": task.instruction,
            "success_criteria": task.success_criteria,
            "constraints": _numbered(task.constraints),
            "objects": "\n".join(f"- {item}" for item in task.objects),
            "scene_notes": "\n".join(f"- {item}" for item in SCENE_NOTES),
            "memory_dir": str(memory_dir),
            "x_min": box["x"][0],
            "x_max": box["x"][1],
            "y_min": box["y"][0],
            "y_max": box["y"][1],
            "z_min": box["z"][0],
            "z_max": box["z"][1],
            "max_move_to_m": fr3_tools.MAX_MOVE_TO_M,
            "yaw_min": yaw_lo,
            "yaw_max": yaw_hi,
        },
        task_desc={"task_id": args.task_id, "task_name": task.name},
    )


def _init_runtime(
    args: argparse.Namespace,
    output_dir: Path,
    dashboard_events: DashboardEventSink,
    components: set[str] | None,
) -> tuple[list[ProcessDaemon], dict[str, Any]]:
    """Attach to the external FR3 backend. Nothing is spawned and nothing is owned."""
    from robots.fr3.env_client import Fr3EnvClient

    del output_dir
    if components is not None and components - {"env"}:
        raise ValueError(
            f"unknown FR3 runtime components: {sorted(components - {'env'})}"
        )
    owned: dict[str, ProcessDaemon] = {}
    daemon, rpc = try_spawn_server(
        owned,
        dashboard_events,
        "env",
        lambda: (None, make_rpc_client(args.env_endpoint)),
    )

    def connect(client) -> dict[str, Any]:
        return {
            "env": Fr3EnvClient(client),
            "task_description": get_fr3_task(args.task_id).instruction,
            "model": None,
        }

    runtime_kwargs = try_wait_server(
        owned, dashboard_events, "env", rpc, daemon, 60.0, post_fn=partial(connect, rpc)
    )
    return list(owned.values()), dict(runtime_kwargs)
