"""Tasks for the FR3 rig, read from a YAML file so that tasks can be added without code changes.

File: $FR3_TASKS_FILE, else tasks.yaml next to this module. Format:

    scene_notes: [ "...", ... ]            # facts about the rig shown to the planner in every task
    tasks:
      0:
        name: rig_check
        instruction: "..."                 # what the planner is asked to do
        success_criteria: "..."            # what must be visible at the end (also what the operator judges)
        constraints: [ "...", ... ]        # optional, shown to the planner
        objects: [ "...", ... ]            # optional object facts (sizes), shown to the planner
        setup: "..."                       # optional, for the OPERATOR only (how to lay out the scene; Chinese; never shown to the planner)
        operator_zh: "..."                 # optional, for the OPERATOR only: what the arm will do and when to judge success (Chinese)

Task texts may contain the placeholders {WORD} {LETTERS} {N} {SLOTS} {PITCH_CM} of the spelling task; they are filled from
FR3_WORD (see word_task.py). Texts without placeholders are used as written.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from robots.fr3 import word_task


@dataclass(frozen=True)
class Fr3Task:
    """One real-robot task presented to the planner."""

    name: str
    instruction: str
    success_criteria: str
    constraints: tuple[str, ...] = ()
    objects: tuple[str, ...] = ()
    setup: str = ""


def tasks_file() -> Path:
    return Path(
        os.environ.get("FR3_TASKS_FILE") or Path(__file__).with_name("tasks.yaml")
    ).expanduser()


def _load() -> tuple[dict[int, Fr3Task], tuple[str, ...]]:
    path = tasks_file()
    data: dict[str, Any] = yaml.safe_load(path.read_text()) or {}
    raw = data.get("tasks") or {}
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"{path}: no tasks defined")
    tasks: dict[int, Fr3Task] = {}
    for key, item in raw.items():
        if not isinstance(item, dict):
            raise ValueError(f"{path}: task {key!r} must be a mapping")
        missing = [
            k
            for k in ("name", "instruction", "success_criteria")
            if not str(item.get(k) or "").strip()
        ]
        if missing:
            raise ValueError(f"{path}: task {key!r} is missing {missing}")
        unknown = set(item) - {
            "name",
            "instruction",
            "success_criteria",
            "constraints",
            "objects",
            "setup",
            "operator_zh",
        }
        if unknown:
            raise ValueError(f"{path}: task {key!r} has unknown keys {sorted(unknown)}")
        tasks[int(key)] = Fr3Task(
            name=str(item["name"]).strip(),
            instruction=word_task.fill(" ".join(str(item["instruction"]).split())),
            success_criteria=word_task.fill(
                " ".join(str(item["success_criteria"]).split())
            ),
            constraints=tuple(
                word_task.fill(" ".join(str(c).split()))
                for c in item.get("constraints") or ()
            ),
            objects=tuple(
                word_task.fill(" ".join(str(c).split()))
                for c in item.get("objects") or ()
            ),
            setup=word_task.fill(" ".join(str(item.get("setup") or "").split())),
        )
    notes = tuple(" ".join(str(n).split()) for n in data.get("scene_notes") or ())
    return tasks, notes


FR3_TASKS, SCENE_NOTES = _load()


def get_fr3_task(task_id: int) -> Fr3Task:
    """Return a task by numeric ID with a clear error for unknown IDs."""
    try:
        return FR3_TASKS[int(task_id)]
    except (KeyError, ValueError, TypeError) as exc:
        raise ValueError(
            f"unknown FR3 task {task_id!r}; choices are {sorted(FR3_TASKS)}"
        ) from exc
