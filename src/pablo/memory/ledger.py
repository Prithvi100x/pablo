"""The task ledger: a small dependency graph of subtasks, saved to .pablo/ledger.json."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from pablo.memory.state import ensure_state_dir


@dataclass
class LedgerTask:
    id: str
    title: str
    depends_on: list[str] = field(default_factory=list)
    status: str = "pending"  # pending | running | done | failed
    attempts: int = 0
    max_attempts: int = 3
    contract: dict[str, Any] | None = None  # {'cmd': str, 'expect_exit': int, 'trusted': bool}
    result_summary: str | None = None
    files_touched: list[str] = field(default_factory=list)
    verified: bool = False
    failure: str = ""


def validate_plan(
    tasks: list[LedgerTask], done_ids: set[str] | None = None, max_tasks: int = 8
) -> str | None:
    """None if the plan is usable; otherwise the reason it is not."""
    known_done = done_ids or set()
    if not 1 <= len(tasks) <= max_tasks:
        return f"a plan needs 1 to {max_tasks} tasks, got {len(tasks)}"
    ids = [t.id for t in tasks]
    if len(set(ids)) != len(ids) or any(not i for i in ids):
        return "task ids must be unique and not empty"
    if set(ids) & known_done:
        return "a new task reuses the id of a finished task"
    valid = set(ids) | known_done
    for task in tasks:
        if not task.title.strip():
            return f"task {task.id} has no title"
        for dep in task.depends_on:
            if dep not in valid or dep == task.id:
                return f"task {task.id} depends on unknown or itself: {dep}"
    # cycle check (Kahn)
    remaining = {t.id: {d for d in t.depends_on if d in set(ids)} for t in tasks}
    while remaining:
        free = [i for i, deps in remaining.items() if not deps]
        if not free:
            return "the plan has a dependency cycle"
        for i in free:
            del remaining[i]
        for deps in remaining.values():
            deps.difference_update(free)
    return None


class Ledger:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self.tasks: list[LedgerTask] = []

    def save(self) -> None:
        if self.path is None:
            return
        ensure_state_dir(self.path.parent)
        data = {"tasks": [asdict(t) for t in self.tasks]}
        self.path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> Ledger:
        ledger = cls(path)
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            ledger.tasks = [LedgerTask(**t) for t in data.get("tasks", [])]
        return ledger

    def get(self, task_id: str) -> LedgerTask | None:
        return next((t for t in self.tasks if t.id == task_id), None)

    def done_ids(self) -> set[str]:
        return {t.id for t in self.tasks if t.status == "done"}

    def ready(self) -> list[LedgerTask]:
        """Pending tasks whose dependencies are all done, in plan order."""
        done = self.done_ids()
        return [t for t in self.tasks if t.status == "pending" and set(t.depends_on) <= done]

    def all_done(self) -> bool:
        return bool(self.tasks) and all(t.status == "done" for t in self.tasks)

    def replace_remaining(self, new_tasks: list[LedgerTask]) -> None:
        """Keep finished tasks; swap everything else for the new plan."""
        self.tasks = [t for t in self.tasks if t.status == "done"] + new_tasks
        self.save()
