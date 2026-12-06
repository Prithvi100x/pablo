"""Eval tasks: a starting folder, a goal, outcome checks, and a reference solution.

Each task is one TOML file in evals/tasks/. Checks grade the OUTCOME in the folder, never the
transcript. The reference solution lets the test-suite prove every task is fair: its checks
fail on the starting files and pass after the solution.
"""

from __future__ import annotations

import re
import sys
import tomllib
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

from pablo.platform.encoding import decode_output
from pablo.platform.procs import run_argv
from pablo.safety.env import build_child_env

TIERS = ("easy", "medium", "hard")


@dataclass
class Check:
    # file_exists, file_absent, file_equals, file_contains, file_not_contains, file_regex,
    # file_count, or command
    type: str
    path: str = ""
    text: str = ""
    count: int = 0
    argv: list[str] = field(default_factory=list)
    stdout_contains: str = ""
    expect_exit: int = 0

    def label(self) -> str:
        if self.type == "command":
            return "command: " + " ".join(self.argv[1:4])
        return f"{self.type} {self.path}"


@dataclass
class EvalTask:
    id: str
    tier: str
    goal: str
    max_steps: int
    files: dict[str, str]
    checks: list[Check]
    solution: list[dict[str, str]]


def _read(workspace: Path, rel: str) -> str | None:
    path = workspace / rel
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None


def run_one_check(check: Check, workspace: Path) -> tuple[bool, str]:
    kind = check.type
    if kind == "command":
        argv = [sys.executable if a == "{python}" else a for a in check.argv]
        result = run_argv(argv, cwd=workspace, env=build_child_env(), timeout=30)
        out = decode_output(result.stdout) + decode_output(result.stderr)
        if result.exit_code != check.expect_exit:
            return False, f"exit {result.exit_code}: {out[-200:].strip()}"
        if check.stdout_contains and check.stdout_contains not in out:
            return False, f"output lacks {check.stdout_contains!r}: {out[-200:].strip()}"
        return True, "ok"
    text = _read(workspace, check.path)
    if kind == "file_exists":
        return (workspace / check.path).exists(), "missing" if text is None else "ok"
    if kind == "file_absent":
        return not (workspace / check.path).exists(), "still exists"
    if text is None:
        return False, f"{check.path} is missing or unreadable"
    if kind == "file_equals":
        return text.strip() == check.text.strip(), f"got {text.strip()[:80]!r}"
    if kind == "file_contains":
        return check.text in text, f"does not contain {check.text!r}"
    if kind == "file_not_contains":
        return check.text not in text, f"still contains {check.text!r}"
    if kind == "file_regex":
        return re.fullmatch(
            check.text, text.strip(), re.S
        ) is not None, f"got {text.strip()[:80]!r}"
    if kind == "file_count":
        found = text.count(check.text)
        return found == check.count, f"{check.text!r} appears {found} times, wanted {check.count}"
    raise ValueError(f"unknown check type: {kind}")


def run_checks(task: EvalTask, workspace: Path) -> list[tuple[Check, bool, str]]:
    return [(c, *run_one_check(c, workspace)) for c in task.checks]


def materialize(task: EvalTask, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for rel, content in task.files.items():
        path = dest / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8", newline="\n")


def apply_solution(task: EvalTask, dest: Path) -> None:
    """Apply the reference solution (used to validate the task, never given to the model)."""
    for op in task.solution:
        path = dest / op["path"]
        if op["op"] == "write":
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(op["content"], encoding="utf-8", newline="\n")
        elif op["op"] == "replace":
            path.write_text(
                path.read_text(encoding="utf-8").replace(op["old"], op["new"]),
                encoding="utf-8",
                newline="\n",
            )
        elif op["op"] == "delete":
            path.unlink()
        else:
            raise ValueError(f"unknown solution op: {op['op']}")


def parse_task(data: dict[str, Any]) -> EvalTask:
    return EvalTask(
        id=data["id"],
        tier=data["tier"],
        goal=data["goal"],
        max_steps=int(data.get("max_steps", 15)),
        files=dict(data.get("files", {})),
        checks=[Check(**c) for c in data["checks"]],
        solution=list(data["solution"]),
    )


def load_tasks(directory: Path | None = None) -> list[EvalTask]:
    """All tasks, sorted by tier then id. Reads the built-in set unless a folder is given."""
    if directory is not None:
        sources = sorted(directory.glob("*.toml"))
        texts = [p.read_text(encoding="utf-8") for p in sources]
    else:
        folder = resources.files("pablo.evals") / "tasks"
        entries = sorted(
            (e for e in folder.iterdir() if e.name.endswith(".toml")), key=lambda e: e.name
        )
        texts = [e.read_text(encoding="utf-8") for e in entries]
    tasks = [parse_task(tomllib.loads(t)) for t in texts]
    return sorted(tasks, key=lambda t: (TIERS.index(t.tier), t.id))
