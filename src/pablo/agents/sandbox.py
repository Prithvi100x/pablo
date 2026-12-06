"""Sandboxes: a throwaway copy of the workspace where one engine attempts one subtask.

Two harnesses (Pablo's own loop and Claude Code) can then work on the same subtask at the same
time without touching each other's files or the person's workspace. When an attempt is chosen,
its changes are applied back file by file, and every file goes through the same
`PermissionEngine` (and approval prompt, with a diff) as an ordinary `write_file`.

A change is refused as a conflict when the real file changed after the copy was taken, for example
by another subtask running in parallel. Then nothing of that result is applied, and the
orchestrator redoes the subtask on a fresh copy.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pablo.platform.encoding import atomic_write_bytes, sha256_bytes
from pablo.runtime.loop import ApprovalRequest, Approver
from pablo.safety.pathjail import JailError
from pablo.safety.permissions import PermissionEngine
from pablo.tools.base import ToolContext
from pablo.tools.edit import WriteFile, WriteFileArgs, diff_text

# Never copied: Pablo's own state, version control and bulky generated folders.
SKIP_DIRS = frozenset(
    {".pablo", ".git", ".hg", ".svn", "node_modules", ".venv", "venv", "__pycache__",
     ".mypy_cache", ".pytest_cache", ".ruff_cache", ".tox", "dist", "build", ".next"}
)  # fmt: skip
MAX_FILE_BYTES = 2_000_000
MAX_FILES = 5000


@dataclass
class Change:
    path: str  # relative, with forward slashes
    kind: Literal["added", "modified", "deleted"]
    content: bytes | None  # None for deletions


@dataclass
class ApplyResult:
    applied: list[str] = field(default_factory=list)
    refused: list[str] = field(default_factory=list)
    conflicts: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.refused and not self.conflicts


def _walk(root: Path, too_big: set[str] | None = None) -> dict[str, Path]:
    """Relative path -> file, skipping SKIP_DIRS, links and large files (named in `too_big`)."""
    found: dict[str, Path] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for name in sorted(filenames):
            path = Path(dirpath) / name
            if path.is_symlink() or not path.is_file():
                continue
            try:
                if path.stat().st_size > MAX_FILE_BYTES:
                    if too_big is not None:
                        too_big.add(path.relative_to(root).as_posix())
                    continue
            except OSError:
                continue
            found[path.relative_to(root).as_posix()] = path
            if len(found) >= MAX_FILES:
                return found
    return found


def _hash(path: Path) -> str | None:
    try:
        return sha256_bytes(path.read_bytes())
    except OSError:
        return None


class Sandbox:
    """A copy of the workspace. Use `create`, then `changes`, `apply_to`, `cleanup`."""

    def __init__(
        self, source: Path, root: Path, baseline: dict[str, str], too_big: set[str] | None = None
    ) -> None:
        self.source = source
        self.root = root
        self.baseline = baseline  # relative path -> sha256 at copy time (of the source)
        self.too_big = too_big or set()  # files that existed but were too large to copy
        self.ctx = ToolContext.create(root)

    @classmethod
    def create(cls, source: Path, label: str = "attempt") -> Sandbox:
        safe = "".join(c if c.isalnum() else "-" for c in label)[:40]
        root = Path(tempfile.mkdtemp(prefix=f"pablo-{safe}-"))
        baseline: dict[str, str] = {}
        too_big: set[str] = set()
        for rel, path in _walk(source, too_big).items():
            target = root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                data = path.read_bytes()
            except OSError:
                continue
            target.write_bytes(data)
            baseline[rel] = sha256_bytes(data)
        return cls(source.resolve(), root.resolve(), baseline, too_big)

    def changes(self) -> list[Change]:
        now = _walk(self.root)
        result: list[Change] = []
        for rel, path in now.items():
            data = path.read_bytes()
            before = self.baseline.get(rel)
            if before is None:
                result.append(Change(rel, "added", data))
            elif before != sha256_bytes(data):
                result.append(Change(rel, "modified", data))
        for rel in self.baseline:
            if rel not in now:
                result.append(Change(rel, "deleted", None))
        return sorted(result, key=lambda c: c.path)

    def cleanup(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    async def apply_to(
        self,
        ctx: ToolContext,
        permissions: PermissionEngine,
        approver: Approver | None,
        changes: list[Change] | None = None,
        *,
        why: str = "",
    ) -> ApplyResult:
        """Copy the chosen changes into the real workspace, each one checked and approved."""
        result = ApplyResult()
        tool = WriteFile()
        todo: list[tuple[Change, Path]] = []
        for change in self.changes() if changes is None else changes:
            try:
                real = ctx.jail.check(change.path)
            except JailError:
                result.refused.append(change.path)
                continue
            current = _hash(real) if real.exists() else None
            if current != self.baseline.get(change.path):
                result.conflicts.append(change.path)
            todo.append((change, real))
        if result.conflicts:  # all or nothing: half a result on top of newer files is worse
            return result
        for change, real in todo:
            text = (change.content or b"").decode("utf-8", errors="replace")
            decision = permissions.check(tool, WriteFileArgs(path=change.path, content=text))
            if decision.kind == "deny":
                result.refused.append(change.path)
                continue
            if decision.kind == "ask":
                if approver is None:
                    result.refused.append(change.path)
                    continue
                choice = await approver(
                    ApprovalRequest(
                        "write_file",
                        f"{change.kind} {change.path}",
                        self._preview(change, real),
                        why or "a sandboxed attempt changed this file",
                        "write",
                        False,
                    )
                )
                if choice not in ("yes", "always"):
                    result.refused.append(change.path)
                    continue
            await asyncio.to_thread(self._write, change, real)
            ctx.read_hashes.pop(real, None)  # the file changed under any earlier read
            result.applied.append(change.path)
        return result

    @staticmethod
    def _preview(change: Change, real: Path) -> str:
        if change.kind == "deleted":
            return f"delete {change.path}"
        new = (change.content or b"").decode("utf-8", errors="replace")
        if change.kind == "added":
            return f"new file {change.path}\n" + "\n".join(f"+{x}" for x in new.split("\n")[:25])
        try:
            old = real.read_text(encoding="utf-8", errors="replace")
        except OSError:
            old = ""
        return diff_text(change.path, old, new)

    @staticmethod
    def _write(change: Change, real: Path) -> None:
        if change.kind == "deleted":
            real.unlink(missing_ok=True)
            return
        real.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_bytes(real, change.content or b"")


def restore_files(start: Sandbox, ctx: ToolContext, paths: list[str]) -> list[str]:
    """Put each of `paths` in the real workspace back as it was in `start` (a pristine copy that
    nothing ran in): rewrite changed files, recreate deleted ones, remove files that did not
    exist. Only the files named are touched, and never one that was not copied (Pablo's state,
    version control, bulky folders, very large files). Returns the files put back."""
    restored: list[str] = []
    for rel in paths:
        if rel in start.too_big or any(part in SKIP_DIRS for part in Path(rel).parts):
            continue
        try:
            real = ctx.jail.check(rel)
        except JailError:
            continue
        want = start.baseline.get(rel)
        current = _hash(real) if real.exists() else None
        if current == want:
            continue
        try:
            if want is None:
                real.unlink(missing_ok=True)
            else:
                real.parent.mkdir(parents=True, exist_ok=True)
                atomic_write_bytes(real, (start.root / rel).read_bytes())
        except OSError:
            continue
        ctx.read_hashes.pop(real, None)
        restored.append(rel)
    return restored
