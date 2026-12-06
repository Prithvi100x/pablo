"""Workspace snapshots in a hidden shadow git repository (.pablo/shadow.git).

The user's own repository, branches and history are never touched. Files ignored by the
workspace's .gitignore (node_modules, build output, virtualenvs) are not snapshotted or restored.
Needs the git executable; without it every method quietly does nothing.
"""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path

from pablo.memory.state import ensure_state_dir
from pablo.platform.procs import ProcResult, run_argv
from pablo.safety.env import build_child_env

_REF = re.compile(r"[0-9a-f]{4,40}")


class SnapshotStore:
    def __init__(self, workspace: Path, state_dir: Path | None = None) -> None:
        self.workspace = workspace.resolve()
        self.git_dir = (state_dir or self.workspace / ".pablo") / "shadow.git"
        self.git = shutil.which("git")
        self.available = self.git is not None
        self.last_error = ""
        self._ready = False

    def _env(self) -> dict[str, str]:
        env = build_child_env()
        env.update(
            {
                "GIT_DIR": str(self.git_dir),
                "GIT_WORK_TREE": str(self.workspace),
                "GIT_CONFIG_GLOBAL": os.devnull,
                "GIT_CONFIG_NOSYSTEM": "1",
                "GIT_AUTHOR_NAME": "pablo",
                "GIT_AUTHOR_EMAIL": "pablo@localhost",
                "GIT_COMMITTER_NAME": "pablo",
                "GIT_COMMITTER_EMAIL": "pablo@localhost",
            }
        )
        return env

    def _run(self, *args: str, timeout: float = 120) -> ProcResult:
        assert self.git is not None
        argv = [
            self.git, "-c", "core.autocrlf=false", "-c", "commit.gpgsign=false",
            "-c", "core.quotepath=off", "-c", "core.fsmonitor=false", *args,
        ]  # fmt: skip
        return run_argv(argv, cwd=self.workspace, env=self._env(), timeout=timeout)

    def _ensure(self) -> bool:
        if not self.available:
            return False
        if self._ready:
            return True
        if not (self.git_dir / "HEAD").exists():
            ensure_state_dir(self.git_dir.parent)
            result = self._run("init", "-q")
            if result.exit_code != 0:
                self.last_error = result.stderr.decode("utf-8", "replace")
                return False
        info = self.git_dir / "info"
        info.mkdir(exist_ok=True)
        (info / "exclude").write_text(".pablo/\n.git/\n", encoding="utf-8")
        self._ready = True
        return True

    def take(self, label: str) -> str | None:
        """Snapshot the workspace now. Returns a short hash, or None if unavailable."""
        if not self._ensure():
            return None
        added = self._run("add", "-A")
        if added.exit_code != 0:
            self.last_error = added.stderr.decode("utf-8", "replace")
            return None
        commit = self._run("commit", "-q", "--allow-empty", "--no-verify", "-m", label[:200])
        if commit.exit_code != 0:
            self.last_error = commit.stderr.decode("utf-8", "replace")
            return None
        rev = self._run("rev-parse", "--short=10", "HEAD")
        return rev.stdout.decode().strip() or None

    def restore(self, ref: str) -> bool:
        """Make the workspace match the snapshot: files changed, deleted or created since it."""
        if not _REF.fullmatch(ref) or not self._ensure():
            return False
        reset = self._run("read-tree", "--reset", "-u", ref)
        if reset.exit_code != 0:
            self.last_error = reset.stderr.decode("utf-8", "replace")
            return False
        self._run("clean", "-fdq")  # remove new files that are not ignored
        return True

    def diff(self, ref: str) -> str:
        """Unified diff of the workspace against a snapshot."""
        if not _REF.fullmatch(ref) or not self._ensure():
            return ""
        self._run("add", "-A")
        result = self._run("diff", "--cached", "--no-color", ref)
        return result.stdout.decode("utf-8", "replace")

    def diff_stat(self, ref: str) -> str:
        """Short per-file summary of what changed since a snapshot."""
        if not _REF.fullmatch(ref) or not self._ensure():
            return ""
        self._run("add", "-A")
        return self._run("diff", "--cached", "--no-color", "--stat", ref).stdout.decode(
            "utf-8", "replace"
        )
