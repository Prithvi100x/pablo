"""Decide whether a tool call runs now, needs approval, or is refused."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Literal

from pablo.safety.commands import analyze
from pablo.safety.pathjail import PathJail
from pablo.tools.base import Tool


class Mode(StrEnum):
    PLAN = "plan"  # read-only: reads and read-only commands only
    ASK = "ask"  # default: reads auto, writes and other commands need approval
    AUTO_EDIT = "auto-edit"  # file edits auto, other commands still need approval


@dataclass
class Decision:
    kind: Literal["allow", "ask", "deny"]
    reason: str = ""
    summary: str = ""
    always_key: str | None = None
    read_only: bool = False  # an allowed command that cannot change anything


class PermissionEngine:
    def __init__(self, mode: Mode, jail: PathJail, shell_name: str) -> None:
        self.mode = mode
        self.jail = jail
        self.shell_name = shell_name
        self._always: set[str] = set()

    def always_allow(self, key: str) -> None:
        self._always.add(key)

    def derive(self, mode: Mode, jail: PathJail) -> PermissionEngine:
        """A new engine for another folder (a sandbox copy) that keeps the 'always' answers."""
        other = PermissionEngine(mode, jail, self.shell_name)
        other._always = set(self._always)
        return other

    def check(self, tool: Tool[Any], args: Any) -> Decision:
        summary = f"{tool.name}"
        if tool.name == "run_command":
            return self._check_command(args.command)
        path = getattr(args, "path", None)
        if path:
            summary = f"{tool.name} {path}"
        risk = tool.risk
        if risk == "read":
            return Decision("allow", read_only=True)
        if risk == "write":
            if self.mode == Mode.PLAN:
                return Decision(
                    "deny",
                    "plan mode is read-only, so files cannot be changed",
                    summary,
                )
            if self.mode == Mode.AUTO_EDIT:
                return Decision("allow")
            return Decision("ask", "this changes a file", summary)
        if self.mode == Mode.PLAN:
            return Decision("deny", "plan mode does not allow this action", summary)
        key = tool.always_key(args)
        if key and key in self._always:
            return Decision("allow")
        url = getattr(args, "url", None)
        if url:
            summary = f"{tool.name} {url}"
        return Decision("ask", f"{risk} action", summary, key)

    def _check_command(self, command: str) -> Decision:
        summary = f"run: {command}"
        info = analyze(command, self.shell_name, self.jail)
        if info.hard_deny:
            return Decision("deny", info.hard_deny, summary)
        if info.read_only:
            return Decision("allow", read_only=True)
        if self.mode == Mode.PLAN:
            return Decision(
                "deny",
                f"plan mode only allows read-only commands ({info.unsafe_reason})",
                summary,
            )
        key = info.always_key()
        if key and key in self._always:
            return Decision("allow")
        return Decision("ask", info.unsafe_reason or "not read-only", summary, key)
