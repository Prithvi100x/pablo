"""Tool base class, result type, context and registry."""

from __future__ import annotations

import difflib
import json
from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Generic, Literal, TypeVar

from pydantic import BaseModel, ValidationError

from pablo.errors import ErrorCode
from pablo.memory.notes import NotesStore
from pablo.platform.shells import ShellSpec, default_shell
from pablo.safety.env import build_child_env
from pablo.safety.pathjail import JailError, PathJail

Risk = Literal["read", "write", "exec", "network"]
A = TypeVar("A", bound=BaseModel)


@dataclass
class ToolResult:
    ok: bool
    output: str
    error_code: ErrorCode | None = None
    hint: str | None = None
    truncated: bool = False

    def render(self) -> str:
        """Text the model sees."""
        if self.ok:
            return self.output
        code = self.error_code.value if self.error_code else "ERROR"
        text = f"ERROR {code}: {self.output}"
        return f"{text}\nHINT: {self.hint}" if self.hint else text


@dataclass
class ToolContext:
    workspace: Path
    jail: PathJail
    env: dict[str, str]
    shell: ShellSpec
    read_hashes: dict[Path, str] = field(default_factory=dict)
    max_output_chars: int = 6000
    spill_dir: Path | None = None
    notes: NotesStore | None = None

    @classmethod
    def create(cls, workspace: Path, **overrides: Any) -> ToolContext:
        jail = PathJail(workspace)
        return cls(
            workspace=jail.root,
            jail=jail,
            env=build_child_env(),
            shell=default_shell(),
            spill_dir=jail.root / ".pablo" / "outputs",
            notes=NotesStore(jail.root / ".pablo"),
            **overrides,
        )


class Tool(ABC, Generic[A]):
    name: ClassVar[str]
    description: ClassVar[str]  # one line, at most 20 words
    risk: ClassVar[Risk]
    args_model: type[A]

    @abstractmethod
    async def run(self, args: A, ctx: ToolContext) -> ToolResult: ...

    def precheck(self, args: A, ctx: ToolContext) -> ToolResult | None:
        """Return an error result if the call would fail anyway (checked before asking approval)."""
        return None

    def always_key(self, args: A) -> str | None:
        """Key for an "always allow" answer (for example one web site); None: ask every time."""
        return None

    def preview(self, args: A, ctx: ToolContext) -> str:
        """Text shown to the user when approval is requested (a diff, a command...)."""
        return ""

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.args_model.model_json_schema(),
            },
        }


def describe_args(model: type[BaseModel]) -> str:
    schema = model.model_json_schema()
    required = set(schema.get("required", []))
    parts = []
    for name, spec in schema.get("properties", {}).items():
        kind = spec.get("type", "any")
        parts.append(f"{name} ({kind}{', required' if name in required else ''})")
    return ", ".join(parts)


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool[Any]] = {}

    def register(self, tool: Tool[Any]) -> None:
        if tool.name in self._tools:
            raise ValueError(f"tool already registered: {tool.name}")
        self._tools[tool.name] = tool

    def names(self) -> list[str]:
        return sorted(self._tools)

    def get(self, name: str) -> Tool[Any] | None:
        return self._tools.get(name)

    def schemas(self, only: Iterable[str] | None = None) -> list[dict[str, Any]]:
        wanted = set(only) if only is not None else None
        return [t.schema() for n, t in sorted(self._tools.items()) if wanted is None or n in wanted]

    async def run(self, name: str, raw_args: dict[str, Any] | str, ctx: ToolContext) -> ToolResult:
        tool = self._tools.get(name)
        if tool is None:
            close = difflib.get_close_matches(name, self.names(), n=1)
            hint = f"Did you mean '{close[0]}'? " if close else ""
            return ToolResult(
                False,
                f"unknown tool '{name}'",
                ErrorCode.UNKNOWN_TOOL,
                f"{hint}Available tools: {', '.join(self.names())}",
            )
        if isinstance(raw_args, str):
            try:
                parsed = json.loads(raw_args or "{}")
            except json.JSONDecodeError as exc:
                return ToolResult(
                    False,
                    f"arguments are not valid JSON ({exc.msg})",
                    ErrorCode.BAD_ARGS,
                    f"Expected: {describe_args(tool.args_model)}",
                )
            raw_args = parsed if isinstance(parsed, dict) else {}
        try:
            args = tool.args_model.model_validate(raw_args)
        except ValidationError as exc:
            problems = "; ".join(
                f"{'.'.join(str(p) for p in e['loc']) or 'arguments'}: {e['msg']}"
                for e in exc.errors()
            )
            return ToolResult(
                False,
                problems,
                ErrorCode.BAD_ARGS,
                f"Expected: {describe_args(tool.args_model)}",
            )
        try:
            return await tool.run(args, ctx)
        except JailError as exc:
            return ToolResult(False, str(exc), exc.code, exc.hint)
        except Exception as exc:  # tools never raise into the loop
            return ToolResult(
                False,
                f"{type(exc).__name__}: {exc}",
                ErrorCode.TOOL_FAILED,
                "The tool crashed. Try different arguments or another approach.",
            )
