"""read_file and list_dir."""

from __future__ import annotations

import difflib
from pathlib import Path

import pathspec
from pydantic import BaseModel, Field

from pablo.errors import ErrorCode
from pablo.platform.encoding import read_text_file
from pablo.tools.base import Tool, ToolContext, ToolResult

PAGE_LINES = 150
MAX_LINE_CHARS = 500
LIST_LIMIT = 200
ALWAYS_IGNORED = {".git", ".pablo", "__pycache__"}


def not_found(path: Path, ctx: ToolContext) -> ToolResult:
    parent = path.parent
    while not parent.exists() and parent != parent.parent:
        parent = parent.parent
    names = sorted(p.name for p in parent.iterdir()) if parent.is_dir() else []
    close = difflib.get_close_matches(path.name, names, n=3)
    shown = ctx.jail.relative(path)
    if close:
        guess = ", ".join(ctx.jail.relative(parent / c) for c in close)
        hint = f"Did you mean: {guess}?"
    else:
        hint = f"Use list_dir on '{ctx.jail.relative(parent)}' to see what exists."
    return ToolResult(False, f"'{shown}' does not exist", ErrorCode.NOT_FOUND, hint)


class ReadFileArgs(BaseModel):
    path: str
    start: int = Field(1, ge=1)
    end: int | None = Field(None, ge=1)


class ReadFile(Tool[ReadFileArgs]):
    name = "read_file"
    description = "Read a text file with line numbers. Returns at most 150 lines per call."
    risk = "read"
    args_model = ReadFileArgs

    async def run(self, args: ReadFileArgs, ctx: ToolContext) -> ToolResult:
        path = ctx.jail.check(args.path)
        if not path.is_file():
            return not_found(path, ctx)
        try:
            tf = read_text_file(path)
        except ValueError as exc:
            return ToolResult(
                False,
                f"cannot read '{args.path}': {exc}",
                ErrorCode.TOOL_FAILED,
                "Binary or non-UTF-8 file. Use run_command with a suitable tool instead.",
            )
        ctx.read_hashes[path] = tf.sha256
        lines = tf.text.split("\n")
        if lines and lines[-1] == "":
            lines.pop()
        total = len(lines)
        if total == 0:
            return ToolResult(True, f"{ctx.jail.relative(path)} is empty")
        if args.end is not None and args.end < args.start:
            return ToolResult(
                False,
                f"end={args.end} is before start={args.start}",
                ErrorCode.BAD_ARGS,
                "Use end >= start, or omit end to read one page.",
            )
        if args.start > total:
            return ToolResult(
                False,
                f"start={args.start} is past the end of the file",
                ErrorCode.TOOL_FAILED,
                f"The file has {total} lines.",
            )
        last = min(args.end or total, args.start + PAGE_LINES - 1, total)
        body = []
        for number in range(args.start, last + 1):
            line = lines[number - 1]
            if len(line) > MAX_LINE_CHARS:
                line = line[:MAX_LINE_CHARS] + " [line truncated]"
            body.append(f"{number:>5}\t{line}")
        footer = f"[lines {args.start}-{last} of {total}] "
        footer += f"Use start={last + 1} to continue." if last < total else "End of file."
        return ToolResult(True, "\n".join(body) + "\n" + footer, truncated=last < total)


class ListDirArgs(BaseModel):
    path: str = "."


class ListDir(Tool[ListDirArgs]):
    name = "list_dir"
    description = "List files and folders in a directory. Respects .gitignore."
    risk = "read"
    args_model = ListDirArgs

    async def run(self, args: ListDirArgs, ctx: ToolContext) -> ToolResult:
        path = ctx.jail.check(args.path)
        if not path.is_dir():
            return not_found(path, ctx)
        spec = pathspec.GitIgnoreSpec.from_lines([])
        gitignore = ctx.workspace / ".gitignore"
        if gitignore.is_file():
            spec = pathspec.GitIgnoreSpec.from_lines(
                gitignore.read_text(encoding="utf-8", errors="replace").splitlines()
            )
        entries: list[str] = []
        for child in sorted(path.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
            if child.name in ALWAYS_IGNORED:
                continue
            rel = (
                ctx.jail.relative(child.resolve())
                if child.is_symlink()
                else ctx.jail.relative(child)
            )
            if spec.match_file(rel + "/" if child.is_dir() else rel):
                continue
            entries.append(child.name + "/" if child.is_dir() else child.name)
        shown = entries[:LIST_LIMIT]
        footer = (
            f"[{len(shown)} of {len(entries)} entries shown]" if len(entries) > LIST_LIMIT else ""
        )
        text = "\n".join(shown) if shown else "(empty)"
        return ToolResult(True, f"{text}\n{footer}".strip(), truncated=len(entries) > LIST_LIMIT)
