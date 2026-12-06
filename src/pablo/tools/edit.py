"""write_file (new files only) and edit_file (exact-once replacement with diff)."""

from __future__ import annotations

import difflib
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel

from pablo.errors import ErrorCode
from pablo.platform.encoding import (
    TextFile,
    atomic_write_bytes,
    encode_text,
    read_text_file,
    sha256_bytes,
)
from pablo.safety.pathjail import JailError
from pablo.tools.base import Tool, ToolContext, ToolResult
from pablo.tools.files import not_found

DIFF_LINES = 60


def count_overlapping(text: str, sub: str) -> int:
    """Count matches including overlapping ones ('aa' occurs twice in 'aaa')."""
    count, start = 0, text.find(sub)
    while start != -1:
        count += 1
        start = text.find(sub, start + 1)
    return count


def diff_text(rel: str, before: str, after: str) -> str:
    diff = list(
        difflib.unified_diff(
            before.split("\n"), after.split("\n"), f"a/{rel}", f"b/{rel}", lineterm="", n=2
        )
    )
    shown = diff[:DIFF_LINES]
    if len(diff) > DIFF_LINES:
        shown.append(f"[... {len(diff) - DIFF_LINES} more diff lines ...]")
    return "\n".join(shown)


class WriteFileArgs(BaseModel):
    path: str
    content: str


class WriteFile(Tool[WriteFileArgs]):
    name = "write_file"
    description = "Create a new file. Fails if the file already exists; use edit_file instead."
    risk = "write"
    args_model = WriteFileArgs

    def precheck(self, args: WriteFileArgs, ctx: ToolContext) -> ToolResult | None:
        try:
            path = ctx.jail.check(args.path)
        except JailError as exc:
            return ToolResult(False, str(exc), exc.code, exc.hint)
        if path.exists():
            return self._exists(path, ctx)
        return None

    @staticmethod
    def _exists(path: Path, ctx: ToolContext) -> ToolResult:
        return ToolResult(
            False,
            f"'{ctx.jail.relative(path)}' already exists",
            ErrorCode.TOOL_FAILED,
            "Use read_file then edit_file to change an existing file.",
        )

    def preview(self, args: WriteFileArgs, ctx: ToolContext) -> str:
        lines = args.content.split("\n")
        head = "\n".join(f"+{line}" for line in lines[:25])
        more = f"\n[... {len(lines) - 25} more lines ...]" if len(lines) > 25 else ""
        return f"new file {args.path}\n{head}{more}"

    async def run(self, args: WriteFileArgs, ctx: ToolContext) -> ToolResult:
        path = ctx.jail.check(args.path)
        if path.exists():
            return self._exists(path, ctx)
        data = encode_text(args.content)
        atomic_write_bytes(path, data)
        ctx.read_hashes[path] = sha256_bytes(data)
        lines = args.content.count("\n") + (
            0 if args.content.endswith("\n") or not args.content else 1
        )
        return ToolResult(True, f"Created {ctx.jail.relative(path)} ({lines} lines)")


class EditFileArgs(BaseModel):
    path: str
    old: str
    new: str


@dataclass
class _Prepared:
    path: Path
    rel: str
    tf: TextFile
    updated: str


class EditFile(Tool[EditFileArgs]):
    name = "edit_file"
    description = "Replace exact text in a file. The old text must match exactly once."
    risk = "write"
    args_model = EditFileArgs

    def _prepare(self, args: EditFileArgs, ctx: ToolContext) -> ToolResult | _Prepared:
        """All validation, no writes."""
        path = ctx.jail.check(args.path)
        if not path.is_file():
            return not_found(path, ctx)
        rel = ctx.jail.relative(path)
        if not args.old:
            return ToolResult(
                False, "'old' is empty", ErrorCode.BAD_ARGS, "Give the exact text to replace."
            )
        if args.old == args.new:
            return ToolResult(
                False, "'old' and 'new' are identical", ErrorCode.BAD_ARGS, "Nothing to change."
            )
        known = ctx.read_hashes.get(path)
        try:
            tf = read_text_file(path)
        except ValueError as exc:
            return ToolResult(False, f"cannot edit '{rel}': {exc}", ErrorCode.TOOL_FAILED, None)
        if known is None:
            return ToolResult(
                False,
                f"'{rel}' has not been read yet",
                ErrorCode.TOOL_FAILED,
                f"Call read_file on '{rel}' first.",
            )
        if known != tf.sha256:
            return ToolResult(
                False,
                f"'{rel}' changed since you read it",
                ErrorCode.TOOL_FAILED,
                f"Call read_file on '{rel}' again, then retry the edit.",
            )
        old = args.old.replace("\r\n", "\n")
        new = args.new.replace("\r\n", "\n")
        count = count_overlapping(tf.text, old)
        if count != 1:
            if count == 0:
                first = old.split("\n", 1)[0].strip()
                lines = tf.text.split("\n")
                stripped = [x.strip() for x in lines]
                close = difflib.get_close_matches(first, stripped, n=1)
                hint = "Copy the exact text from read_file, including spaces and indentation."
                if close:
                    number = stripped.index(close[0]) + 1
                    hint += f" Closest line is {number}: {lines[number - 1][:120]}"
            else:
                hint = "Include more surrounding lines so the text is unique."
            return ToolResult(
                False,
                f"'old' matched {count} times in '{rel}' (needs exactly 1)",
                ErrorCode.EDIT_AMBIGUOUS,
                hint,
            )
        at = tf.text.find(old)
        return _Prepared(path, rel, tf, tf.text[:at] + new + tf.text[at + len(old) :])

    def precheck(self, args: EditFileArgs, ctx: ToolContext) -> ToolResult | None:
        try:
            prep = self._prepare(args, ctx)
        except JailError as exc:
            return ToolResult(False, str(exc), exc.code, exc.hint)
        return prep if isinstance(prep, ToolResult) else None

    def preview(self, args: EditFileArgs, ctx: ToolContext) -> str:
        try:
            prep = self._prepare(args, ctx)
        except JailError as exc:
            return str(exc)
        if isinstance(prep, ToolResult):
            return prep.render()
        return diff_text(prep.rel, prep.tf.text, prep.updated)

    async def run(self, args: EditFileArgs, ctx: ToolContext) -> ToolResult:
        prep = self._prepare(args, ctx)
        if isinstance(prep, ToolResult):
            return prep
        data = encode_text(prep.updated, prep.tf.newline, prep.tf.bom)
        atomic_write_bytes(prep.path, data)
        ctx.read_hashes[prep.path] = sha256_bytes(data)
        return ToolResult(
            True, f"Edited {prep.rel}\n" + diff_text(prep.rel, prep.tf.text, prep.updated)
        )
