"""note: save a short fact so it survives context compaction."""

from __future__ import annotations

from pydantic import BaseModel

from pablo.errors import ErrorCode
from pablo.tools.base import Tool, ToolContext, ToolResult


class NoteArgs(BaseModel):
    text: str


class SaveNote(Tool[NoteArgs]):
    name = "note"
    description = "Save a short fact to remember later: a path, a command, a decision."
    risk = "read"
    args_model = NoteArgs

    async def run(self, args: NoteArgs, ctx: ToolContext) -> ToolResult:
        if ctx.notes is None:
            return ToolResult(False, "notes are turned off", ErrorCode.TOOL_FAILED)
        added = ctx.notes.add(args.text)
        return ToolResult(True, "saved" if added else "already saved (or empty)")
