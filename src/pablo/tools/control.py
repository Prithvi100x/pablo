"""finish: the explicit end-of-task signal."""

from __future__ import annotations

from pydantic import BaseModel

from pablo.tools.base import Tool, ToolContext, ToolResult


class FinishArgs(BaseModel):
    summary: str


class Finish(Tool[FinishArgs]):
    name = "finish"
    description = "Call when the task is complete. Give a short summary of what you did."
    risk = "read"
    args_model = FinishArgs

    async def run(self, args: FinishArgs, ctx: ToolContext) -> ToolResult:
        return ToolResult(True, args.summary)
