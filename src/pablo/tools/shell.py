"""run_command: execute in the platform shell with timeout, redaction and truncation."""

from __future__ import annotations

import time

from pydantic import BaseModel, Field

from pablo.context.truncate import truncate_head_tail
from pablo.errors import ErrorCode
from pablo.memory.state import ensure_state_dir
from pablo.platform.encoding import decode_output
from pablo.platform.procs import run_argv_async
from pablo.safety.redact import redact
from pablo.tools.base import Tool, ToolContext, ToolResult


class RunCommandArgs(BaseModel):
    command: str
    timeout: int = Field(60, ge=1, le=300)


class RunCommand(Tool[RunCommandArgs]):
    name = "run_command"
    description = "Run a shell command in the workspace. Output is truncated; stdin is closed."
    risk = "exec"
    args_model = RunCommandArgs

    def preview(self, args: RunCommandArgs, ctx: ToolContext) -> str:
        return args.command

    async def run(self, args: RunCommandArgs, ctx: ToolContext) -> ToolResult:
        result = await run_argv_async(
            ctx.shell.argv(args.command), cwd=ctx.workspace, env=ctx.env, timeout=args.timeout
        )
        out = decode_output(result.stdout)
        err = decode_output(result.stderr)
        text = out + (f"\n[stderr]\n{err}" if err.strip() else "")
        text = redact(text)
        shown, truncated, _ = truncate_head_tail(text, ctx.max_output_chars)
        if truncated and ctx.spill_dir is not None:
            ensure_state_dir(ctx.spill_dir.parent)
            ctx.spill_dir.mkdir(exist_ok=True)
            spill = ctx.spill_dir / f"out-{int(time.time() * 1000)}.txt"
            spill.write_text(text, encoding="utf-8")
            shown += (
                f"\n[full output saved to {ctx.jail.relative(spill)}; "
                "use read_file with start/end to page through it]"
            )
        if result.timed_out:
            return ToolResult(
                False,
                f"command timed out after {args.timeout}s\n{shown}",
                ErrorCode.TIMEOUT,
                "Run a smaller command, filter the output, or raise timeout (max 300).",
                truncated,
            )
        body = f"exit_code: {result.exit_code}\n{shown}"
        if result.exit_code == 0:
            return ToolResult(True, body, truncated=truncated)
        return ToolResult(
            False,
            body,
            ErrorCode.TOOL_FAILED,
            "Read the output above and fix the cause before retrying.",
            truncated,
        )
