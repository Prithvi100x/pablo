from __future__ import annotations

import sys
from pathlib import Path

from pablo.context.truncate import truncate_head_tail
from pablo.errors import ErrorCode
from pablo.safety.redact import redact
from pablo.tools.base import ToolContext, ToolRegistry

WIN = sys.platform == "win32"


async def test_echo_ok(registry: ToolRegistry, ctx: ToolContext) -> None:
    res = await registry.run("run_command", {"command": "echo hello"}, ctx)
    assert res.ok and "exit_code: 0" in res.output and "hello" in res.output


async def test_nonzero_exit_is_error_result(registry: ToolRegistry, ctx: ToolContext) -> None:
    res = await registry.run("run_command", {"command": "exit 3"}, ctx)
    assert not res.ok and "exit_code: 3" in res.output
    assert res.error_code == ErrorCode.TOOL_FAILED


async def test_timeout_returns_timeout_code(registry: ToolRegistry, ctx: ToolContext) -> None:
    cmd = "Start-Sleep 20" if WIN else "sleep 20"
    res = await registry.run("run_command", {"command": cmd, "timeout": 1}, ctx)
    assert res.error_code == ErrorCode.TIMEOUT


async def test_long_output_truncated_and_spilled(
    registry: ToolRegistry, ctx: ToolContext, workspace: Path
) -> None:
    ctx.max_output_chars = 400
    cmd = "1..3000" if WIN else "seq 1 3000"
    res = await registry.run("run_command", {"command": cmd}, ctx)
    assert res.ok and res.truncated and "lines omitted" in res.output
    spilled = list((workspace / ".pablo" / "outputs").glob("out-*.txt"))
    assert len(spilled) == 1 and "3000" in spilled[0].read_text()
    # the model can page through the spilled file
    rel = spilled[0].relative_to(workspace).as_posix()
    page = await registry.run("read_file", {"path": rel, "start": 2990}, ctx)
    assert page.ok and "3000" in page.output


async def test_secrets_redacted_in_output(registry: ToolRegistry, ctx: ToolContext) -> None:
    res = await registry.run(
        "run_command", {"command": "echo sk-ant-abcdefghijklmnopqrstuvwxyz123456"}, ctx
    )
    assert "[REDACTED]" in res.output and "abcdefghijklmnop" not in res.output


def test_redact_patterns() -> None:
    assert "[REDACTED]" in redact("key sk-abcdefghijklmnopqrstuvwx")
    assert redact("OPENAI_API_KEY=abc123") == "OPENAI_API_KEY=[REDACTED]"
    assert "[REDACTED]" in redact("ghp_" + "a" * 30)
    assert redact("nothing secret here") == "nothing secret here"


def test_truncate_head_tail() -> None:
    text = "\n".join(str(i) for i in range(1000))
    out, truncated, omitted = truncate_head_tail(text, 200)
    assert truncated and omitted > 0 and out.startswith("0\n") and out.endswith("999")
    assert truncate_head_tail("short", 200) == ("short", False, 0)
