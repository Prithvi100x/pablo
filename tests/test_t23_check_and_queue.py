"""T23: --check in single-agent runs, the reply-length cap, and the per-server request gate.

Found on a real run: a 4B model said "All tests now pass" while 16 tests still failed (the
single-agent loop ignored --check), and parallel workers timed out waiting in Ollama's queue.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
from typer.testing import CliRunner

import pablo.cli as cli
from pablo.harness import HarnessOptions, make_loop
from pablo.models.base import ModelProfile
from pablo.models.fake import FakeModelClient, text_response, tool_response
from pablo.models.openai_compat import OpenAICompatClient
from pablo.runtime.loop import Event
from pablo.safety.permissions import Mode
from pablo.tools.base import ToolContext
from pablo.ui.theme import UIConfig

PY_CHECK = (
    f'"{sys.executable}" -c "import pathlib,sys; '
    "sys.exit(0 if pathlib.Path('ok.txt').exists() else 3)\""
)


def finish(summary: str, cid: str) -> Any:
    return tool_response("finish", {"summary": summary}, cid)


# ---------------------------------------------------------------- finish only when the check passes
async def test_a_false_done_is_sent_back_until_the_check_passes(ctx: ToolContext) -> None:
    seen: list[str] = []

    def write_after_feedback(messages: list[Any]) -> Any:
        seen.append(messages[-1].content)
        return tool_response("write_file", {"path": "ok.txt", "content": "x\n"}, "w")

    script = [finish("all tests pass", "f1"), write_after_feedback, finish("now really", "f2")]
    events: list[Event] = []
    loop = make_loop(
        FakeModelClient(script), ctx, options=HarnessOptions(mode=Mode.AUTO_EDIT),
        observers=[events.append], check=PY_CHECK,
    )  # fmt: skip
    result = await loop.run("make ok.txt")
    assert result.status == "finished" and result.summary == "now really"
    assert "The task is NOT done" in seen[0] and "exit 3" in seen[0]
    checks = [e.data["ok"] for e in events if e.kind == "final_check"]
    assert checks == [False, True]
    assert [e.kind for e in events].count("finish") == 1  # the false "done" was not accepted


async def test_a_plain_text_done_is_checked_too(ctx: ToolContext) -> None:
    script = [text_response("Done!"), text_response("Done again!"), text_response("Truly done")]
    loop = make_loop(FakeModelClient(script), ctx, check=PY_CHECK)
    result = await loop.run("make ok.txt")
    assert result.status == "stuck" and "still fails after 3 tries" in result.summary


async def test_without_a_check_finish_is_unchanged(ctx: ToolContext) -> None:
    loop = make_loop(FakeModelClient([finish("done", "f")]), ctx)
    assert (await loop.run("x")).status == "finished"


def test_cli_run_check_without_team_verifies(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = [
        finish("done, trust me", "f1"),
        tool_response("write_file", {"path": "ok.txt", "content": "x\n"}, "w"),
        finish("wrote ok.txt", "f2"),
    ]
    monkeypatch.setattr(cli, "make_client", lambda p: FakeModelClient(list(script), p))
    try:
        res = CliRunner().invoke(
            cli.app,
            ["--plain", "run", "make ok.txt", "-m", "m", "--mode", "auto-edit",
             "--non-interactive", "--no-snapshots", "--check", PY_CHECK,
             "--workspace", str(workspace)],
        )  # fmt: skip
    finally:
        cli.console.configure(UIConfig())
    flat = " ".join(res.output.split())
    assert res.exit_code == 0, res.output
    assert "failed (exit 3)" in flat and "passed" in flat
    assert "verified the check passed" in flat and "not checked" not in flat


# ---------------------------------------------------------------- reply cap and request gate
def sse_reply(text: str) -> bytes:
    chunk = {"choices": [{"delta": {"content": text}, "finish_reason": "stop"}]}
    return f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode()


async def _concurrency(slots: int) -> tuple[int, list[dict[str, Any]]]:
    in_flight = peak = 0
    bodies: list[dict[str, Any]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal in_flight, peak
        bodies.append(json.loads(request.content))
        in_flight += 1
        peak = max(peak, in_flight)
        await asyncio.sleep(0.05)
        in_flight -= 1
        return httpx.Response(
            200, content=sse_reply("hi"), headers={"content-type": "text/event-stream"}
        )

    profile = ModelProfile(
        "p", f"http://gate-test-{slots}/v1", "m", server_slots=slots, max_output_tokens=777
    )
    clients = [
        OpenAICompatClient(profile, http=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
        for _ in range(4)
    ]
    from pablo.models.base import Message

    await asyncio.gather(*(c.complete([Message("user", "x")]) for c in clients))
    return peak, bodies


async def test_parallel_workers_wait_in_pablo_not_in_the_server_queue() -> None:
    one, bodies = await _concurrency(1)
    two, _ = await _concurrency(2)
    assert one == 1 and two == 2
    assert all(b["max_tokens"] == 777 for b in bodies)  # a runaway reply is capped


def test_profiles_accept_the_new_keys(tmp_path: Path) -> None:
    from pablo.models.profiles import load_profile

    path = tmp_path / "p.toml"
    path.write_text(
        '[local]\nendpoint = "http://localhost:11434/v1"\nmodel = "qwen3:4b"\n'
        "server_slots = 2\nmax_output_tokens = 4096\n"
    )
    prof = load_profile(path, "local")
    assert prof.server_slots == 2 and prof.max_output_tokens == 4096


# ---------------------------------------------------------------- unattended team runs
async def test_unattended_team_with_own_check_skips_planner_checks(ctx: ToolContext) -> None:
    """Nobody can approve the planner's checks, but the person's --check proves the end."""
    from pablo.agents.orchestrator import Orchestrator
    from pablo.safety.permissions import PermissionEngine

    plan = json.dumps(
        {"tasks": [{"id": "t1", "title": "make ok", "depends_on": [], "check": "rm -rf build"}]}
    )
    script = [
        text_response(plan),
        tool_response("write_file", {"path": "ok.txt", "content": "x\n"}, "w"),
        finish("wrote ok.txt", "f"),
    ]
    events: list[Event] = []
    orch = Orchestrator(
        FakeModelClient(script), ctx, options=HarnessOptions(mode=Mode.AUTO_EDIT),
        permissions=PermissionEngine(Mode.AUTO_EDIT, ctx.jail, ctx.shell.name),
        approver=None, observers=[events.append], global_check=PY_CHECK, max_replans=0,
    )  # fmt: skip
    result = await orch.run("make ok.txt")
    assert result.status == "finished", result.summary
    task = result.tasks[0]
    assert task.status == "done" and not task.verified  # labelled honestly, not "verified"
    verdict = next(e.data for e in events if e.kind == "verdict")
    assert "check skipped" in verdict["reason"] and not verdict["verified"]
    final = next(e.data for e in events if e.kind == "final_check")
    assert final["ok"]  # the real proof


# ---------------------------------------------------------------- regression guard
def test_score_output_reads_pytest_unittest_and_plain_commands() -> None:
    from pablo.agents.progress import Score, score_output

    start = score_output(1, "=== 19 failed, 10 passed in 0.07s ===")
    broken = score_output(2, "!!! Interrupted: 3 errors during collection !!!\n3 errors in 0.1s")
    better = score_output(1, "12 failed, 17 passed, 1 warning in 0.1s")
    done = score_output(0, "29 passed in 0.2s")
    assert broken < start < better < done
    assert start.describe() == "10 passed, 19 failed" and "3 errors" in broken.describe()
    ut = score_output(1, "Ran 5 tests in 0.001s\n\nFAILED (failures=2, errors=1)")
    assert ut == Score(0, -1, -2, 2)
    assert score_output(0, "") > score_output(1, "")  # any command: exit code still counts


def test_broken_python_catches_literal_escapes() -> None:
    from pablo.agents.progress import broken_python
    from pablo.agents.sandbox import Change

    bad = Change("shop/cart.py", "modified", b"def f():\\n    return 1\\n")
    good = Change("shop/ok.py", "added", b"def f():\n    return 1\n")
    other = Change("notes.md", "added", b"def (")
    assert broken_python([bad, good, other, Change("gone.py", "deleted", None)]) == ["shop/cart.py"]


def _shop(ctx: ToolContext) -> None:
    (ctx.workspace / "calc.py").write_text("def add(a, b):\n    return a - b\n")
    (ctx.workspace / "test_calc.py").write_text(
        "import unittest\nfrom calc import add\n\n\nclass T(unittest.TestCase):\n"
        "    def test_one(self):\n        self.assertEqual(add(1, 1), 2)\n\n"
        "    def test_two(self):\n        self.assertEqual(add(2, 3), 5)\n"
    )


UNITTEST = f'"{sys.executable}" -m unittest -q'


@pytest.mark.skipif(sys.platform == "win32", reason="fake claude uses a shebang")
async def test_guard_rejects_broken_code_and_keeps_the_better_candidate(
    ctx: ToolContext, tmp_path: Path
) -> None:
    from test_t21_parallel_engines import fake_claude

    from pablo.agents.claude_code import ClaudeSettings
    from pablo.agents.orchestrator import Orchestrator
    from pablo.safety.permissions import PermissionEngine

    _shop(ctx)
    # Claude "fixes" calc.py with literal \n: it would break the file; Pablo fixes it properly
    exe = fake_claude(tmp_path, "write", {"calc.py": "def add(a, b):\\n    return a + b\\n"})
    script = [
        tool_response("read_file", {"path": "calc.py"}, "r"),
        tool_response("edit_file", {"path": "calc.py", "old": "a - b", "new": "a + b"}, "e"),
        finish("fixed add", "f"),
    ]
    events: list[Event] = []
    orch = Orchestrator(
        FakeModelClient(script), ctx, options=HarnessOptions(mode=Mode.AUTO_EDIT),
        permissions=PermissionEngine(Mode.AUTO_EDIT, ctx.jail, ctx.shell.name), approver=None,
        observers=[events.append], engines=("pablo", "claude"), plan=False,
        global_check=UNITTEST, claude=ClaudeSettings(executable=str(exe)), max_attempts=1,
    )  # fmt: skip
    result = await orch.run("make the tests pass")
    assert result.status == "finished", result.summary
    assert "a + b" in (ctx.workspace / "calc.py").read_text()
    compile((ctx.workspace / "calc.py").read_text(), "calc.py", "exec")  # never broken
    per = {e.data["engine"]: e.data for e in events if e.kind == "engine_result"}
    assert per["pablo"]["chosen"] and not per["claude"]["chosen"]
    assert "does not compile" in per["claude"]["reason"]


@pytest.mark.skipif(sys.platform == "win32", reason="fake claude uses a shebang")
async def test_guard_refuses_a_change_that_makes_the_check_worse(
    ctx: ToolContext, tmp_path: Path
) -> None:
    from test_t21_parallel_engines import fake_claude

    from pablo.agents.claude_code import ClaudeSettings
    from pablo.agents.orchestrator import Orchestrator
    from pablo.safety.permissions import PermissionEngine

    _shop(ctx)
    (ctx.workspace / "calc.py").write_text("def add(a, b):\n    return a + b if a == 1 else 0\n")
    # starts with 1 passing test; Claude's valid-looking change breaks the import entirely
    exe = fake_claude(tmp_path, "write", {"calc.py": "def plus(a, b):\n    return a + b\n"})
    events: list[Event] = []
    orch = Orchestrator(
        FakeModelClient([]), ctx, options=HarnessOptions(mode=Mode.AUTO_EDIT),
        permissions=PermissionEngine(Mode.AUTO_EDIT, ctx.jail, ctx.shell.name), approver=None,
        observers=[events.append], engines=("claude",), plan=False, global_check=UNITTEST,
        claude=ClaudeSettings(executable=str(exe)), max_attempts=1,
    )  # fmt: skip
    result = await orch.run("make the tests pass")
    assert result.status == "failed"
    assert "return a + b if a == 1" in (ctx.workspace / "calc.py").read_text()  # untouched
    reason = next(e.data["reason"] for e in events if e.kind == "engine_result")
    assert "worse" in reason and "1 passed" in reason


# ---------------------------------------------------------------- reading in circles
async def test_circling_reads_get_one_nudge_then_stop(ctx: ToolContext) -> None:
    for name in "abcd":
        (ctx.workspace / f"{name}.txt").write_text(name)
    reads = [
        tool_response("read_file", {"path": f"{'abcd'[i % 4]}.txt"}, f"r{i}") for i in range(30)
    ]
    seen: list[str] = []

    def spy(step: Any) -> Any:
        def call(messages: list[Any]) -> Any:
            seen.extend(m.content for m in messages if m.role == "user")
            return step

        return call

    loop = make_loop(FakeModelClient([spy(r) for r in reads]), ctx)
    result = await loop.run("look around")
    assert result.status == "stuck" and "re-reading the same files" in result.summary
    assert result.steps == 16  # 8 reads, a nudge, 8 more reads
    assert any("over and over without changing anything" in s for s in seen)


async def test_reading_many_different_files_is_not_circling(ctx: ToolContext) -> None:
    for i in range(12):
        (ctx.workspace / f"f{i}.txt").write_text(str(i))
    script = [tool_response("read_file", {"path": f"f{i}.txt"}, f"r{i}") for i in range(12)]
    loop = make_loop(FakeModelClient([*script, finish("read them all", "f")]), ctx)
    assert (await loop.run("read every file")).status == "finished"
