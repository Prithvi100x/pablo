"""T24: the parallel team cannot leave the project worse than it found it.

- With `parallel > 1` every Pablo worker works in its own sandbox copy, so the regression guard
  (scores and compile check) covers team runs, not only runs that include Claude Code.
- A result whose files were changed meanwhile by another subtask is applied all or nothing, and
  the subtask is redone once on the current files without using up an attempt.
- The whole run is scored at the start and the end with the person's `--check`; if the end is
  worse, every file Pablo wrote goes back to how it was at the start.
"""

from __future__ import annotations

import asyncio
import json
import re
import sys
from typing import Any, Literal

import pytest

from pablo.agents.orchestrator import Orchestrator
from pablo.agents.sandbox import Sandbox
from pablo.harness import HarnessOptions
from pablo.models.base import Message, ModelProfile, ModelResponse, ToolCall, Usage
from pablo.models.fake import text_response
from pablo.runtime.loop import ApprovalRequest, Event
from pablo.safety.permissions import Mode, PermissionEngine
from pablo.tools.base import ToolContext

PROFILE = ModelProfile("fake", "http://x/v1", "m", context_window=8192)
PY = sys.executable


Call = tuple[str, dict[str, Any]]


def make(path: str, text: str) -> list[Call]:
    return [("write_file", {"path": path, "content": text})]


def change(path: str, old: str, new: str) -> list[Call]:
    return [("read_file", {"path": path}), ("edit_file", {"path": path, "old": old, "new": new})]


class ScriptClient:
    """Plans `plan`; a worker for subtask TITLE makes the tool calls `writes[TITLE]`, then
    finishes. `delays` slow some subtasks down so the order of applying is known. Every prompt a
    worker sees is kept in `seen[TITLE]`."""

    def __init__(
        self,
        plan: dict[str, Any],
        writes: dict[str, list[Call]],
        delays: dict[str, float] | None = None,
    ) -> None:
        self.profile = PROFILE
        self.plan = plan
        self.writes = writes
        self.delays = delays or {}
        self.seen: dict[str, list[str]] = {}

    def count_tokens(self, text: str) -> int:
        return max(1, len(text) // 4)

    async def complete(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        json_schema: dict[str, Any] | None = None,
    ) -> ModelResponse:
        system = messages[0].content
        if "SUBTASK:" not in system:
            return text_response(json.dumps(self.plan))
        title = system.split("SUBTASK:", 1)[1].splitlines()[0].strip()
        self.seen.setdefault(title, []).append("\n".join(m.content or "" for m in messages))
        await asyncio.sleep(self.delays.get(title, 0.01))
        done = sum(m.role == "tool" for m in messages)
        todo = self.writes.get(title, [])
        if done < len(todo):
            name, args = todo[done]
            call = ToolCall(f"w{done}", name, args)
        else:
            call = ToolCall("f", "finish", {"summary": f"did {title}"})
        return ModelResponse("", [call], Usage(10, 10), "tool_calls")


def team(client: Any, ctx: ToolContext, events: list[Event], **kw: Any) -> Orchestrator:
    async def yes(req: ApprovalRequest) -> Literal["yes", "no", "always"]:
        return "yes"

    return Orchestrator(
        client, ctx, options=HarnessOptions(mode=Mode.AUTO_EDIT, max_steps=10),
        permissions=PermissionEngine(Mode.AUTO_EDIT, ctx.jail, ctx.shell.name),
        approver=yes, observers=[events.append], state_dir=ctx.workspace / ".pablo",
        run_id="r_t24", max_attempts=2, **kw,
    )  # fmt: skip


def plan_of(*tasks: tuple[str, str, str]) -> dict[str, Any]:
    return {"tasks": [{"id": i, "title": t, "depends_on": [], "check": c} for i, t, c in tasks]}


# a check that reports pytest-style counts: each of a.txt, b.txt, c.txt passes when it says "ok"
CHECK_PY = (
    "import sys\n"
    "names = ['a.txt', 'b.txt', 'c.txt']\n"
    "good = sum(open(n).read().strip() == 'ok' for n in names)\n"
    "print(f'{good} passed, {len(names) - good} failed')\n"
    "sys.exit(0 if good == len(names) else 1)\n"
)


def kinds(events: list[Event], kind: str) -> list[dict[str, Any]]:
    return [e.data for e in events if e.kind == kind]


# ---------------------------------------------------------------- sandboxed parallel workers
async def test_parallel_team_workers_are_guarded(ctx: ToolContext) -> None:
    (ctx.workspace / "mod.py").write_text("def ok():\n    return True\n")
    plan = plan_of(("t1", "make a", "test -f a.txt"), ("t2", "edit mod", "true"))
    writes = {
        "make a": make("a.txt", "A\n"),
        "edit mod": change("mod.py", "def ok():", "def ok(:\\n"),
    }
    events: list[Event] = []
    orch = team(ScriptClient(plan, writes), ctx, events, parallel=2)
    await orch.run("make a and edit mod")
    assert (ctx.workspace / "a.txt").read_text() == "A\n"
    assert (ctx.workspace / "mod.py").read_text() == "def ok():\n    return True\n"
    refused = [d for d in kinds(events, "engine_result") if d["task_id"] == "t2"]
    assert refused and all("does not compile" in d["reason"] for d in refused)
    assert not any(d["chosen"] for d in refused)
    assert kinds(events, "plan")[0]["sandboxed"] is True


async def test_one_after_another_still_works_in_place(ctx: ToolContext) -> None:
    plan = plan_of(("t1", "make a", "test -f a.txt"))
    events: list[Event] = []
    orch = team(ScriptClient(plan, {"make a": make("a.txt", "A\n")}), ctx, events, parallel=1)
    assert (await orch.run("make a")).status == "finished"
    assert kinds(events, "plan")[0]["sandboxed"] is False
    assert not kinds(events, "engine_result")  # no sandbox, no candidates


async def test_a_conflict_is_redone_once_on_the_current_files(ctx: ToolContext) -> None:
    (ctx.workspace / "shared.txt").write_text("start\n")
    plan = plan_of(("t1", "first", "true"), ("t2", "second", "true"))
    writes = {
        "first": change("shared.txt", "start", "one"),
        "second": make("b.txt", "b\n") + change("shared.txt", "start", "two"),
    }
    client = ScriptClient(plan, writes, delays={"second": 0.3})
    events: list[Event] = []
    result = await team(client, ctx, events, parallel=2).run("both")
    assert result.status == "finished"
    assert (ctx.workspace / "shared.txt").read_text() == "one\n"  # the first result is kept
    assert (ctx.workspace / "b.txt").read_text() == "b\n"  # and the redo still did its part
    t2 = next(t for t in result.tasks if t.id == "t2")
    assert t2.attempts == 1  # the redo did not use up an attempt
    redo = [p for p in client.seen["second"] if "changed shared.txt" in p]
    assert redo, "the redo should tell the worker what changed"
    verdicts = [d for d in kinds(events, "verdict") if d["task_id"] == "t2"]
    assert [d["passed"] for d in verdicts] == [False, True]


async def test_apply_is_all_or_nothing_on_a_conflict(ctx: ToolContext) -> None:
    (ctx.workspace / "a.txt").write_text("one\n")
    box = Sandbox.create(ctx.workspace)
    (box.root / "a.txt").write_text("two\n")
    (box.root / "new.txt").write_text("new\n")
    (ctx.workspace / "a.txt").write_text("someone else\n")
    auto = PermissionEngine(Mode.AUTO_EDIT, ctx.jail, ctx.shell.name)
    result = await box.apply_to(ctx, auto, None)
    box.cleanup()
    assert result.conflicts == ["a.txt"] and result.applied == []
    assert not (ctx.workspace / "new.txt").exists()


async def test_the_start_score_is_computed_once_per_workspace_state(ctx: ToolContext) -> None:
    log = ctx.workspace.parent / "runs.log"
    (ctx.workspace / "count.py").write_text(
        f"open({str(log)!r}, 'a').write('x')\nprint('1 passed')\n"
    )
    plan = plan_of(("t1", "a", "true"), ("t2", "b", "true"), ("t3", "c", "true"))
    events: list[Event] = []
    orch = team(ScriptClient(plan, {}), ctx, events, parallel=3, global_check=f"{PY} count.py")
    assert (await orch.run("nothing to change")).status == "finished"
    runs = log.read_text() if log.exists() else ""
    # the start of the run and the final overall check; never once per worker or per attempt
    assert 1 <= len(runs) <= 3


# ---------------------------------------------------------------- the whole-run safety net
def shop(ctx: ToolContext) -> str:
    (ctx.workspace / "check.py").write_text(CHECK_PY)
    for name, text in (("a.txt", "ok\n"), ("b.txt", "bad\n"), ("c.txt", "bad\n")):
        (ctx.workspace / name).write_text(text)
    return f"{PY} check.py"


async def test_a_run_that_makes_the_check_worse_is_rolled_back(ctx: ToolContext) -> None:
    check = shop(ctx)
    (ctx.workspace / "mine.txt").write_text("the person's own file\n")
    plan = plan_of(("t1", "break a", "true"))
    writes = {"break a": change("a.txt", "ok", "bad") + make("extra.txt", "made by the run\n")}
    events: list[Event] = []
    orch = team(ScriptClient(plan, writes), ctx, events, parallel=1, global_check=check)
    result = await orch.run("improve things")
    assert (ctx.workspace / "a.txt").read_text() == "ok\n"
    assert not (ctx.workspace / "extra.txt").exists()
    assert (ctx.workspace / "mine.txt").read_text() == "the person's own file\n"
    restored = kinds(events, "run_restored")
    assert len(restored) == 1
    assert restored[0]["files"] == ["a.txt", "extra.txt"]
    assert restored[0]["before"] == "1 passed, 2 failed"
    assert restored[0]["after"] == "0 passed, 3 failed"
    assert result.status == "failed" and "put back" in result.summary
    done = kinds(events, "orch_done")
    assert len(done) == 1 and done[0]["status"] == "failed"
    assert events.index(next(e for e in events if e.kind == "run_restored")) < events.index(
        next(e for e in events if e.kind == "orch_done")
    )


async def test_a_run_that_helps_is_kept(ctx: ToolContext) -> None:
    check = shop(ctx)
    plan = plan_of(("t1", "fix b", "true"))
    events: list[Event] = []
    orch = team(
        ScriptClient(plan, {"fix b": change("b.txt", "bad", "ok")}), ctx, events, parallel=1,
        global_check=check, max_replans=0,
    )  # fmt: skip
    await orch.run("improve things")
    assert (ctx.workspace / "b.txt").read_text() == "ok\n"
    assert not kinds(events, "run_restored")


async def test_no_check_means_no_safety_net(ctx: ToolContext) -> None:
    plan = plan_of(("t1", "write a", "true"))
    events: list[Event] = []
    orch = team(ScriptClient(plan, {"write a": make("a.txt", "x\n")}), ctx, events, parallel=1)
    await orch.run("write a")
    assert (ctx.workspace / "a.txt").read_text() == "x\n"
    assert not kinds(events, "run_restored")


@pytest.mark.parametrize("plain", [True, False])
def test_the_restore_is_shown(plain: bool) -> None:
    from pablo.ui.observer import ConsoleUI
    from pablo.ui.selftest import make_test_console

    console, out = make_test_console(80, "dark", plain)
    obs = ConsoleUI(console)
    obs(Event("plan", {"tasks": [{"id": "t1", "title": "x", "depends_on": []}],
                       "fallback": False, "parallel": 1, "engines": ["pablo"],
                       "sandboxed": False}))  # fmt: skip
    obs(Event("run_restored", {"command": "pytest -q [x]", "before": "10 passed, 19 failed",
                               "after": "2 errors", "files": ["shop/cart.py"]}))  # fmt: skip
    text = " ".join(re.sub(r"\x1b\[[0-9;]*m", "", out.getvalue()).split())
    assert "made `pytest -q [x]` worse" in text
    assert "10 passed, 19 failed" in text and "2 errors" in text
    assert "put back 1 file" in text
