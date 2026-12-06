from __future__ import annotations

import asyncio
import shlex
import sys
import time
from pathlib import Path
from typing import Literal

import pytest
from helpers import alive, assert_pairs_valid

from pablo.errors import ErrorCode, ModelError
from pablo.models.base import Message, ModelProfile, ModelResponse, ToolCall, Usage
from pablo.models.fake import FakeModelClient, Step, text_response, tool_response
from pablo.runtime.budget import Budget
from pablo.runtime.loop import AgentLoop, ApprovalRequest, Event
from pablo.runtime.state import AgentState
from pablo.safety.permissions import Mode, PermissionEngine
from pablo.tools.base import ToolContext
from pablo.tools.defaults import build_default_registry

WIN = sys.platform == "win32"


def make_loop(
    ctx: ToolContext,
    script: list[Step],
    *,
    protocol: str = "native",
    max_parallel: int = 1,
    **kwargs: object,
) -> tuple[AgentLoop, FakeModelClient, list[Event]]:
    profile = ModelProfile(
        "fake", "http://fake/v1", "fake", tool_protocol=protocol, max_parallel_tools=max_parallel
    )
    client = FakeModelClient(script, profile)
    events: list[Event] = []
    loop = AgentLoop(
        client,
        build_default_registry(),
        ctx,
        system_prompt="SYSTEM",
        observers=[events.append],
        **kwargs,  # type: ignore[arg-type]
    )
    return loop, client, events


def finish(summary: str = "done", call_id: str = "f") -> ModelResponse:
    return tool_response("finish", {"summary": summary}, call_id)


async def test_multi_step_task_finishes(ctx: ToolContext, workspace: Path) -> None:
    (workspace / "a.txt").write_text("hello world\n")
    loop, client, events = make_loop(
        ctx,
        [
            tool_response("read_file", {"path": "a.txt"}, "c1"),
            tool_response("edit_file", {"path": "a.txt", "old": "world", "new": "pablo"}, "c2"),
            tool_response("run_command", {"command": "echo checked"}, "c3"),
            finish("renamed world to pablo", "c4"),
        ],
    )
    result = await loop.run("rename world to pablo in a.txt")
    assert result.status == "finished" and result.steps == 4
    assert result.summary == "renamed world to pablo"
    assert (workspace / "a.txt").read_text() == "hello pablo\n"
    assert_pairs_valid(loop.state.messages())
    kinds = [e.kind for e in events]
    assert kinds[0] == "user" and kinds[-1] == "done" and kinds.count("step") == 4
    assert result.usage.prompt_tokens > 0


async def test_plain_text_reply_finishes(ctx: ToolContext) -> None:
    loop, _, _ = make_loop(ctx, [text_response("The answer is 4.")])
    result = await loop.run("what is 2+2?")
    assert result.status == "finished" and result.summary == "The answer is 4."


async def test_text_reply_can_be_refused_for_workers(ctx: ToolContext) -> None:
    script: list[Step] = [
        text_response("thinking..."),
        text_response("hmm"),
        text_response("still"),
        finish(),
    ]
    loop, client, _ = make_loop(ctx, script, text_reply_finishes=False)
    result = await loop.run("task")
    assert result.status == "finished" and result.steps == 2
    assert len(client.calls) == 4  # 3 attempts (1 + 2 repairs) then a good reply


async def test_repair_recovers_and_repair_turns_are_not_kept(ctx: ToolContext) -> None:
    bad = ModelResponse(
        "", [ToolCall("x", "read_file", {"__raw__": "{oops"})], Usage(5, 5), "tool_calls"
    )
    loop, client, events = make_loop(ctx, [bad, finish()])
    result = await loop.run("task")
    assert result.status == "finished" and result.steps == 1
    assert [e.kind for e in events].count("repair") == 1
    second_call = client.calls[1]
    assert "could not be used" in second_call[-1].content  # the model saw the repair message
    assert all("could not be used" not in m.content for m in loop.state.messages())


async def test_unknown_tool_is_repaired(ctx: ToolContext) -> None:
    loop, _, _ = make_loop(ctx, [tool_response("launch_rocket", {}), finish()])
    result = await loop.run("task")
    assert result.status == "finished"


async def test_budget_stops_the_run(ctx: ToolContext, workspace: Path) -> None:
    script: list[Step] = [tool_response("list_dir", {"path": f"d{i}"}, f"c{i}") for i in range(10)]
    loop, _, _ = make_loop(ctx, script, budget=Budget(max_steps=3))
    result = await loop.run("task")
    assert result.status == "budget" and result.steps == 3
    assert result.error_code == ErrorCode.BUDGET_EXCEEDED


async def test_token_budget(ctx: ToolContext) -> None:
    loop, _, _ = make_loop(
        ctx, [tool_response("list_dir", {"path": "."}, f"c{i}") for i in range(10)],
        budget=Budget(max_tokens=30),
    )  # fmt: skip
    result = await loop.run("task")
    assert result.status == "budget" and "token limit" in result.summary


async def test_stuck_on_repeated_call(ctx: ToolContext) -> None:
    script: list[Step] = [tool_response("list_dir", {"path": "."}, f"c{i}") for i in range(10)]
    loop, _, _ = make_loop(ctx, script)
    result = await loop.run("task")
    assert result.status == "stuck" and result.steps == 3
    assert result.error_code == ErrorCode.STUCK


async def test_stuck_on_repeated_errors(ctx: ToolContext) -> None:
    script: list[Step] = [
        tool_response("read_file", {"path": f"missing{i}.txt"}, f"c{i}") for i in range(10)
    ]
    loop, _, _ = make_loop(ctx, script)
    result = await loop.run("task")
    assert result.status == "stuck" and "NOT_FOUND" in result.summary


async def test_stuck_on_endless_parse_failures(ctx: ToolContext) -> None:
    script: list[Step] = [text_response("blah")] * 20
    loop, _, _ = make_loop(ctx, script, text_reply_finishes=False)
    result = await loop.run("task")
    assert result.status == "stuck" and result.steps == 3
    assert_pairs_valid(loop.state.messages())


async def test_tool_errors_are_given_to_the_model(ctx: ToolContext) -> None:
    seen: list[str] = []

    def second(messages: list[Message]) -> ModelResponse:
        seen.append(messages[-1].content)
        return finish()

    loop, _, _ = make_loop(ctx, [tool_response("read_file", {"path": "nope.txt"}), second])
    await loop.run("task")
    assert "ERROR NOT_FOUND" in seen[0] and "HINT" in seen[0]


async def test_model_error_ends_run_cleanly(ctx: ToolContext) -> None:
    def boom(messages: list[Message]) -> ModelResponse:
        raise ModelError("server down")

    loop, _, _ = make_loop(ctx, [boom])
    result = await loop.run("task")
    assert result.status == "error" and "server down" in result.summary


async def test_extra_parallel_calls_are_skipped_but_paired(
    ctx: ToolContext, workspace: Path
) -> None:
    (workspace / "a.txt").write_text("x\n")
    two = ModelResponse(
        "",
        [ToolCall("a", "read_file", {"path": "a.txt"}), ToolCall("b", "list_dir", {})],
        Usage(1, 1),
        "tool_calls",
    )
    loop, _, _ = make_loop(ctx, [two, finish()])
    await loop.run("task")
    tool_msgs = [m for m in loop.state.messages() if m.role == "tool"]
    assert len(tool_msgs) == 3 and "not executed" in tool_msgs[1].content
    assert_pairs_valid(loop.state.messages())


async def test_text_protocol_round_trip(ctx: ToolContext, workspace: Path) -> None:
    (workspace / "a.txt").write_text("hi\n")
    script: list[Step] = [
        text_response('ACTION: read_file\nARGS: {"path": "a.txt"}'),
        text_response('ACTION: finish\nARGS: {"summary": "read it"}'),
    ]
    loop, client, _ = make_loop(ctx, script, protocol="text")
    result = await loop.run("task")
    assert result.status == "finished" and result.summary == "read it"
    users = [m.content for m in client.calls[1] if m.role == "user"]
    assert any(c.startswith("Result of read_file") and "hi" in c for c in users)
    assert not any(m.role == "tool" for m in client.calls[1])


async def test_conversation_continues_across_runs(ctx: ToolContext) -> None:
    state = AgentState()
    loop, client, _ = make_loop(ctx, [text_response("first"), text_response("second")], state=state)
    await loop.run("one")
    await loop.run("two")
    texts = [m.content for m in client.calls[1]]
    assert "one" in texts and "first" in texts and "two" in texts


@pytest.mark.skipif(WIN, reason="uses a POSIX sleep and pid probe")
async def test_cancel_kills_process_and_keeps_transcript_valid(
    ctx: ToolContext, workspace: Path
) -> None:
    code = "import os,time; open('pid.txt','w').write(str(os.getpid())); time.sleep(60)"
    command = f"{shlex.quote(sys.executable)} -c {shlex.quote(code)}"
    loop, _, _ = make_loop(
        ctx, [tool_response("run_command", {"command": command}, "c1"), finish()]
    )
    task = asyncio.create_task(loop.run("task"))
    for _ in range(100):
        if (workspace / "pid.txt").exists() and (workspace / "pid.txt").read_text():
            break
        await asyncio.sleep(0.1)
    pid = int((workspace / "pid.txt").read_text())
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert_pairs_valid(loop.state.messages())
    assert "cancelled" in loop.state.messages()[-1].content
    deadline = time.monotonic() + 5
    while alive(pid) and time.monotonic() < deadline:
        await asyncio.sleep(0.1)
    assert not alive(pid)


# ----- permissions inside the loop -----
def engine(ctx: ToolContext, mode: Mode = Mode.ASK) -> PermissionEngine:
    return PermissionEngine(mode, ctx.jail, ctx.shell.name)


def edit_script(path: str = "a.txt") -> list[Step]:
    return [
        tool_response("read_file", {"path": path}, "c1"),
        tool_response("edit_file", {"path": path, "old": "one", "new": "two"}, "c2"),
        finish(),
    ]


async def test_approval_yes_runs_the_edit_and_shows_a_diff(
    ctx: ToolContext, workspace: Path
) -> None:
    (workspace / "a.txt").write_text("one\n")
    requests: list[ApprovalRequest] = []

    async def approver(req: ApprovalRequest) -> Literal["yes", "no", "always"]:
        requests.append(req)
        return "yes"

    loop, _, _ = make_loop(ctx, edit_script(), permissions=engine(ctx), approver=approver)
    await loop.run("task")
    assert (workspace / "a.txt").read_text() == "two\n"
    assert len(requests) == 1 and "-one" in requests[0].preview and "+two" in requests[0].preview


async def test_approval_no_blocks_the_edit_and_tells_the_model(
    ctx: ToolContext, workspace: Path
) -> None:
    (workspace / "a.txt").write_text("one\n")

    async def approver(req: ApprovalRequest) -> Literal["yes", "no", "always"]:
        return "no"

    loop, _, events = make_loop(ctx, edit_script(), permissions=engine(ctx), approver=approver)
    await loop.run("task")
    assert (workspace / "a.txt").read_text() == "one\n"
    outputs = [e.data["output"] for e in events if e.kind == "tool_result"]
    assert any("declined" in o for o in outputs)


async def test_no_approver_means_denied(ctx: ToolContext, workspace: Path) -> None:
    (workspace / "a.txt").write_text("one\n")
    loop, _, events = make_loop(ctx, edit_script(), permissions=engine(ctx))
    await loop.run("task")
    assert (workspace / "a.txt").read_text() == "one\n"
    outputs = [e.data["output"] for e in events if e.kind == "tool_result"]
    assert any("PERMISSION_DENIED" in o for o in outputs)


async def test_doomed_edit_never_asks_for_approval(ctx: ToolContext, workspace: Path) -> None:
    (workspace / "a.txt").write_text("nothing matching\n")
    asked: list[ApprovalRequest] = []

    async def approver(req: ApprovalRequest) -> Literal["yes", "no", "always"]:
        asked.append(req)
        return "yes"

    loop, _, events = make_loop(ctx, edit_script(), permissions=engine(ctx), approver=approver)
    await loop.run("task")
    assert asked == []
    assert any("EDIT_AMBIGUOUS" in e.data.get("output", "") for e in events)


async def test_plan_mode_denies_edits_without_asking(ctx: ToolContext, workspace: Path) -> None:
    (workspace / "a.txt").write_text("one\n")
    loop, _, events = make_loop(ctx, edit_script(), permissions=engine(ctx, Mode.PLAN))
    await loop.run("task")
    assert (workspace / "a.txt").read_text() == "one\n"
    assert any("plan mode" in e.data.get("output", "") for e in events)


async def test_auto_edit_applies_edits_without_asking(ctx: ToolContext, workspace: Path) -> None:
    (workspace / "a.txt").write_text("one\n")
    loop, _, _ = make_loop(ctx, edit_script(), permissions=engine(ctx, Mode.AUTO_EDIT))
    await loop.run("task")
    assert (workspace / "a.txt").read_text() == "two\n"


@pytest.mark.skipif(WIN, reason="uses POSIX touch")
async def test_always_skips_later_prompts_for_the_same_command(ctx: ToolContext) -> None:
    asked: list[str] = []

    async def approver(req: ApprovalRequest) -> Literal["yes", "no", "always"]:
        asked.append(req.summary)
        return "always"

    script: list[Step] = [
        tool_response("run_command", {"command": "touch one"}, "c1"),
        tool_response("run_command", {"command": "touch two"}, "c2"),
        finish(),
    ]
    loop, _, _ = make_loop(ctx, script, permissions=engine(ctx), approver=approver)
    await loop.run("task")
    assert len(asked) == 1
    assert (ctx.workspace / "one").exists() and (ctx.workspace / "two").exists()


class FakeSnapshots:
    def __init__(self) -> None:
        self.labels: list[str] = []

    def take(self, label: str) -> str | None:
        self.labels.append(label)
        return f"snap{len(self.labels)}"


async def test_snapshots_only_after_changing_steps(ctx: ToolContext, workspace: Path) -> None:
    (workspace / "a.txt").write_text("one\n")
    snaps = FakeSnapshots()
    loop, _, events = make_loop(
        ctx, edit_script(), permissions=engine(ctx, Mode.AUTO_EDIT), snapshots=snaps
    )
    await loop.run("fix it")
    assert snaps.labels == ["before: fix it", "step 2"]  # baseline, then the edit; not the read
    assert loop.state.baseline_snapshot == "snap1"
    steps = [e.data for e in events if e.kind == "step"]
    assert [s["snapshot"] for s in steps] == [None, "snap2", None]


async def test_read_only_commands_do_not_trigger_snapshots(ctx: ToolContext) -> None:
    snaps = FakeSnapshots()
    script: list[Step] = [tool_response("run_command", {"command": "echo hi"}, "c1"), finish()]
    loop, _, _ = make_loop(ctx, script, permissions=engine(ctx), snapshots=snaps)
    await loop.run("task")
    assert snaps.labels == []  # a read-only run costs no snapshot
    assert loop.state.baseline_snapshot is None


async def test_baseline_is_reset_by_a_later_read_only_run(
    ctx: ToolContext, workspace: Path
) -> None:
    (workspace / "a.txt").write_text("one\n")
    snaps = FakeSnapshots()
    state = AgentState()
    loop, _, _ = make_loop(
        ctx, edit_script() + [text_response("just chatting")],
        permissions=engine(ctx, Mode.AUTO_EDIT), snapshots=snaps, state=state,
    )  # fmt: skip
    await loop.run("edit it")
    assert state.baseline_snapshot == "snap1"
    await loop.run("what did you do?")
    assert state.baseline_snapshot is None  # /undo must not roll back the earlier task by accident
