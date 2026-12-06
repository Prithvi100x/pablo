from __future__ import annotations

import asyncio
import json
import shutil
import sys
from pathlib import Path
from typing import Literal

import pytest

from pablo.agents.orchestrator import Orchestrator
from pablo.agents.planner import fallback_plan, make_plan, parse_plan
from pablo.agents.receipts import audit, load_receipts
from pablo.harness import HarnessOptions
from pablo.memory.ledger import Ledger, LedgerTask, validate_plan
from pablo.models.base import ModelProfile
from pablo.models.fake import FakeModelClient, Step, text_response, tool_response
from pablo.runtime.loop import ApprovalRequest, Event
from pablo.safety.permissions import Mode, PermissionEngine
from pablo.tools.base import ToolContext

WIN = sys.platform == "win32"
needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")


def plan_json(*tasks: dict[str, object]) -> str:
    return json.dumps({"tasks": list(tasks)})


def finish(summary: str = "done", call_id: str = "f") -> object:
    return tool_response("finish", {"summary": summary}, call_id)


class Snaps:
    def __init__(self) -> None:
        self.labels: list[str] = []
        self.restored: list[str] = []

    def take(self, label: str) -> str | None:
        self.labels.append(label)
        return f"snap{len(self.labels)}"

    def restore(self, ref: str) -> bool:
        self.restored.append(ref)
        return True

    def diff_stat(self, ref: str) -> str:
        return " a.txt | 1 +"


def team(
    ctx: ToolContext,
    script: list[Step],
    *,
    approve: Literal["yes", "no", "always"] | None = "yes",
    mode: Mode = Mode.AUTO_EDIT,
    events: list[Event] | None = None,
    **kwargs: object,
) -> tuple[Orchestrator, FakeModelClient, list[ApprovalRequest]]:
    client = FakeModelClient(script, ModelProfile("fake", "http://x/v1", "m", context_window=8192))
    asked: list[ApprovalRequest] = []

    async def approver(req: ApprovalRequest) -> Literal["yes", "no", "always"]:
        asked.append(req)
        assert approve is not None
        return approve

    orch = Orchestrator(
        client,
        ctx,
        options=HarnessOptions(mode=mode, max_steps=10),
        permissions=PermissionEngine(mode, ctx.jail, ctx.shell.name),
        approver=approver if approve else None,
        observers=[events.append] if events is not None else [],
        state_dir=ctx.workspace / ".pablo",
        run_id="r_test",
        **kwargs,  # type: ignore[arg-type]
    )
    return orch, client, asked


# ---------- plan validation, parsing, ledger ----------
def test_validate_plan_rules() -> None:
    ok = [LedgerTask("a", "first"), LedgerTask("b", "second", ["a"])]
    assert validate_plan(ok) is None
    assert "cycle" in (
        validate_plan([LedgerTask("a", "x", ["b"]), LedgerTask("b", "y", ["a"])]) or ""
    )
    assert "unknown" in (validate_plan([LedgerTask("a", "x", ["zzz"])]) or "")
    assert "unique" in (validate_plan([LedgerTask("a", "x"), LedgerTask("a", "y")]) or "")
    assert "1 to" in (validate_plan([LedgerTask(str(i), "t") for i in range(12)]) or "")
    assert validate_plan([]) is not None
    assert validate_plan([LedgerTask("n", "x", ["old"])], done_ids={"old"}) is None
    assert "reuses" in (validate_plan([LedgerTask("old", "x")], done_ids={"old"}) or "")


def test_parse_plan_variants() -> None:
    good = plan_json({"id": "t1", "title": "make file", "depends_on": [], "check": "pytest -q"})
    tasks = parse_plan("Sure! " + good + " done", set())
    assert tasks and tasks[0].contract == {"cmd": "pytest -q", "expect_exit": 0, "trusted": False}
    bare = parse_plan(
        '[{"title": "only title"}, {"id": "x", "title": "second", "depends_on": ["t1"]}]', set()
    )
    assert bare and [t.id for t in bare] == ["t1", "x"]
    assert parse_plan("no json here", set()) is None
    assert parse_plan(plan_json({"id": "a", "title": "x", "depends_on": ["a"]}), set()) is None
    assert parse_plan('{"tasks": [{"id": "a"}]}', set()) is None  # no title


async def test_make_plan_falls_back_on_garbage_and_errors() -> None:
    client = FakeModelClient([text_response("I think you should just do it")])
    tasks, fallback, _ = await make_plan(client, "build the thing", "", global_check="make test")
    assert fallback and len(tasks) == 1 and tasks[0].contract and tasks[0].contract["trusted"]

    def boom(messages: object) -> object:
        raise RuntimeError("server down")

    tasks, fallback, _ = await make_plan(FakeModelClient([boom]), "goal", "")  # type: ignore[list-item]
    assert fallback and tasks[0].title == "goal"
    assert fallback_plan("x" * 500, None)[0].title == "x" * 200


async def test_replan_ids_are_prefixed_and_remapped() -> None:
    reply = plan_json(
        {"id": "t1", "title": "a", "depends_on": []},
        {"id": "t2", "title": "b", "depends_on": ["t1"]},
    )
    done = [LedgerTask("t1", "already", status="done")]
    tasks, fallback, _ = await make_plan(
        FakeModelClient([text_response(reply.replace('"t1"', '"n1"').replace('"t2"', '"n2"'))]),
        "goal", "", done=done, id_prefix="r1_",
    )  # fmt: skip
    assert not fallback and [t.id for t in tasks] == ["r1_n1", "r1_n2"]
    assert tasks[1].depends_on == ["r1_n1"]


def test_ledger_ready_save_load_and_replace(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / ".pablo" / "ledger.json")
    ledger.tasks = [LedgerTask("a", "A"), LedgerTask("b", "B", ["a"]), LedgerTask("c", "C")]
    assert [t.id for t in ledger.ready()] == ["a", "c"]
    ledger.tasks[0].status = "done"
    assert [t.id for t in ledger.ready()] == ["b", "c"] and not ledger.all_done()
    ledger.save()
    again = Ledger.load(ledger.path)  # type: ignore[arg-type]
    assert [t.status for t in again.tasks] == ["done", "pending", "pending"]
    again.replace_remaining([LedgerTask("n", "new")])
    assert [t.id for t in again.tasks] == ["a", "n"]
    assert (tmp_path / ".pablo" / ".gitignore").exists()


# ---------- orchestrator ----------
async def test_two_dependent_tasks_with_handoff_and_receipts(
    ctx: ToolContext, workspace: Path
) -> None:
    plan = plan_json(
        {"id": "t1", "title": "create a.txt", "depends_on": [], "check": "exit 0"},
        {"id": "t2", "title": "create b.txt", "depends_on": ["t1"], "check": "exit 0"},
    )
    script: list[Step] = [
        text_response(plan),
        tool_response("write_file", {"path": "a.txt", "content": "a\n"}, "w1"),
        finish("made a.txt", "f1"),
        tool_response("write_file", {"path": "b.txt", "content": "b\n"}, "w2"),
        finish("made b.txt", "f2"),
    ]
    events: list[Event] = []
    orch, client, asked = team(ctx, script, events=events)
    result = await orch.run("make two files")
    assert result.status == "finished", result.summary
    assert (workspace / "a.txt").exists() and (workspace / "b.txt").exists()
    assert [t.status for t in result.tasks] == ["done", "done"] and all(
        t.verified for t in result.tasks
    )
    assert [t.files_touched for t in result.tasks] == [["a.txt"], ["b.txt"]]
    assert (
        len(asked) == 2 and "planner proposed" in asked[0].reason
    )  # untrusted checks need approval
    # the second worker saw a short handoff from the first, in a fresh context
    second_worker_system = client.calls[3][0].content
    assert "EARLIER SUBTASKS" in second_worker_system and "made a.txt" in second_worker_system
    assert all(m.content != "make two files" for m in client.calls[3])
    kinds = [e.kind for e in events]
    assert (
        kinds.index("plan")
        < kinds.index("task_start")
        < kinds.index("verdict")
        < kinds.index("orch_done")
    )
    receipts = load_receipts(workspace / ".pablo")
    assert [r["task_id"] for r in receipts] == ["t1", "t2"]
    assert receipts[0]["verdict"]["verified"] and receipts[0]["files_touched"] == ["a.txt"]
    assert (
        (workspace / ".pablo" / "receipts" / "r_test-t1-a1.md").read_text().startswith("# Receipt")
    )
    ledger = Ledger.load(workspace / ".pablo" / "ledger.json")
    assert ledger.all_done()


async def test_failed_check_retries_with_the_failure_then_gives_up(
    ctx: ToolContext, workspace: Path
) -> None:
    plan = plan_json({"id": "t1", "title": "do it", "depends_on": [], "check": "exit 1"})
    script: list[Step] = [text_response(plan)]
    script += [finish("tried", "f1"), finish("tried again", "f2")]
    orch, client, _ = team(ctx, script, max_attempts=2, max_replans=0)
    result = await orch.run("goal")
    assert result.status == "failed" and "t1 failed" in result.summary
    assert result.tasks[0].status == "failed" and result.tasks[0].attempts == 2
    retry_prompt = [m.content for m in client.calls[2] if m.role == "user"][0]
    assert "previous attempt failed" in retry_prompt and "exit 1" in retry_prompt
    receipts = load_receipts(workspace / ".pablo")
    assert [r["attempt"] for r in receipts] == [1, 2] and not receipts[0]["verdict"]["passed"]


async def test_one_replan_after_a_failed_task_can_recover(
    ctx: ToolContext, workspace: Path
) -> None:
    first = plan_json({"id": "t1", "title": "hard way", "depends_on": [], "check": "exit 1"})
    second = plan_json({"id": "x", "title": "easy way", "depends_on": [], "check": "exit 0"})
    script: list[Step] = [
        text_response(first),
        finish("no luck", "f1"),
        text_response(second),
        finish("ok", "f2"),
    ]
    events: list[Event] = []
    orch, _, _ = team(ctx, script, max_attempts=1, max_replans=1, events=events)
    result = await orch.run("goal")
    assert result.status == "finished"
    assert [t.id for t in result.tasks] == ["r1_x"] and "replan" in [e.kind for e in events]


async def test_worker_that_never_finishes_fails_verification(ctx: ToolContext) -> None:
    plan = plan_json({"id": "t1", "title": "x", "depends_on": [], "check": "exit 0"})
    # three replies that are not tool calls: workers must call finish()
    script: list[Step] = [text_response(plan)] + [text_response("hmm")] * 12
    orch, _, _ = team(ctx, script, max_attempts=1, max_replans=0)
    result = await orch.run("goal")
    assert result.status == "failed" and "did not finish" in result.tasks[0].failure


async def test_check_that_is_not_approved_is_never_run(ctx: ToolContext, workspace: Path) -> None:
    marker = "touch ran.txt" if not WIN else "New-Item ran.txt"
    plan = plan_json({"id": "t1", "title": "x", "depends_on": [], "check": marker})
    orch, _, asked = team(
        ctx, [text_response(plan), finish()], approve="no", max_attempts=1, max_replans=0
    )
    result = await orch.run("goal")
    assert result.status == "failed" and "not approved" in result.tasks[0].failure
    assert len(asked) == 1 and not (workspace / "ran.txt").exists()


async def test_dangerous_check_is_refused_without_asking(ctx: ToolContext) -> None:
    plan = plan_json({"id": "t1", "title": "x", "depends_on": [], "check": "sudo rm -rf /"})
    orch, _, asked = team(ctx, [text_response(plan), finish()], max_attempts=1, max_replans=0)
    result = await orch.run("goal")
    assert result.status == "failed" and asked == []


async def test_non_interactive_team_cannot_run_untrusted_checks(ctx: ToolContext) -> None:
    plan = plan_json({"id": "t1", "title": "x", "depends_on": [], "check": "exit 0"})
    orch, _, _ = team(
        ctx, [text_response(plan), finish()], approve=None, max_attempts=1, max_replans=0
    )
    assert (await orch.run("goal")).status == "failed"


async def test_users_global_check_is_trusted_and_verifies_the_end(ctx: ToolContext) -> None:
    orch, _, asked = team(
        ctx, [text_response("not a plan"), finish("did it")], approve=None, global_check="exit 0"
    )
    result = await orch.run("goal")
    assert result.status == "finished" and asked == [] and result.tasks[0].verified


@pytest.mark.skipif(WIN, reason="uses POSIX test -f")
async def test_global_check_failure_triggers_one_fix_task(
    ctx: ToolContext, workspace: Path
) -> None:
    plan = plan_json({"id": "t1", "title": "forget the file", "depends_on": []})
    script: list[Step] = [
        text_response(plan),
        finish("forgot"),
        tool_response("write_file", {"path": "out.txt", "content": "x\n"}, "w"),
        finish("fixed"),
    ]
    orch, _, _ = team(ctx, script, approve=None, global_check="test -f out.txt")
    result = await orch.run("goal")
    assert result.status == "finished" and (workspace / "out.txt").exists()
    assert result.tasks[-1].id == "fix1"


async def test_overall_step_budget_stops_the_team(ctx: ToolContext) -> None:
    plan = plan_json(
        {"id": "t1", "title": "a", "depends_on": []},
        {"id": "t2", "title": "b", "depends_on": ["t1"]},
    )
    script: list[Step] = [text_response(plan), finish("a", "f1"), finish("b", "f2")]
    orch, _, _ = team(ctx, script, approve=None, total_steps=1)
    result = await orch.run("goal")
    assert result.status == "budget" and result.tasks[1].status == "pending"


async def test_clean_retry_restores_the_snapshot_and_varies_temperature(ctx: ToolContext) -> None:
    plan = plan_json({"id": "t1", "title": "x", "depends_on": [], "check": "exit 1"})
    snaps = Snaps()
    orch, client, _ = team(
        ctx, [text_response(plan), finish(), finish(), finish()], snapshots=snaps,
        max_attempts=3, max_replans=0, clean_retry=True, vary_temperature=True,
    )  # fmt: skip
    seen: list[float] = []
    original = client.complete

    async def spy(*args: object, **kwargs: object):  # type: ignore[no-untyped-def]
        seen.append(client.profile.temperature)
        return await original(*args, **kwargs)  # type: ignore[arg-type]

    client.complete = spy  # type: ignore[method-assign]
    await orch.run("goal")
    assert snaps.restored == ["snap1", "snap1"]  # restored before attempts 2 and 3, not before 1
    assert seen[0] == 0.2 and seen[-1] > seen[1]  # planner, then rising temperature per attempt
    assert client.profile.temperature == 0.2  # and put back afterwards


async def test_cancelling_leaves_the_ledger_resumable(ctx: ToolContext, workspace: Path) -> None:
    plan = plan_json({"id": "t1", "title": "x", "depends_on": []})

    async def slow(messages: object) -> object:
        await asyncio.sleep(30)
        return finish()

    def slow_step(messages: object) -> object:
        raise asyncio.CancelledError

    orch, _, _ = team(ctx, [text_response(plan), slow_step], approve=None)  # type: ignore[list-item]
    with pytest.raises(asyncio.CancelledError):
        await orch.run("goal")
    assert Ledger.load(workspace / ".pablo" / "ledger.json").tasks[0].status == "pending"


# ---------- audit ----------
async def test_audit_reports_ok_regressed_unverified_failed_and_missing(
    ctx: ToolContext, workspace: Path
) -> None:
    plan = plan_json(
        {"id": "t1", "title": "good", "depends_on": [], "check": "exit 0"},
        {"id": "t2", "title": "no check", "depends_on": []},
    )
    script: list[Step] = [
        text_response(plan),
        tool_response("write_file", {"path": "a.txt", "content": "a\n"}, "w"),
        finish(),
        finish(),
    ]
    orch, _, _ = team(ctx, script)
    await orch.run("goal")
    rows = {r.receipt.split("/")[1][:2]: r for r in await audit(workspace / ".pablo", ctx)}
    assert rows["t1"].status == "ok" and rows["t2"].status == "unverified"

    path = workspace / ".pablo" / "receipts" / "r_test-t1-a1.json"
    data = json.loads(path.read_text())
    data["contract"]["cmd"] = "exit 3"  # the proof no longer holds
    path.write_text(json.dumps(data))
    assert (await audit(workspace / ".pablo", ctx))[0].status == "regressed"
    data["contract"]["cmd"] = "exit 0"
    data["files_touched"] = ["gone.txt"]
    path.write_text(json.dumps(data))
    assert (await audit(workspace / ".pablo", ctx))[0].status == "files-missing"
    data["verdict"]["passed"] = False
    path.write_text(json.dumps(data))
    assert (await audit(workspace / ".pablo", ctx))[0].status == "failed-earlier"
