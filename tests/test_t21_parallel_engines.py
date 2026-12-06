"""T21: parallel team workers, sandboxes, the Claude Code engine, and both harnesses together.

No real model and no real Claude: a routing fake client and a fake `claude` executable.
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any, Literal

import pytest

from pablo.agents.claude_code import (
    ClaudeSettings,
    claude_argv,
    claude_env,
    find_claude,
    parse_claude_output,
    run_claude_worker,
)
from pablo.agents.orchestrator import Orchestrator, parse_engines
from pablo.agents.sandbox import Sandbox
from pablo.evals.runner import apply_single_shot, comparison_configs, run_once
from pablo.evals.tasks import load_tasks
from pablo.harness import HarnessOptions
from pablo.memory.ledger import LedgerTask
from pablo.models.base import Message, ModelProfile, ModelResponse, ToolCall, Usage
from pablo.models.fake import FakeModelClient, text_response, tool_response
from pablo.runtime.loop import ApprovalRequest, Event
from pablo.safety.permissions import Mode, PermissionEngine
from pablo.tools.base import ToolContext

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="fake claude uses a shebang")
PROFILE = ModelProfile("fake", "http://x/v1", "m", context_window=8192)


# ---------------------------------------------------------------- helpers
class RoutingClient:
    """Answers by the SUBTASK in the worker prompt, so concurrent workers each get their own
    script. Records how many requests were in flight at once."""

    def __init__(self, plan: dict[str, Any], files: dict[str, str], delay: float = 0.2) -> None:
        self.profile = PROFILE
        self.plan = plan
        self.files = files  # subtask title -> file it writes
        self.delay = delay
        self.in_flight = 0
        self.peak = 0
        self.calls = 0

    def count_tokens(self, text: str) -> int:
        return max(1, len(text) // 4)

    async def complete(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        json_schema: dict[str, Any] | None = None,
    ) -> ModelResponse:
        self.calls += 1
        self.in_flight += 1
        self.peak = max(self.peak, self.in_flight)
        try:
            await asyncio.sleep(self.delay)
        finally:
            self.in_flight -= 1
        system = messages[0].content
        if "SUBTASK:" not in system:
            return text_response(json.dumps(self.plan))
        title = system.split("SUBTASK:", 1)[1].splitlines()[0].strip()
        path = self.files[title]
        wrote = any(m.role == "tool" for m in messages)
        if not wrote:
            call = ToolCall(f"w-{path}", "write_file", {"path": path, "content": f"{title}\n"})
            return ModelResponse("", [call], Usage(10, 10), "tool_calls")
        call = ToolCall(f"f-{path}", "finish", {"summary": f"wrote {path}"})
        return ModelResponse("", [call], Usage(10, 10), "tool_calls")


def three_independent_tasks() -> tuple[dict[str, Any], dict[str, str]]:
    plan = {
        "tasks": [
            {"id": "t1", "title": "make a", "depends_on": [], "check": "test -f a.txt"},
            {"id": "t2", "title": "make b", "depends_on": [], "check": "test -f b.txt"},
            {"id": "t3", "title": "make c", "depends_on": ["t1", "t2"], "check": "test -f c.txt"},
        ]
    }
    return plan, {"make a": "a.txt", "make b": "b.txt", "make c": "c.txt"}


def orchestrator(
    client: Any, ctx: ToolContext, events: list[Event] | None = None, **kw: Any
) -> Orchestrator:
    async def yes(req: ApprovalRequest) -> Literal["yes", "no", "always"]:
        return "yes"

    return Orchestrator(
        client, ctx, options=HarnessOptions(mode=Mode.AUTO_EDIT, max_steps=10),
        permissions=PermissionEngine(Mode.AUTO_EDIT, ctx.jail, ctx.shell.name),
        approver=kw.pop("approver", yes), observers=[events.append] if events is not None else [],
        state_dir=ctx.workspace / ".pablo", run_id="r_t21", **kw,
    )  # fmt: skip


def fake_claude(tmp: Path, behaviour: str, writes: dict[str, str] | None = None) -> Path:
    """A stand-in `claude` CLI. It logs its argv and cwd, edits files, prints a result object."""
    log = tmp / "claude-calls.jsonl"
    script = tmp / "claude"
    body = f"""#!{sys.executable}
import json, os, sys, time
from pathlib import Path
with open({str(log)!r}, "a") as fh:
    record = {{"argv": sys.argv[1:], "cwd": os.getcwd(), "env": sorted(os.environ)}}
    fh.write(json.dumps(record) + "\\n")
behaviour = {behaviour!r}
if behaviour == "write":
    for rel, text in {writes or {}!r}.items():
        p = Path(rel); p.parent.mkdir(parents=True, exist_ok=True); p.write_text(text)
    print(json.dumps({{"type": "result", "subtype": "success", "is_error": False, "num_turns": 3,
        "result": "changed the files", "usage": {{"input_tokens": 100, "output_tokens": 20,
        "cache_read_input_tokens": 50}}}}))
elif behaviour == "max_turns":
    print(json.dumps({{"type": "result", "subtype": "error_max_turns", "is_error": True,
        "num_turns": 30, "result": ""}}))
elif behaviour == "garbage":
    print("not json at all"); sys.exit(1)
elif behaviour == "slow":
    time.sleep(30)
"""
    script.write_text(body)
    script.chmod(0o755)
    return script


def claude_calls(tmp: Path) -> list[dict[str, Any]]:
    log = tmp / "claude-calls.jsonl"
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text().splitlines()]


# ---------------------------------------------------------------- parallel scheduling
async def test_independent_subtasks_run_at_the_same_time(ctx: ToolContext) -> None:
    plan, files = three_independent_tasks()
    client = RoutingClient(plan, files)
    events: list[Event] = []
    started = time.monotonic()
    result = await orchestrator(client, ctx, events, parallel=3).run("make three files")
    took = time.monotonic() - started
    assert result.status == "finished", result.summary
    assert all((ctx.workspace / f).exists() for f in ("a.txt", "b.txt", "c.txt"))
    assert client.peak == 2  # t1 and t2 together; t3 waits for both
    # 1 planner call + 3 tasks x 2 steps; t1/t2 overlap, so roughly 5 delays instead of 7
    if sys.platform != "win32":  # Windows CI starts processes slowly; the peak above is the proof
        assert took < 0.2 * 6.5
    starts = [e.data["task_id"] for e in events if e.kind == "task_start"]
    assert starts[-1] == "t3" and set(starts[:2]) == {"t1", "t2"}
    plan_event = next(e for e in events if e.kind == "plan")
    assert plan_event.data["parallel"] == 3 and plan_event.data["engines"] == ["pablo"]
    assert all(t.verified for t in result.tasks)


async def test_parallel_one_is_still_one_after_another(ctx: ToolContext) -> None:
    plan, files = three_independent_tasks()
    client = RoutingClient(plan, files, delay=0.01)
    result = await orchestrator(client, ctx, parallel=1).run("make three files")
    assert result.status == "finished" and client.peak == 1


async def test_parallel_workers_get_separate_step_ids(ctx: ToolContext) -> None:
    plan, files = three_independent_tasks()
    events: list[Event] = []
    await orchestrator(RoutingClient(plan, files, 0.05), ctx, events, parallel=3).run("go")
    steps = [(e.data.get("task_id"), e.data["step"]) for e in events if e.kind == "turn"]
    ids = [s for _, s in steps]
    assert len(ids) == len(set(ids)), steps  # no two workers ever share a step id


async def test_parallel_approvals_are_asked_one_at_a_time(ctx: ToolContext) -> None:
    plan = {
        "tasks": [
            {"id": "t1", "title": "make a", "depends_on": []},
            {"id": "t2", "title": "make b", "depends_on": []},
        ]
    }
    client = RoutingClient(plan, {"make a": "a.txt", "make b": "b.txt"}, delay=0.01)
    open_prompts = 0
    most = 0

    async def slow_person(req: ApprovalRequest) -> Literal["yes", "no", "always"]:
        nonlocal open_prompts, most
        open_prompts += 1
        most = max(most, open_prompts)
        await asyncio.sleep(0.05)
        open_prompts -= 1
        return "yes"

    orch = Orchestrator(
        client, ctx, options=HarnessOptions(mode=Mode.ASK, max_steps=10),
        permissions=PermissionEngine(Mode.ASK, ctx.jail, ctx.shell.name),
        approver=slow_person, parallel=2,
    )  # fmt: skip
    result = await orch.run("two files")
    assert result.status == "finished" and most == 1


async def test_a_failure_waits_for_running_tasks_then_reports(ctx: ToolContext) -> None:
    plan = {
        "tasks": [
            {"id": "t1", "title": "make a", "depends_on": [], "check": "exit 1"},
            {"id": "t2", "title": "make b", "depends_on": [], "check": "test -f b.txt"},
        ]
    }
    client = RoutingClient(plan, {"make a": "a.txt", "make b": "b.txt"}, delay=0.01)
    result = await orchestrator(client, ctx, parallel=2, max_attempts=1, max_replans=0).run("go")
    assert result.status == "failed" and "t1" in result.summary
    by_id = {t.id: t.status for t in result.tasks}
    assert by_id == {"t1": "failed", "t2": "done"}  # t2 was allowed to finish, not abandoned


async def test_cancel_stops_every_parallel_worker(ctx: ToolContext) -> None:
    plan, files = three_independent_tasks()
    client = RoutingClient(plan, files, delay=1)
    job = asyncio.create_task(orchestrator(client, ctx, parallel=3).run("go"))
    await asyncio.sleep(1.5)  # planner answered; t1 and t2 are mid-request
    job.cancel()
    with pytest.raises(asyncio.CancelledError):
        await job
    assert client.in_flight == 0
    data = json.loads((ctx.workspace / ".pablo" / "ledger.json").read_text())
    assert {t["status"] for t in data["tasks"]} == {"pending"}


def test_parse_engines() -> None:
    assert parse_engines("pablo") == ("pablo",)
    assert parse_engines("Pablo+Claude") == ("pablo", "claude")
    assert parse_engines("claude,pablo") == ("claude", "pablo")
    with pytest.raises(ValueError):
        parse_engines("gpt")
    with pytest.raises(ValueError):
        Orchestrator(
            FakeModelClient([]), ToolContext.create(Path.cwd()), options=HarnessOptions(),
            permissions=PermissionEngine(Mode.ASK, ToolContext.create(Path.cwd()).jail, "sh"),
            engines=("nope",),
        )  # fmt: skip


# ---------------------------------------------------------------- sandbox
def test_sandbox_copies_skips_state_and_finds_changes(workspace: Path) -> None:
    (workspace / "a.txt").write_text("one\n")
    (workspace / "sub").mkdir()
    (workspace / "sub" / "b.txt").write_text("two\n")
    (workspace / ".pablo").mkdir()
    (workspace / ".pablo" / "secret.json").write_text("{}")
    (workspace / "node_modules").mkdir()
    (workspace / "node_modules" / "x.js").write_text("x")
    box = Sandbox.create(workspace, "t1-pablo")
    try:
        assert (box.root / "sub" / "b.txt").read_text() == "two\n"
        assert not (box.root / ".pablo").exists() and not (box.root / "node_modules").exists()
        (box.root / "a.txt").write_text("ONE\n")
        (box.root / "sub" / "b.txt").unlink()
        (box.root / "c.txt").write_text("new\n")
        found = {(c.path, c.kind) for c in box.changes()}
        assert found == {("a.txt", "modified"), ("sub/b.txt", "deleted"), ("c.txt", "added")}
        assert (workspace / "a.txt").read_text() == "one\n"  # the real folder is untouched
    finally:
        box.cleanup()
    assert not box.root.exists()


async def test_sandbox_apply_asks_with_a_diff_and_respects_no(ctx: ToolContext) -> None:
    (ctx.workspace / "a.txt").write_text("one\n")
    (ctx.workspace / "keep.txt").write_text("keep\n")
    box = Sandbox.create(ctx.workspace)
    (box.root / "a.txt").write_text("two\n")
    (box.root / "keep.txt").write_text("changed\n")
    asked: list[ApprovalRequest] = []

    async def person(req: ApprovalRequest) -> Literal["yes", "no", "always"]:
        asked.append(req)
        return "no" if "keep.txt" in req.summary else "yes"

    perms = PermissionEngine(Mode.ASK, ctx.jail, ctx.shell.name)
    result = await box.apply_to(ctx, perms, person)
    box.cleanup()
    assert result.applied == ["a.txt"] and result.refused == ["keep.txt"] and not result.ok
    assert (ctx.workspace / "a.txt").read_text() == "two\n"
    assert (ctx.workspace / "keep.txt").read_text() == "keep\n"
    assert "-one" in asked[0].preview and "+two" in asked[0].preview


async def test_sandbox_apply_refuses_in_plan_mode_and_detects_conflicts(
    ctx: ToolContext,
) -> None:
    (ctx.workspace / "a.txt").write_text("one\n")
    box = Sandbox.create(ctx.workspace)
    (box.root / "a.txt").write_text("two\n")
    plan = PermissionEngine(Mode.PLAN, ctx.jail, ctx.shell.name)
    denied = await box.apply_to(ctx, plan, None)
    assert denied.refused == ["a.txt"] and (ctx.workspace / "a.txt").read_text() == "one\n"
    (ctx.workspace / "a.txt").write_text("someone else\n")  # changed after the copy was taken
    auto = PermissionEngine(Mode.AUTO_EDIT, ctx.jail, ctx.shell.name)
    clash = await box.apply_to(ctx, auto, None)
    box.cleanup()
    assert clash.conflicts == ["a.txt"]
    assert (ctx.workspace / "a.txt").read_text() == "someone else\n"


# ---------------------------------------------------------------- the Claude Code engine
def test_claude_argv_never_allows_shell_or_web() -> None:
    argv = claude_argv("claude", "do it", ClaudeSettings(model="sonnet", max_turns=7))
    allowed = argv[argv.index("--allowedTools") + 1]
    denied = argv[argv.index("--disallowedTools") + 1]
    assert "Bash" not in allowed and "Bash" in denied and "WebFetch" in denied
    assert argv[argv.index("--model") + 1] == "sonnet"
    assert argv[argv.index("--max-turns") + 1] == "7"
    assert argv[argv.index("--output-format") + 1] == "json"


def test_claude_env_passes_only_login_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_secret")
    env = claude_env()
    assert env["ANTHROPIC_API_KEY"] == "sk-ant-test" and "GITHUB_TOKEN" not in env


def test_parse_claude_output_variants() -> None:
    obj = {"type": "result", "subtype": "success", "result": "ok"}
    assert parse_claude_output(json.dumps(obj)) == obj
    assert parse_claude_output(json.dumps([{"type": "system"}, obj])) == obj
    assert parse_claude_output('{"type":"assistant"}\n' + json.dumps(obj)) == obj
    assert parse_claude_output("nope") is None


@posix_only
async def test_claude_worker_success_failure_and_missing(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    task = LedgerTask("t1", "create hello.txt", contract={"cmd": "test -f hello.txt"})
    exe = fake_claude(tmp_path, "write", {"hello.txt": "hi\n"})
    ok = await run_claude_worker(ClaudeSettings(executable=str(exe)), work, task, [], failure="x")
    assert ok.status == "finished" and ok.steps == 3 and (work / "hello.txt").exists()
    assert ok.usage.prompt_tokens == 150 and ok.usage.completion_tokens == 20
    call = claude_calls(tmp_path)[0]
    prompt = call["argv"][call["argv"].index("-p") + 1]
    assert "SUBTASK: create hello.txt" in prompt and "test -f hello.txt" in prompt
    assert "PREVIOUS ATTEMPT FAILED" in prompt and Path(call["cwd"]).resolve() == work.resolve()
    turns = fake_claude(tmp_path, "max_turns")
    out = await run_claude_worker(ClaudeSettings(executable=str(turns)), work, task, [])
    assert out.status == "budget"
    junk = fake_claude(tmp_path, "garbage")
    bad = await run_claude_worker(ClaudeSettings(executable=str(junk)), work, task, [])
    assert bad.status == "error" and "without a result" in bad.summary
    slow = fake_claude(tmp_path, "slow")
    late = await run_claude_worker(ClaudeSettings(executable=str(slow), timeout=1), work, task, [])
    assert late.status == "budget" and "did not finish" in late.summary
    missing = ClaudeSettings(executable=str(tmp_path / "no-such-claude"))
    assert find_claude(missing) is None
    gone = await run_claude_worker(missing, work, task, [])
    assert gone.status == "error" and "not installed" in gone.summary


# ---------------------------------------------------------------- both harnesses together
def never_finishes(n: int = 40) -> list[Any]:
    """A Pablo worker that only ever lists the folder (so it runs out of steps)."""
    return [tool_response("list_dir", {"path": "."}, f"l{i}") for i in range(n)]


@posix_only
async def test_claude_rescues_a_task_the_local_model_fails(
    ctx: ToolContext, tmp_path: Path
) -> None:
    exe = fake_claude(tmp_path, "write", {"out.txt": "done\n"})
    client = FakeModelClient(never_finishes(), PROFILE)
    events: list[Event] = []
    orch = orchestrator(
        client, ctx, events, engines=("pablo", "claude"), plan=False, task_steps=3,
        global_check="test -f out.txt", claude=ClaudeSettings(executable=str(exe)),
        max_attempts=1,
    )  # fmt: skip
    result = await orch.run("create out.txt")
    assert result.status == "finished", result.summary
    assert (ctx.workspace / "out.txt").read_text() == "done\n"
    per_engine = {e.data["engine"]: e.data for e in events if e.kind == "engine_result"}
    assert per_engine["claude"]["passed"] and per_engine["claude"]["chosen"]
    assert not per_engine["pablo"]["passed"] and not per_engine["pablo"]["chosen"]
    assert result.tasks[0].verified and result.tasks[0].result_summary.startswith("[claude]")
    # Claude worked in a copy, never in the real workspace
    assert Path(claude_calls(tmp_path)[0]["cwd"]).resolve() != ctx.workspace


@posix_only
async def test_local_model_rescues_when_claude_fails(ctx: ToolContext, tmp_path: Path) -> None:
    exe = fake_claude(tmp_path, "garbage")
    script = [
        tool_response("write_file", {"path": "out.txt", "content": "pablo\n"}, "w"),
        tool_response("finish", {"summary": "wrote it"}, "f"),
    ]
    events: list[Event] = []
    orch = orchestrator(
        FakeModelClient(script, PROFILE), ctx, events, engines=("pablo", "claude"), plan=False,
        global_check="test -f out.txt", claude=ClaudeSettings(executable=str(exe)),
        max_attempts=1,
    )  # fmt: skip
    result = await orch.run("create out.txt")
    assert result.status == "finished" and (ctx.workspace / "out.txt").read_text() == "pablo\n"
    chosen = [e.data["engine"] for e in events if e.kind == "engine_result" and e.data["chosen"]]
    assert chosen == ["pablo"]


@posix_only
async def test_when_both_pass_the_check_runs_once_per_engine_and_one_result_is_kept(
    ctx: ToolContext, tmp_path: Path
) -> None:
    exe = fake_claude(tmp_path, "write", {"out.txt": "claude\n"})
    script = [
        tool_response("write_file", {"path": "out.txt", "content": "pablo\n"}, "w"),
        tool_response("finish", {"summary": "wrote it"}, "f"),
    ]
    asked: list[ApprovalRequest] = []

    async def person(req: ApprovalRequest) -> Literal["yes", "no", "always"]:
        asked.append(req)
        return "yes"

    plan = {"tasks": [{"id": "t1", "title": "make out", "depends_on": [], "check": "true"}]}
    planner = FakeModelClient([text_response(json.dumps(plan))], PROFILE)
    orch = orchestrator(
        FakeModelClient(script, PROFILE), ctx, engines=("pablo", "claude"), approver=person,
        claude=ClaudeSettings(executable=str(exe)), planner_client=planner,
    )  # fmt: skip
    result = await orch.run("create out.txt")
    assert result.status == "finished"
    assert (ctx.workspace / "out.txt").read_text() == "claude\n"  # preferred on a tie
    checks = [r for r in asked if r.tool_name == "check command"]
    assert len(checks) == 1  # the planner's check was approved once, not once per engine


@posix_only
async def test_dual_engine_changes_still_need_approval_in_ask_mode(
    ctx: ToolContext, tmp_path: Path
) -> None:
    exe = fake_claude(tmp_path, "write", {"out.txt": "claude\n"})
    asked: list[ApprovalRequest] = []

    async def says_no(req: ApprovalRequest) -> Literal["yes", "no", "always"]:
        asked.append(req)
        return "no"

    orch = Orchestrator(
        FakeModelClient(never_finishes(), PROFILE), ctx,
        options=HarnessOptions(mode=Mode.ASK, max_steps=10),
        permissions=PermissionEngine(Mode.ASK, ctx.jail, ctx.shell.name), approver=says_no,
        engines=("pablo", "claude"), plan=False, task_steps=2, max_attempts=1,
        claude=ClaudeSettings(executable=str(exe)),
    )  # fmt: skip
    result = await orch.run("create out.txt")
    assert result.status == "failed" and not (ctx.workspace / "out.txt").exists()
    assert any(r.tool_name == "write_file" and "out.txt" in r.summary for r in asked)
    assert "not approved" in result.tasks[0].failure


# ---------------------------------------------------------------- evals
def test_single_shot_reply_is_applied_inside_the_folder_only(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "old.txt").write_text("x")
    reply = 'Sure! {"files": {"a.txt": "A", "../escape.txt": "no"}, "delete": ["old.txt"]}'
    status, summary = apply_single_shot(reply, ws)
    assert status == "finished" and (ws / "a.txt").read_text() == "A"
    assert not (ws / "old.txt").exists() and not (tmp_path / "escape.txt").exists()
    assert apply_single_shot("no json here", ws)[0] == "error"


def test_comparison_configs_add_claude_rows_only_when_available() -> None:
    names = [n for n, _, _ in comparison_configs(HarnessOptions(), claude=False)]
    assert names[0].startswith("LLM only") and "Pablo team, parallel" in names
    assert not any("Claude" in n for n in names)
    with_claude = comparison_configs(HarnessOptions(), claude=True)
    assert [o.engines for n, o, _ in with_claude if "Claude" in n] == [
        "claude", "pablo+claude", "pablo+claude",
    ]  # fmt: skip


async def test_eval_llm_only_baseline_runs_one_reply() -> None:
    task = next(t for t in load_tasks() if t.id == "fix_typo")
    content = task.files[next(iter(task.files))]
    rel = next(iter(task.files))
    solved = content
    for op in task.solution:
        if op["op"] == "replace":
            solved = solved.replace(op["old"], op["new"])
    reply = json.dumps({"files": {rel: solved}})
    record = await run_once(
        task, lambda p: FakeModelClient([text_response(reply)], p), PROFILE,
        HarnessOptions(tools=False),
    )  # fmt: skip
    assert record.passed and record.steps == 1


@posix_only
async def test_eval_with_both_engines_passes_when_only_claude_solves_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task = next(t for t in load_tasks() if t.id == "create_greeting")
    rel = next(op["path"] for op in task.solution if op["op"] == "write")
    content = next(op["content"] for op in task.solution if op["op"] == "write")
    exe = fake_claude(tmp_path, "write", {rel: content})
    monkeypatch.setenv("PABLO_CLAUDE_BIN", str(exe))
    record = await run_once(
        task, lambda p: FakeModelClient(never_finishes(), p), PROFILE,
        HarnessOptions(engines="pablo+claude"),
    )  # fmt: skip
    assert record.passed, record.failed_checks
    alone = await run_once(
        task, lambda p: FakeModelClient(never_finishes(), p), PROFILE, HarnessOptions()
    )
    assert not alone.passed  # the same local model alone does not solve it


# ---------------------------------------------------------------- CLI
@posix_only
def test_chat_with_claude_engine_and_doctor(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    import pablo.cli as cli
    from pablo.ui.theme import UIConfig

    exe = fake_claude(tmp_path, "write", {"note.txt": "from claude\n"})
    monkeypatch.setenv("PABLO_CLAUDE_BIN", str(exe))
    monkeypatch.setattr(cli, "make_client", lambda p: FakeModelClient([], p))
    try:
        out = CliRunner().invoke(
            cli.app,
            ["--plain", "chat", "-m", "m", "--engine", "claude", "--mode", "auto-edit",
             "--no-snapshots", "--workspace", str(workspace)],
            input="write a note\n/exit\n",
        ).output  # fmt: skip
        flat = " ".join(out.split())
        assert (workspace / "note.txt").read_text() == "from claude\n"
        assert "engine: claude" in flat and "claude: + passed" in flat and "kept" in flat
        doctor = CliRunner().invoke(cli.app, ["doctor", "--endpoint", "http://127.0.0.1:9/v1"])
        assert "claude: found at" in doctor.output  # the long path may wrap
    finally:
        cli.console.configure(UIConfig())


def test_claude_on_a_local_server_gets_no_anthropic_login(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-real")
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "oauth-real")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://somewhere.else")
    env = claude_env(ClaudeSettings(endpoint="http://localhost:11434/", model="qwen3:4b"))
    assert env["ANTHROPIC_BASE_URL"] == "http://localhost:11434"
    assert env["ANTHROPIC_AUTH_TOKEN"] == "ollama" and env["ANTHROPIC_API_KEY"] == ""
    assert "CLAUDE_CODE_OAUTH_TOKEN" not in env
    argv = claude_argv("claude", "x", ClaudeSettings(endpoint="http://localhost:11434", model="m"))
    assert argv[argv.index("--model") + 1] == "m"


@posix_only
@pytest.mark.parametrize(
    ("endpoint", "prefer", "winner"),
    [(None, None, "claude"), ("http://localhost:11434", None, "pablo"),
     ("http://localhost:11434", "claude", "claude"), (None, "pablo", "pablo")],
)  # fmt: skip
async def test_tie_break_follows_the_backend_unless_told(
    ctx: ToolContext, tmp_path: Path, endpoint: str | None, prefer: str | None, winner: str
) -> None:
    exe = fake_claude(tmp_path, "write", {"out.txt": "claude\n"})
    script = [
        tool_response("write_file", {"path": "out.txt", "content": "pablo\n"}, "w"),
        tool_response("finish", {"summary": "wrote it"}, "f"),
    ]
    orch = orchestrator(
        FakeModelClient(script, PROFILE), ctx, engines=("pablo", "claude"), plan=False,
        claude=ClaudeSettings(executable=str(exe), endpoint=endpoint), prefer=prefer,
    )  # fmt: skip
    assert (await orch.run("create out.txt")).status == "finished"
    assert (ctx.workspace / "out.txt").read_text() == f"{winner}\n"
