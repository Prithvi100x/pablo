from __future__ import annotations

import http.server
import json
import re
import shutil
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from test_t15_calibrate import SimulatedModel
from typer.testing import CliRunner

import pablo.cli as cli
from pablo.models.base import Message, ModelProfile, ModelResponse, ToolCall, Usage
from pablo.models.fake import FakeModelClient, Step, text_response, tool_response

runner = CliRunner()
needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")


def invoke(workspace: Path, *args: str, input: str | None = None):  # type: ignore[no-untyped-def]
    return runner.invoke(cli.app, [*args, "--workspace", str(workspace)], input=input)


def use(monkeypatch: pytest.MonkeyPatch, factory: Any) -> list[ModelProfile]:
    seen: list[ModelProfile] = []

    def make(profile: ModelProfile) -> Any:
        seen.append(profile)
        return factory(profile)

    monkeypatch.setattr(cli, "make_client", make)
    return seen


def scripted(*script: Step):  # type: ignore[no-untyped-def]
    return lambda profile: FakeModelClient(list(script), profile)


def fin(summary: str = "done", cid: str = "f") -> object:
    return tool_response("finish", {"summary": summary}, cid)


EDIT_SCRIPT: list[Step] = [
    tool_response("read_file", {"path": "a.txt"}, "c1"),
    tool_response("edit_file", {"path": "a.txt", "old": "one", "new": "two"}, "c2"),
    fin(),  # type: ignore[list-item]
]


# ---------- pablo check ----------
def test_check_offline_passes_and_says_so(workspace: Path) -> None:
    result = invoke(workspace, "check")
    assert result.exit_code == 0, result.output
    assert "Pablo works on this computer" in result.output and "0 failed" in result.output
    assert "Agent loop completes a task" in result.output and "pablo check --model" in result.output


def test_check_with_unreachable_model_server_gives_a_tip(workspace: Path) -> None:
    result = invoke(workspace, "check", "-m", "x", "--endpoint", "http://127.0.0.1:9/v1")
    assert result.exit_code == 1
    assert "Model server reachable" in result.output and "Open the Ollama app" in result.output


class Server(http.server.BaseHTTPRequestHandler):
    models = ["live-model"]

    def do_GET(self) -> None:
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps({"data": [{"id": m} for m in type(self).models]}).encode())

    def log_message(self, *args: object) -> None:
        pass


@pytest.fixture
def server() -> Iterator[str]:
    Server.models = ["live-model"]
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Server)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}/v1"
    httpd.shutdown()


class LiveModel:
    """Answers every live check correctly."""

    def __init__(self, profile: ModelProfile, context_ok: bool = True) -> None:
        self.profile, self.context_ok = profile, context_ok

    def count_tokens(self, text: str) -> int:
        return max(1, len(text) // 4)

    async def complete(
        self, messages: list[Message], tools: Any = None, json_schema: Any = None
    ) -> ModelResponse:
        user = messages[-1].content
        if user == "Reply with just the word: pong":
            return ModelResponse("pong", [], Usage(5, 1), "stop")
        if "secret code word" in user:
            found = re.search(r"secret code word is (\S+?)\.", user)
            text = found.group(1) if (found and self.context_ok) else "unknown"
            return ModelResponse(text, [], Usage(5, 2), "stop")
        if user == "Read the file README.md.":
            call = ToolCall("c", "read_file", {"path": "README.md"})
            return ModelResponse("", [call], Usage(5, 5), "tool_calls")
        if any(m.role == "tool" for m in messages):
            call = ToolCall("f", "finish", {"summary": "created"})
        else:
            call = ToolCall("w", "write_file", {"path": "hello.txt", "content": "pablo\n"})
        return ModelResponse("", [call], Usage(5, 5), "tool_calls")


def test_check_live_model_passes_every_check(
    monkeypatch: pytest.MonkeyPatch, workspace: Path, server: str
) -> None:
    use(monkeypatch, lambda p: LiveModel(p))
    result = invoke(workspace, "check", "-m", "live-model", "--endpoint", server)
    assert result.exit_code == 0, result.output
    expected = (
        "Model server reachable",
        "Model is installed",
        "Model answers",
        "Tool calling (native mode)",
        "Context window (3.5k tokens)",
        "Real task: create a file",
    )
    for line in expected:
        assert line in result.output
    assert "0 failed" in result.output and "0 warnings" in result.output


def test_check_warns_about_a_small_context_window(
    monkeypatch: pytest.MonkeyPatch, workspace: Path, server: str
) -> None:
    use(monkeypatch, lambda p: LiveModel(p, context_ok=False))
    result = invoke(workspace, "check", "-m", "live-model", "--endpoint", server)
    assert result.exit_code == 0  # a warning, not a failure
    assert "1 warnings" in result.output and "OLLAMA_CONTEXT_LENGTH" in " ".join(
        result.output.split()
    )


def test_check_reports_a_model_that_is_not_installed(
    monkeypatch: pytest.MonkeyPatch, workspace: Path, server: str
) -> None:
    use(monkeypatch, lambda p: LiveModel(p))
    result = invoke(workspace, "check", "-m", "other-model", "--endpoint", server)
    assert result.exit_code == 1 and "ollama pull other-model" in result.output


def test_check_reports_a_model_that_cannot_do_the_task(
    monkeypatch: pytest.MonkeyPatch, workspace: Path, server: str
) -> None:
    class Chatty(LiveModel):
        async def complete(self, messages, tools=None, json_schema=None):  # type: ignore[no-untyped-def]
            if messages[-1].content.startswith(("Read the file", "Create a file")):
                return ModelResponse("Sure, happy to help!", [], Usage(5, 5), "stop")
            return await super().complete(messages, tools, json_schema)

    use(monkeypatch, lambda p: Chatty(p))
    result = invoke(workspace, "check", "-m", "live-model", "--endpoint", server)
    assert result.exit_code == 1 and "pablo calibrate" in " ".join(result.output.split())


# ---------- pablo calibrate ----------
def test_calibrate_saves_a_profile_that_run_then_uses(
    monkeypatch: pytest.MonkeyPatch, workspace: Path
) -> None:
    use(monkeypatch, lambda p: SimulatedModel(5000, native=False, json_ok=True, text_ok=False))
    result = invoke(workspace, "calibrate", "-m", "tiny:3b", "--quick")
    assert result.exit_code == 0, result.output
    assert (
        "best mode" in result.output
        and "json" in result.output
        and "usable context" in result.output
    )
    toml = (workspace / ".pablo" / "profiles.toml").read_text()
    assert '["tiny:3b"]' in toml and 'tool_protocol = "json"' in toml
    assert (
        (workspace / ".pablo" / "model-cards" / "tiny_3b.md").read_text().startswith("# Model card")
    )
    seen = use(monkeypatch, scripted(text_response("hi")))
    assert (
        invoke(workspace, "run", "hello", "--profile", "tiny:3b", "--no-snapshots").exit_code == 0
    )
    assert seen[0].tool_protocol == "json" and seen[0].constrained_decoding


def test_calibrate_no_save_and_warnings(monkeypatch: pytest.MonkeyPatch, workspace: Path) -> None:
    use(monkeypatch, lambda p: SimulatedModel(300))
    result = invoke(workspace, "calibrate", "-m", "m", "--quick", "--no-save")
    assert result.exit_code == 0 and "warning" in result.output
    assert not (workspace / ".pablo" / "profiles.toml").exists()


# ---------- pablo eval ----------
def test_eval_list_and_filters(workspace: Path) -> None:
    listing = invoke(workspace, "eval", "--list")
    assert "create_greeting" in listing.output and "multi_file_total" in listing.output
    easy = invoke(workspace, "eval", "--list", "--tier", "easy")
    assert "create_greeting" in easy.output and "fix_failing_test" not in easy.output
    assert "unknown task ids" in invoke(workspace, "eval", "-m", "m", "--tasks", "nope").output


GREETING: list[Step] = [
    tool_response("write_file", {"path": "greeting.txt", "content": "Hello, Pablo!\n"}, "w"),
    fin(),  # type: ignore[list-item]
]


def test_eval_runs_and_saves_results(monkeypatch: pytest.MonkeyPatch, workspace: Path) -> None:
    use(monkeypatch, scripted(*GREETING))
    result = invoke(workspace, "eval", "-m", "m", "--tasks", "create_greeting", "--runs", "2")
    assert result.exit_code == 0, result.output
    assert "Pass rate" in result.output and "100%" in result.output and "2/2" in result.output
    saved = list((workspace / ".pablo" / "evals").glob("*.json"))
    assert len(saved) == 1 and json.loads(saved[0].read_text())["summary"]["runs"] == 2


def test_eval_ablation_and_team_tables(monkeypatch: pytest.MonkeyPatch, workspace: Path) -> None:
    use(monkeypatch, scripted(*GREETING))
    result = invoke(
        workspace, "eval", "-m", "m", "--tasks", "create_greeting", "--runs", "1", "--ablate"
    )
    assert result.exit_code == 0, result.output
    for name in ("full harness", "no context builder", "no repair loop", "no notes or repo map"):
        assert name in result.output


# ---------- context glass, rewind, fork, diff-run ----------
def last_run_id(workspace: Path) -> str:
    return sorted((workspace / ".pablo" / "sessions").glob("r_*.jsonl"))[-1].stem


def run_edit_task(monkeypatch: pytest.MonkeyPatch, workspace: Path, *extra: str) -> str:
    (workspace / "a.txt").write_text("one\n")
    use(monkeypatch, scripted(*EDIT_SCRIPT))
    result = invoke(workspace, "run", "change one to two", "-m", "m", "--mode", "auto-edit", *extra)
    assert result.exit_code == 0, result.output
    return last_run_id(workspace)


def test_context_command_shows_what_the_model_saw(
    monkeypatch: pytest.MonkeyPatch, workspace: Path
) -> None:
    run_edit_task(monkeypatch, workspace, "--no-snapshots")
    out = invoke(workspace, "context").output
    assert "Step 3" in out and "system" in out and "task" in out and "recent" in out
    step_two = invoke(workspace, "context", "--step", "2", "--text").output
    assert "Step 2" in step_two and "change one to two" in step_two and "You are PABLO" in step_two
    assert "no step 9" in invoke(workspace, "context", "--step", "9").output.replace("\n", " ")


@needs_git
def test_rewind_restores_files_to_any_step(
    monkeypatch: pytest.MonkeyPatch, workspace: Path
) -> None:
    run_id = run_edit_task(monkeypatch, workspace)
    assert (workspace / "a.txt").read_text() == "two\n"
    (workspace / "a.txt").write_text("junk\n")
    assert invoke(workspace, "rewind", run_id, "--step", "2").exit_code == 0
    assert (workspace / "a.txt").read_text() == "two\n"
    assert invoke(workspace, "rewind", "--step", "1").exit_code == 0
    assert (workspace / "a.txt").read_text() == "one\n"
    assert invoke(workspace, "rewind", "--step", "1", "r_nope").exit_code == 2


@needs_git
def test_fork_continues_from_a_step_and_diff_run_compares(
    monkeypatch: pytest.MonkeyPatch, workspace: Path
) -> None:
    first = run_edit_task(monkeypatch, workspace)
    other: list[Step] = [
        tool_response("read_file", {"path": "a.txt"}, "k1"),
        tool_response("edit_file", {"path": "a.txt", "old": "one", "new": "FORKED"}, "k2"),
        fin("forked answer", "k3"),  # type: ignore[list-item]
    ]
    seen = use(monkeypatch, scripted(*other))
    result = invoke(
        workspace,
        "fork",
        "do it your way",
        "--step",
        "1",
        "--model",
        "other-model",
        "--mode",
        "auto-edit",
    )
    assert result.exit_code == 0, result.output
    assert "Forked" in result.output and seen[-1].model == "other-model"
    assert (workspace / "a.txt").read_text() == "FORKED\n"
    ids = sorted(p.stem for p in (workspace / ".pablo" / "sessions").glob("r_*.jsonl"))
    second = next(i for i in ids if i != first)
    meta = json.loads(
        (workspace / ".pablo" / "sessions" / f"{second}.jsonl").read_text().splitlines()[0]
    )
    assert meta["forked_from"] == first and meta["forked_at_step"] == 1
    diff = invoke(workspace, "diff-run", first, second)
    assert diff.exit_code == 0 and "first differ at step 2" in " ".join(diff.output.split())
    same = invoke(workspace, "diff-run", first, first)
    assert "identical" in same.output


def test_unknown_session_references_are_clear_errors(workspace: Path) -> None:
    assert "no single saved session" in " ".join(
        invoke(workspace, "context", "r_nope").output.split()
    )
    assert invoke(workspace, "rewind", "--step", "1").exit_code == 2
    assert invoke(workspace, "diff-run", "x", "y").exit_code == 2


# ---------- team mode and audit ----------
def team_script() -> list[Step]:
    return [
        text_response("not a json plan"),
        tool_response("write_file", {"path": "out.txt", "content": "done\n"}, "w"),
        fin("wrote out.txt"),  # type: ignore[list-item]
    ]


def test_team_run_writes_receipts_and_audit_checks_them(
    monkeypatch: pytest.MonkeyPatch, workspace: Path
) -> None:
    use(monkeypatch, scripted(*team_script()))
    result = invoke(workspace, "run", "write out.txt", "-m", "m", "--team", "--mode", "auto-edit",
                    "--check", "exit 0", "--non-interactive", "--no-snapshots")  # fmt: skip
    assert result.exit_code == 0, result.output
    assert (
        "PLAN" in result.output
        and "passed (verified)" in result.output
        and "team: finished" in result.output
    )
    assert (workspace / "out.txt").exists() and list(
        (workspace / ".pablo" / "receipts").glob("*.md")
    )
    audit = invoke(workspace, "audit")
    assert audit.exit_code == 0 and "ok" in audit.output and "still passes" in audit.output


def test_team_run_that_fails_exits_nonzero(
    monkeypatch: pytest.MonkeyPatch, workspace: Path
) -> None:
    claim = fin("claimed done")
    # plan, two attempts, then one re-plan and two more attempts: every check fails
    script: list[Step] = [text_response("nope"), claim, claim, text_response("nope"), claim, claim]  # type: ignore[list-item]
    use(monkeypatch, scripted(*script))
    args = ["--team", "--check", "exit 1", "--mode", "auto-edit", "--non-interactive"]
    result = invoke(workspace, "run", "do it", "-m", "m", *args, "--no-snapshots", "--best-of", "2")
    assert result.exit_code == 1 and "team: failed" in result.output


def test_audit_with_no_receipts(workspace: Path) -> None:
    assert "no receipts yet" in invoke(workspace, "audit").output


# ---------- chat commands ----------
def test_chat_context_why_notes_pin_drop(monkeypatch: pytest.MonkeyPatch, workspace: Path) -> None:
    (workspace / "a.txt").write_text("one\n")
    use(
        monkeypatch,
        scripted(tool_response("note", {"text": "tests: pytest -x"}, "n"), text_response("ok")),
    )
    commands = (
        "/context\nlook around\n/context\n/why 1\n/why 99\n/why x\n/notes\n"
        "/pin never edit vendor\n/notes\n/drop 1\n/notes\n/drop 9\n/exit\n"
    )
    out = invoke(workspace, "chat", "-m", "m", "--no-snapshots", input=commands).output
    flat = " ".join(out.split())
    assert "nothing to show yet" in flat and "tokens" in flat and "Items (use /why" in flat
    assert "You are PABLO" in out and "there are" in flat and "usage: /why" in flat
    assert "1. tests: pytest -x" in flat and "pinned: it will be in every prompt" in flat
    assert "[pinned] never edit vendor" in flat and "removed" in flat and "usage: /drop" in flat


@needs_git
def test_chat_rewind_starts_a_new_session_at_that_step(
    monkeypatch: pytest.MonkeyPatch, workspace: Path
) -> None:
    (workspace / "a.txt").write_text("one\n")
    use(monkeypatch, scripted(*EDIT_SCRIPT))
    out = invoke(
        workspace,
        "chat",
        "-m",
        "m",
        "--mode",
        "auto-edit",
        input="change it\n/rewind 1\n/rewind x\n/exit\n",
    ).output
    flat = " ".join(out.split())
    assert "back at step 1" in flat and "new session" in flat and "usage: /rewind" in flat
    assert (workspace / "a.txt").read_text() == "one\n"
    assert len(list((workspace / ".pablo" / "sessions").glob("r_*.jsonl"))) == 2


def test_chat_team_command(monkeypatch: pytest.MonkeyPatch, workspace: Path) -> None:
    use(monkeypatch, scripted(*team_script()))
    out = invoke(workspace, "chat", "-m", "m", "--mode", "auto-edit", "--no-snapshots",
                 input="/team\n/team write out.txt\n/exit\n").output  # fmt: skip
    assert "usage: /team" in out and "team:" in out
    assert (workspace / "out.txt").exists() or "failed" in out


def test_protocol_option_is_validated_and_applied(
    monkeypatch: pytest.MonkeyPatch, workspace: Path
) -> None:
    assert invoke(workspace, "run", "t", "-m", "m", "--protocol", "xml").exit_code == 2
    seen = use(monkeypatch, scripted(text_response("hi")))
    assert (
        invoke(workspace, "run", "t", "-m", "m", "--protocol", "json", "--no-snapshots").exit_code
        == 0
    )
    assert seen[0].tool_protocol == "json"


def test_ad_hoc_models_default_to_ollamas_small_context(workspace: Path) -> None:
    from pablo.config import DEFAULT_CONTEXT, resolve_profile

    plain = resolve_profile(
        workspace=workspace, profile=None, profiles_file=None, model="m", endpoint=None
    )
    assert plain.context_window == DEFAULT_CONTEXT == 4096
    wide = resolve_profile(
        workspace=workspace,
        profile=None,
        profiles_file=None,
        model="m",
        endpoint=None,
        context=16384,
    )
    assert wide.context_window == 16384 and wide.usable_context == 12288
