from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

import pablo.cli as cli
from pablo.models.base import Message, ModelProfile, ModelResponse
from pablo.models.fake import FakeModelClient, Step, text_response, tool_response

runner = CliRunner()
needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")


class Fakes:
    """Replaces cli.make_client; remembers every client and profile that was built."""

    def __init__(self, scripts: list[list[Step]]) -> None:
        self.scripts = scripts
        self.clients: list[FakeModelClient] = []
        self.profiles: list[ModelProfile] = []

    def __call__(self, profile: ModelProfile) -> FakeModelClient:
        self.profiles.append(profile)
        client = FakeModelClient(
            self.scripts[min(len(self.clients), len(self.scripts) - 1)], profile
        )
        self.clients.append(client)
        return client


def install(monkeypatch: pytest.MonkeyPatch, *scripts: list[Step]) -> Fakes:
    fakes = Fakes(list(scripts))
    monkeypatch.setattr(cli, "make_client", fakes)
    return fakes


def finish(summary: str = "all done") -> ModelResponse:
    return tool_response("finish", {"summary": summary}, "f")


def invoke(workspace: Path, *args: str, input: str | None = None):  # type: ignore[no-untyped-def]
    return runner.invoke(cli.app, [*args, "--workspace", str(workspace)], input=input)


def test_run_reads_and_finishes(monkeypatch: pytest.MonkeyPatch, workspace: Path) -> None:
    (workspace / "a.txt").write_text("hello\n")
    install(
        monkeypatch, [tool_response("read_file", {"path": "a.txt"}, "c1"), finish("looked at it")]
    )
    result = invoke(workspace, "run", "look at a.txt", "--model", "m1")
    assert result.exit_code == 0, result.output
    assert "read_file" in result.output and "looked at it" in result.output
    assert "2 steps" in result.output
    assert list((workspace / ".pablo" / "sessions").glob("r_*.jsonl"))


def test_run_without_model_explains_what_to_do(workspace: Path) -> None:
    result = invoke(workspace, "run", "task")
    assert result.exit_code == 2 and "--model" in result.output


def test_unknown_profile_and_bad_workspace(workspace: Path) -> None:
    assert "not found" in invoke(workspace, "run", "t", "--profile", "nope").output
    result = runner.invoke(cli.app, ["run", "t", "-m", "x", "-w", str(workspace / "missing")])
    # Rich wraps long paths at the terminal width, so compare with whitespace collapsed.
    assert result.exit_code == 2 and "not a folder" in " ".join(result.output.split())


def test_profile_file_is_used(monkeypatch: pytest.MonkeyPatch, workspace: Path) -> None:
    (workspace / ".pablo").mkdir()
    (workspace / ".pablo" / "profiles.toml").write_text(
        "[small]\nendpoint='http://h:1/v1'\nmodel='tiny-3b'\ncontext_window=4096\n"
        "tool_protocol='text'\n"
    )
    fakes = install(monkeypatch, [text_response("hi")])
    result = invoke(workspace, "run", "hello", "--profile", "small")
    assert result.exit_code == 0, result.output
    assert fakes.profiles[0].model == "tiny-3b" and fakes.profiles[0].tool_protocol == "text"


def edit_script() -> list[Step]:
    return [
        tool_response("read_file", {"path": "a.txt"}, "c1"),
        tool_response("edit_file", {"path": "a.txt", "old": "one", "new": "two"}, "c2"),
        finish(),
    ]


def test_interactive_approval_yes_applies_edit_and_shows_diff(
    monkeypatch: pytest.MonkeyPatch, workspace: Path
) -> None:
    (workspace / "a.txt").write_text("one\n")
    install(monkeypatch, edit_script())
    result = invoke(
        workspace, "run", "edit", "-m", "m", "--interactive", "--no-snapshots", input="y\n"
    )
    assert result.exit_code == 0, result.output
    assert (workspace / "a.txt").read_text() == "two\n"
    assert (
        "approval needed" in result.output and "-one" in result.output and "+two" in result.output
    )


def test_interactive_approval_no_blocks_edit(
    monkeypatch: pytest.MonkeyPatch, workspace: Path
) -> None:
    (workspace / "a.txt").write_text("one\n")
    install(monkeypatch, edit_script())
    result = invoke(
        workspace, "run", "edit", "-m", "m", "--interactive", "--no-snapshots", input="n\n"
    )
    assert result.exit_code == 0
    assert (workspace / "a.txt").read_text() == "one\n" and "declined" in result.output


def test_non_interactive_denies_changes(monkeypatch: pytest.MonkeyPatch, workspace: Path) -> None:
    (workspace / "a.txt").write_text("one\n")
    install(monkeypatch, edit_script())
    result = invoke(workspace, "run", "edit", "-m", "m", "--non-interactive", "--no-snapshots")
    assert result.exit_code == 0
    assert (workspace / "a.txt").read_text() == "one\n" and "PERMISSION_DENIED" in result.output


def test_plan_mode_denies_edit(monkeypatch: pytest.MonkeyPatch, workspace: Path) -> None:
    (workspace / "a.txt").write_text("one\n")
    install(monkeypatch, edit_script())
    result = invoke(workspace, "run", "edit", "-m", "m", "--mode", "plan", "--no-snapshots")
    assert (workspace / "a.txt").read_text() == "one\n" and "plan mode" in result.output


def test_auto_edit_mode_edits_without_asking(
    monkeypatch: pytest.MonkeyPatch, workspace: Path
) -> None:
    (workspace / "a.txt").write_text("one\n")
    install(monkeypatch, edit_script())
    result = invoke(workspace, "run", "edit", "-m", "m", "--mode", "auto-edit", "--no-snapshots")
    assert (workspace / "a.txt").read_text() == "two\n" and "approval needed" not in result.output


def test_budget_exit_code(monkeypatch: pytest.MonkeyPatch, workspace: Path) -> None:
    script: list[Step] = [tool_response("list_dir", {"path": f"d{i}"}, f"c{i}") for i in range(10)]
    install(monkeypatch, script)
    result = invoke(workspace, "run", "t", "-m", "m", "--max-steps", "2", "--no-snapshots")
    assert result.exit_code == 1 and "step limit" in result.output


def test_ctrl_c_exits_130_cleanly(monkeypatch: pytest.MonkeyPatch, workspace: Path) -> None:
    def interrupt(messages: list[Message]) -> ModelResponse:
        raise KeyboardInterrupt

    install(monkeypatch, [interrupt])
    result = invoke(workspace, "run", "t", "-m", "m", "--no-snapshots")
    assert result.exit_code == 130 and "Cancelled" in result.output


def test_resume_continues_the_conversation(
    monkeypatch: pytest.MonkeyPatch, workspace: Path
) -> None:
    fakes = install(monkeypatch, [text_response("first answer")], [text_response("second answer")])
    assert invoke(workspace, "run", "first question", "-m", "m", "--no-snapshots").exit_code == 0
    result = invoke(
        workspace, "run", "second question", "-m", "m", "--no-snapshots", "--resume", "last"
    )
    assert result.exit_code == 0, result.output
    seen = [m.content for m in fakes.clients[1].calls[0]]
    assert "first question" in seen and "first answer" in seen and "second question" in seen
    assert len(list((workspace / ".pablo" / "sessions").glob("r_*.jsonl"))) == 1  # same transcript


def test_resume_unknown_session(workspace: Path) -> None:
    result = invoke(workspace, "run", "t", "-m", "m", "--resume", "r_nope")
    assert result.exit_code == 2 and "pablo sessions" in result.output


def test_sessions_command(monkeypatch: pytest.MonkeyPatch, workspace: Path) -> None:
    install(monkeypatch, [text_response("ok")])
    invoke(workspace, "run", "do the thing", "-m", "m", "--no-snapshots")
    result = invoke(workspace, "sessions")
    assert "do the thing" in result.output and "finished" in result.output
    assert "no saved sessions" in invoke(workspace / "..", "sessions").output


def test_chat_basics(monkeypatch: pytest.MonkeyPatch, workspace: Path) -> None:
    fakes = install(monkeypatch, [text_response("Hi there!")])
    commands = "hello\n/help\n/mode plan\n/mode\n/model\n/cost\n/bogus\n/exit\n"
    result = invoke(workspace, "chat", "-m", "m", "--no-snapshots", input=commands)
    out = result.output
    assert result.exit_code == 0, out
    assert "Hi there!" in out and "/undo" in out and "mode set to plan" in out
    assert "mode: plan" in out and "tokens" in out and "unknown command /bogus" in out
    assert len(fakes.clients) == 1


def test_chat_ends_on_eof(monkeypatch: pytest.MonkeyPatch, workspace: Path) -> None:
    install(monkeypatch, [text_response("x")])
    assert invoke(workspace, "chat", "-m", "m", "--no-snapshots", input="").exit_code == 0


def test_chat_keeps_context_between_tasks(monkeypatch: pytest.MonkeyPatch, workspace: Path) -> None:
    fakes = install(monkeypatch, [text_response("a1")], [text_response("a2")])
    invoke(workspace, "chat", "-m", "m", "--no-snapshots", input="q1\nq2\n/exit\n")
    seen = [m.content for m in fakes.clients[1].calls[0]]
    assert "q1" in seen and "a1" in seen and "q2" in seen
    invoke(workspace, "chat", "-m", "m", "--no-snapshots", input="q1\n/clear\nq2\n/exit\n")


@needs_git
def test_chat_undo_restores_the_workspace(monkeypatch: pytest.MonkeyPatch, workspace: Path) -> None:
    (workspace / "a.txt").write_text("one\n")
    install(monkeypatch, edit_script())
    # task, approve the edit, /undo, confirm, /exit
    result = invoke(
        workspace, "chat", "-m", "m", "--interactive", input="change it\ny\n/undo\ny\n/exit\n"
    )
    assert result.exit_code == 0, result.output
    assert "Restore the workspace" in result.output and "restored" in result.output
    assert (workspace / "a.txt").read_text() == "one\n"


@needs_git
def test_chat_undo_can_be_declined(monkeypatch: pytest.MonkeyPatch, workspace: Path) -> None:
    (workspace / "a.txt").write_text("one\n")
    install(monkeypatch, edit_script())
    result = invoke(
        workspace, "chat", "-m", "m", "--interactive", input="change it\ny\n/undo\nn\n/exit\n"
    )
    assert "left as is" in result.output and (workspace / "a.txt").read_text() == "two\n"


@needs_git
def test_undo_with_nothing_changed(monkeypatch: pytest.MonkeyPatch, workspace: Path) -> None:
    install(monkeypatch, [text_response("x")])
    result = invoke(workspace, "chat", "-m", "m", input="/undo\n/diff\n/exit\n")
    assert result.output.count("nothing to undo") == 2


def test_undo_when_snapshots_are_off(monkeypatch: pytest.MonkeyPatch, workspace: Path) -> None:
    install(monkeypatch, [text_response("x")])
    result = invoke(workspace, "chat", "-m", "m", "--no-snapshots", input="/undo\n/exit\n")
    assert "snapshots are off" in result.output


def test_doctor_mentions_git(workspace: Path) -> None:
    result = runner.invoke(cli.app, ["doctor", "--endpoint", "http://127.0.0.1:9/v1"])
    assert "git:" in result.output


def test_approval_prompt_shows_the_answer_keys(
    monkeypatch: pytest.MonkeyPatch, workspace: Path
) -> None:
    (workspace / "a.txt").write_text("one\n")
    install(monkeypatch, edit_script())
    result = invoke(
        workspace, "run", "e", "-m", "m", "--interactive", "--no-snapshots", input="n\n"
    )
    assert "y = yes" in result.output and "n = no" in result.output


def test_square_brackets_in_paths_and_text_are_shown_literally(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    odd = tmp_path / "[proj] [bold]"
    odd.mkdir()
    install(monkeypatch, [text_response("hi")])
    result = runner.invoke(cli.app, ["run", "t", "-m", "m", "-w", str(odd), "--no-snapshots"])
    assert result.exit_code == 0 and "[proj] [bold]" in result.output.replace("\n", "")
    chat = runner.invoke(
        cli.app, ["chat", "-m", "m", "-w", str(odd), "--no-snapshots"], input="/bogus[x]\n/exit\n"
    )
    assert "[proj] [bold]" in chat.output.replace("\n", "") and "/bogus[x]" in chat.output
    help_text = runner.invoke(
        cli.app, ["chat", "-m", "m", "-w", str(odd), "--no-snapshots"], input="/help\n/exit\n"
    )
    assert "/mode [name]" in help_text.output


def test_sessions_table_shows_brackets_literally(
    monkeypatch: pytest.MonkeyPatch, workspace: Path
) -> None:
    install(monkeypatch, [text_response("ok")])
    invoke(workspace, "run", "fix [bold]this[/bold] bug", "-m", "m", "--no-snapshots")
    assert "fix [bold]this[/bold] bug" in invoke(workspace, "sessions").output.replace("\n", " ")
