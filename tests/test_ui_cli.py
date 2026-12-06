"""The terminal UI as users meet it: real runs through the CLI, flags, and the crash handler."""

from __future__ import annotations

import io
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from typer.testing import CliRunner

import pablo.cli as cli
from pablo.models.base import ModelProfile
from pablo.models.fake import FakeModelClient, Step, text_response, tool_response
from pablo.runtime.loop import ApprovalRequest, Event
from pablo.ui import ConsoleUI
from pablo.ui.panels import WelcomeState
from pablo.ui.selftest import ANSI
from pablo.ui.theme import PabloConsole, UIConfig

runner = CliRunner()
BOXES = "╭╮╰╯│─"


def use(monkeypatch: pytest.MonkeyPatch, *script: Step) -> None:
    def make(profile: ModelProfile) -> FakeModelClient:
        return FakeModelClient(list(script), profile)

    monkeypatch.setattr(cli, "make_client", make)


def fin(summary: str = "all done") -> Any:
    return tool_response("finish", {"summary": summary}, "f")


def invoke(
    workspace: Path, *args: str, input: str | None = None, env: dict[str, str] | None = None
):  # type: ignore[no-untyped-def]
    return runner.invoke(
        cli.app, [*args, "--workspace", str(workspace)], input=input, env=env or {}
    )


@pytest.fixture(autouse=True)
def reset_console() -> Any:
    """The CLI re-styles one shared console on every call; leave it as we found it."""
    yield
    cli.console.configure(UIConfig())


# ---------------------------------------------------------------- the finish summary appears once
def test_the_finish_summary_is_shown_once_not_three_times(
    monkeypatch: pytest.MonkeyPatch, workspace: Path
) -> None:
    use(monkeypatch, fin("the unique summary text"))
    result = invoke(workspace, "run", "do it", "-m", "m")
    assert result.exit_code == 0, result.output
    assert result.output.count("the unique summary text") == 1
    assert "▶ finish" not in result.output
    assert "1 step" in result.output and "session r_" in result.output


def test_tool_calls_show_a_collapsed_card(monkeypatch: pytest.MonkeyPatch, workspace: Path) -> None:
    (workspace / "a.txt").write_text("\n".join(f"line {i}" for i in range(20)))
    use(monkeypatch, tool_response("read_file", {"path": "a.txt"}, "c"), fin())
    out = invoke(workspace, "run", "look", "-m", "m").output
    assert "▶ read_file  path=a.txt" in out and re.search(r"✓ 2\d lines", out)
    assert "more line" in out and "/last" not in out  # /last exists only in chat


def test_nothing_changed_means_no_verification_row(
    monkeypatch: pytest.MonkeyPatch, workspace: Path
) -> None:
    use(monkeypatch, fin("just an answer"))
    out = invoke(workspace, "run", "what is this", "-m", "m").output
    assert "│ verified" not in out and "│ changed" not in out and "not checked" not in out


def test_changed_files_are_listed_and_honestly_marked_unverified(
    monkeypatch: pytest.MonkeyPatch, workspace: Path
) -> None:
    (workspace / "a.txt").write_text("one\n")
    use(
        monkeypatch,
        tool_response("read_file", {"path": "a.txt"}, "1"),
        tool_response("edit_file", {"path": "a.txt", "old": "one", "new": "two"}, "2"),
        fin(),
    )
    out = " ".join(
        invoke(
            workspace, "run", "edit", "-m", "m", "--mode", "auto-edit", "--no-snapshots"
        ).output.split()
    )
    assert "changed a.txt" in out and "not checked" in out and "--team --check" in out
    assert "/undo" not in out  # one-shot runs have no /undo


def test_a_failed_run_explains_what_why_and_next(
    monkeypatch: pytest.MonkeyPatch, workspace: Path
) -> None:
    use(monkeypatch, *[tool_response("list_dir", {"path": "."}, f"c{i}") for i in range(4)])
    result = invoke(workspace, "run", "loop", "-m", "m", "--max-steps", "2")
    out = " ".join(result.output.split())
    assert result.exit_code == 1
    assert "Stopped: the step limit was reached" in out and "Why step limit reached (2)" in out
    assert "--max-steps" in out and "Next →" in out
    assert "2 steps" in out  # the numbers are still shown


def test_an_unreachable_server_is_explained(
    monkeypatch: pytest.MonkeyPatch, workspace: Path
) -> None:
    from pablo.errors import ModelError

    def boom(messages: Any) -> Any:
        raise ModelError("connection error: All connection attempts failed", retryable=True)

    use(monkeypatch, boom)
    result = invoke(workspace, "run", "x", "-m", "m")
    out = " ".join(result.output.split())
    assert result.exit_code == 1 and "can't reach the model server" in out and "ollama serve" in out
    assert "Traceback" not in result.output


# ---------------------------------------------------------------- awkward text
def test_square_brackets_show_up_literally_everywhere(
    monkeypatch: pytest.MonkeyPatch, workspace: Path
) -> None:
    tricky = "[proj] [bold]"
    (workspace / "a.txt").write_text("one\n")
    use(
        monkeypatch,
        tool_response("read_file", {"path": "a.txt"}, "1"),
        tool_response("edit_file", {"path": "a.txt", "old": "one", "new": tricky}, "2"),
        fin(f"wrote {tricky}"),
    )
    out = invoke(workspace, "run", f"put {tricky}", "-m", "m", "--mode", "auto-edit").output
    flat = " ".join(out.split())
    assert f"new={tricky}" in flat and f"wrote {tricky}" in flat


# ---------------------------------------------------------------- piped output is clean
def test_piped_output_has_no_escape_codes_banner_or_animation(
    monkeypatch: pytest.MonkeyPatch, workspace: Path
) -> None:
    use(monkeypatch, fin())
    for command in (("run", "x", "-m", "m"), ("chat", "-m", "m")):
        out = invoke(workspace, *command, input="/exit\n").output
        assert (
            "\x1b" not in out
            and "██╗" not in out
            and "⠋" not in out
            and "Ctrl+C to stop" not in out
        )


# ---------------------------------------------------------------- global flags
def test_no_arguments_shows_the_welcome_screen(monkeypatch: pytest.MonkeyPatch) -> None:
    state = WelcomeState(Path("/work/here"), "http://x/v1", ["qwen3:4b"], True, 1, "r_9")
    monkeypatch.setattr(cli, "gather_welcome_state", lambda *a, **k: state)
    result = runner.invoke(cli.app, [])
    assert result.exit_code == 0
    shown = str(Path("/work/here"))  # \\work\\here on Windows
    assert "██" in result.output and "Ready" in result.output and shown in result.output
    for command in ("pablo chat -m qwen3:4b", "pablo check", "pablo calibrate", "pablo --help"):
        assert command in result.output
    assert "Usage:" not in result.output


def test_welcome_command_and_no_banner_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    state = WelcomeState(Path("/w"), "http://x/v1", None, False, 0, None)
    monkeypatch.setattr(cli, "gather_welcome_state", lambda *a, **k: state)
    shown = runner.invoke(cli.app, ["welcome"]).output
    hidden = runner.invoke(cli.app, ["--no-banner", "welcome"]).output
    assert "██" in shown and "██" not in hidden and "Ready" in hidden


def test_plain_flag_means_ascii_and_no_boxes(
    monkeypatch: pytest.MonkeyPatch, workspace: Path
) -> None:
    state = WelcomeState(Path("/w"), "http://x/v1", ["m"], True, 0, None)
    monkeypatch.setattr(cli, "gather_welcome_state", lambda *a, **k: state)
    out = runner.invoke(cli.app, ["--plain"]).output
    assert out.isascii() and not any(ch in out for ch in BOXES) and "== Ready ==" in out
    use(monkeypatch, tool_response("list_dir", {"path": "."}, "1"), fin("fine"))
    run = invoke_plain(workspace, "run", "x", "-m", "m")
    assert run.isascii() and not any(ch in run for ch in BOXES) and "== + done ==" in run


def invoke_plain(workspace: Path, *args: str) -> str:
    return runner.invoke(cli.app, ["--plain", *args, "--workspace", str(workspace)]).output


def test_theme_flag_and_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        cli,
        "gather_welcome_state",
        lambda *a, **k: WelcomeState(Path("/w"), "x", ["m"], True, 0, None),
    )
    assert runner.invoke(cli.app, ["--theme", "light", "welcome"]).exit_code == 0
    assert cli.console.config.theme == "light"
    assert runner.invoke(cli.app, ["welcome"], env={"PABLO_THEME": "mono"}).exit_code == 0
    assert cli.console.config.theme == "mono"
    runner.invoke(cli.app, ["welcome"], env={"NO_COLOR": "1"})
    assert cli.console.config.theme == "mono"
    runner.invoke(cli.app, ["--theme", "dark", "welcome"], env={"NO_COLOR": "1"})
    assert cli.console.config.theme == "dark"  # an explicit flag wins


def test_a_bad_theme_is_a_friendly_error_not_a_traceback() -> None:
    result = runner.invoke(cli.app, ["--theme", "neon", "doctor"])
    out = " ".join(result.output.split())
    assert result.exit_code == 2 and "--theme 'neon' is not a theme" in out
    assert "dark, light, mono, auto" in out and "Traceback" not in out
    env = runner.invoke(cli.app, ["doctor"], env={"PABLO_THEME": "neon"})
    assert env.exit_code == 2 and "PABLO_THEME 'neon'" in " ".join(env.output.split())


def test_version_still_works_without_touching_the_console() -> None:
    result = runner.invoke(cli.app, ["--version"])
    assert result.exit_code == 0 and result.output.startswith("pablo ")


# ---------------------------------------------------------------- chat
def test_chat_last_expands_the_collapsed_result(
    monkeypatch: pytest.MonkeyPatch, workspace: Path
) -> None:
    (workspace / "big.txt").write_text("\n".join(f"row {i}" for i in range(30)))
    use(monkeypatch, tool_response("read_file", {"path": "big.txt"}, "1"), fin())
    out = invoke(
        workspace, "chat", "-m", "m", "--no-snapshots", input="/last\nread it\n/last\n/exit\n"
    ).output
    assert "no tool has run yet" in out
    assert "/last to expand" in out and "row 29" in out.split("/last to expand", 1)[1]


def test_chat_suggests_the_command_you_meant(
    monkeypatch: pytest.MonkeyPatch, workspace: Path
) -> None:
    use(monkeypatch, fin())
    out = invoke(workspace, "chat", "-m", "m", input="/contxt\n/zzzzzz\n/help\n/exit\n").output
    assert "unknown command /contxt. Did you mean /context?" in out
    assert "unknown command /zzzzzz. Try /help" in out
    assert "/last" in out and "Tab completes commands" in out


def test_chat_offers_undo_only_when_snapshots_exist(
    monkeypatch: pytest.MonkeyPatch, workspace: Path
) -> None:
    import shutil

    if shutil.which("git") is None:
        pytest.skip("git not installed")
    (workspace / "a.txt").write_text("one\n")
    script = (
        tool_response("read_file", {"path": "a.txt"}, "1"),
        tool_response("edit_file", {"path": "a.txt", "old": "one", "new": "two"}, "2"),
        fin(),
    )
    use(monkeypatch, *script)
    with_snaps = invoke(
        workspace, "chat", "-m", "m", "--mode", "auto-edit", input="go\n/exit\n"
    ).output
    assert "/undo restores the files" in with_snaps
    (workspace / "a.txt").write_text("one\n")
    use(monkeypatch, *script)
    without = invoke(
        workspace, "chat", "-m", "m", "--mode", "auto-edit", "--no-snapshots", input="go\n/exit\n"
    ).output
    assert "/undo restores" not in without


# ---------------------------------------------------------------- team view
def test_team_run_shows_the_real_sequential_flow(
    monkeypatch: pytest.MonkeyPatch, workspace: Path
) -> None:
    use(
        monkeypatch,
        text_response("not a plan"),
        tool_response("write_file", {"path": "out.txt", "content": "done\n"}, "w"),
        fin("wrote out.txt"),
    )
    out = invoke(
        workspace, "run", "make out.txt", "-m", "m", "--team", "--mode", "auto-edit",
        "--check", "exit 0", "--non-interactive", "--no-snapshots",
    ).output  # fmt: skip
    flat = " ".join(out.split())
    assert "PLAN 1 task · run one after another" in flat
    assert "(the model's plan was unusable" in flat and "t1 (1/1):" in flat
    assert "worker finished: wrote out.txt" in flat and "passed (verified)" in flat
    assert "verified the overall check passed" in flat and "changed out.txt" in flat
    assert "team: finished" in flat and "parallel" not in flat.lower()


# ---------------------------------------------------------------- the UI can never stop the agent
def broken_ui(console: PabloConsole) -> ConsoleUI:
    ui = ConsoleUI(console)

    def explode(data: dict[str, Any]) -> None:
        raise RuntimeError("display bug")

    ui._on_tool_call = explode  # type: ignore[method-assign]
    return ui


def test_a_display_bug_is_reported_once_and_does_not_stop_anything() -> None:
    sink = io.StringIO()
    ui = broken_ui(PabloConsole(UIConfig(), file=sink, width=80))
    for _ in range(3):
        ui(Event("tool_call", {"name": "read_file", "args": {}}))
    assert sink.getvalue().count("display problem: RuntimeError") == 1
    assert ui._display_errors == 3


def test_with_debug_a_display_bug_is_raised_so_it_gets_fixed() -> None:
    ui = broken_ui(PabloConsole(UIConfig(debug=True), file=io.StringIO(), width=80))
    with pytest.raises(RuntimeError, match="display bug"):
        ui(Event("tool_call", {"name": "read_file", "args": {}}))


def test_unknown_events_are_ignored_and_run_lifecycle_is_safe() -> None:
    sink = io.StringIO()
    ui = ConsoleUI(PabloConsole(UIConfig(), file=sink, width=80))
    ui(Event("something_new_in_a_later_version", {"x": 1}))
    ui.end_run()  # ending a run that never began
    ui.begin_run(first_step=5)
    ui.begin_run(first_step=9)  # begin twice: the first is cleaned up
    assert ui.tracker is not None and ui.tracker.first_step == 9
    ui.end_run()
    ui.end_run()
    assert ui.tracker is None and ui.live is None and sink.getvalue() == ""


def test_the_status_line_follows_the_run_through_the_observer() -> None:
    ui = ConsoleUI(PabloConsole(UIConfig(), file=io.StringIO(), width=80), max_steps=10)
    ui.begin_run(first_step=1)
    ui(Event("tool_call", {"name": "list_dir", "args": {}}))
    assert ui.tracker is not None and ui.tracker.label() == "Running list_dir"
    ui(Event("tool_result", {"name": "list_dir", "ok": True, "output": "x"}))
    assert ui.tracker.label() == "Thinking"
    ui.end_run()


async def test_approval_pauses_the_status_line_and_restores_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    console = PabloConsole(UIConfig(), file=io.StringIO(), width=80)
    ui = ConsoleUI(console)
    ui.begin_run()
    assert ui.tracker is not None
    phases: list[str] = []

    def ask(question: Any, **kwargs: Any) -> str:
        phases.append(ui.tracker.phase if ui.tracker else "?")
        return "a"

    monkeypatch.setattr("pablo.ui.observer.Prompt.ask", ask)
    request = ApprovalRequest("run_command", "run: ls", "", "not on the allowlist", "exec", True)
    ui.tracker.phase = "tool"
    assert await ui.approve(request) == "always"
    assert phases == ["approval"] and ui.tracker.phase == "tool"
    text = ANSI.sub("", console.file.getvalue())  # type: ignore[attr-defined]
    assert "approval needed" in text and "HIGH" in text
    ui.end_run()


async def test_tool_time_does_not_include_the_wait_for_approval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A tool that ran for 2 seconds must not read 32 s because the person took 30 s to say yes."""
    now = [100.0]
    monkeypatch.setattr("pablo.ui.observer.time", SimpleNamespace(monotonic=lambda: now[0]))
    ui = ConsoleUI(PabloConsole(UIConfig(), file=io.StringIO(), width=80))
    ui.begin_run()

    def ask(question: Any, **kwargs: Any) -> str:
        now[0] += 30.0  # the person thinks about it
        return "y"

    monkeypatch.setattr("pablo.ui.observer.Prompt.ask", ask)
    ui(Event("tool_call", {"name": "run_command", "args": {"command": "mkdir shop"}}))
    request = ApprovalRequest("run_command", "run: mkdir shop", "", "not allowed", "exec", True)
    assert await ui.approve(request) == "yes"
    now[0] += 2.0  # the command itself
    ui(Event("tool_result", {"name": "run_command", "ok": True, "output": "ok"}))
    assert ui.last_tool is not None and ui.last_tool.seconds == pytest.approx(2.0)
    ui.end_run()


# ---------------------------------------------------------------- the crash handler
def test_entry_turns_a_crash_into_advice(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def crash(*args: Any, **kwargs: Any) -> None:
        raise ZeroDivisionError("boom")

    monkeypatch.setattr(cli, "app", crash)
    with pytest.raises(SystemExit) as exit_info:
        cli.entry()
    out = capsys.readouterr().out
    assert exit_info.value.code == 1
    assert "Something went wrong (ZeroDivisionError)" in out and "--debug" in out
    assert "Traceback" not in out


def test_entry_shows_the_traceback_with_debug(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def crash(*args: Any, **kwargs: Any) -> None:
        raise ZeroDivisionError("boom")

    monkeypatch.setattr(cli, "app", crash)
    cli.console.configure(UIConfig(debug=True))
    with pytest.raises(SystemExit):
        cli.entry()
    assert "Traceback" in capsys.readouterr().out


def test_entry_exits_130_on_ctrl_c(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def interrupt(*args: Any, **kwargs: Any) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "app", interrupt)
    with pytest.raises(SystemExit) as exit_info:
        cli.entry()
    assert exit_info.value.code == 130 and "Cancelled" in capsys.readouterr().out
