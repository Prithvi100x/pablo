"""The pieces of the terminal UI: widgets, status line, errors, prompts, and the layout matrix."""

from __future__ import annotations

import io
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from rich.cells import cell_len
from rich.text import Text

from pablo.runtime.loop import Event
from pablo.ui.banner import FULL, FULL_MIN_WIDTH, banner, blend
from pablo.ui.errors import (
    FriendlyError,
    error_block,
    explain_exception,
    explain_model_error,
    explain_stop,
    render_error,
)
from pablo.ui.live import LiveStatus, live_allowed
from pablo.ui.panels import (
    WelcomeState,
    describe_args,
    diff_text,
    gather_welcome_state,
    tool_header,
    tool_result_lines,
    welcome_screen,
)
from pablo.ui.prompts import (
    SLASH_COMMANDS,
    LineReader,
    command_names,
    help_text,
    history_file,
    slash_candidates,
    suggest_command,
)
from pablo.ui.selftest import ANSI, LOOKS, WIDTHS, check_layout, make_test_console, render_matrix
from pablo.ui.status import StatusTracker
from pablo.ui.theme import ASCII_GLYPHS, UNICODE_GLYPHS, PabloConsole, UIConfig
from pablo.ui.widgets import (
    asciify,
    context_bar,
    context_level,
    fit_line,
    fmt_duration,
    fmt_tokens,
    risk_badge,
    short,
)


def render(console: PabloConsole, buffer: io.StringIO, *items: object) -> str:
    for item in items:
        console.print(item)
    return ANSI.sub("", buffer.getvalue())


# ---------------------------------------------------------------- the layout matrix
@pytest.mark.parametrize(("theme", "plain"), LOOKS)
@pytest.mark.parametrize("width", WIDTHS)
def test_every_screen_fits_every_width_and_look(width: int, theme: str, plain: bool) -> None:
    assert check_layout(width, theme, plain) == []


def test_matrix_covers_twelve_layouts() -> None:
    count, problems = render_matrix()
    assert count == 12 and problems == []


# ---------------------------------------------------------------- banner
def test_banner_is_full_when_wide_and_compact_when_narrow() -> None:
    wide, buf = make_test_console(120, "dark", False)
    narrow, nbuf = make_test_console(60, "dark", False)
    assert "██" in render(wide, buf, banner(wide))
    text = render(narrow, nbuf, banner(narrow))
    assert "██" not in text and "pablo" in text and len(text.strip().splitlines()) == 1
    assert FULL_MIN_WIDTH == 70


def test_banner_boundary_at_seventy_columns() -> None:
    for width, full in ((69, False), (70, True)):
        console, buf = make_test_console(width, "dark", False)
        assert ("██" in render(console, buf, banner(console))) is full


def test_banner_in_plain_mode_is_ascii_art() -> None:
    console, buf = make_test_console(100, "dark", True)
    text = render(console, buf, banner(console))
    assert text.isascii() and "____" in text and "\x1b" not in buf.getvalue()


def test_banner_gradient_runs_amber_to_teal_and_mono_has_none() -> None:
    assert blend("#F5A623", "#2DD4BF", 0) == "#f5a623"
    assert blend("#F5A623", "#2DD4BF", 1) == "#2dd4bf"
    console, buf = make_test_console(100, "dark", False)
    console.print(banner(console))
    assert buf.getvalue().count("\x1b[38;2;") > 40  # many distinct truecolour steps
    mono, mbuf = make_test_console(100, "mono", False)
    mono.print(banner(mono))
    assert "38;" not in mbuf.getvalue()
    assert all(len(row) == len(FULL[0]) for row in FULL)  # a ragged logo would look broken


# ---------------------------------------------------------------- widgets
def test_number_formats() -> None:
    cases = [0, 999, 1000, 2140, 10000, 12345]
    assert [fmt_tokens(n) for n in cases] == ["0", "999", "1k", "2.1k", "10k", "12.3k"]
    assert fmt_duration(0.04) == "0.0s" and fmt_duration(9.94) == "9.9s"
    assert fmt_duration(12.4) == "12s" and fmt_duration(75) == "1m 15s"
    assert short("a\nb", 10) == "a\\nb" and short("x" * 20, 10) == "x" * 9 + "…"
    assert short("x" * 20, 10, "...") == "x" * 7 + "..."


@pytest.mark.parametrize(
    ("pct", "level"),
    [
        (0, "ok"),
        (69, "ok"),
        (69.9, "ok"),
        (70, "warn"),
        (89, "warn"),
        (89.9, "warn"),
        (90, "err"),
        (100, "err"),
    ],
)
def test_context_bar_turns_yellow_at_70_and_red_at_90(pct: float, level: str) -> None:
    assert context_level(pct) == level


def test_context_bar_draws_the_right_amount_with_the_right_colour() -> None:
    console, buf = make_test_console(80, "dark", False)
    bar = context_bar(console, 62, 100, width=20)
    assert bar.plain == "█" * 12 + "░" * 8 + " 62%"
    assert context_bar(console, 5, 0).plain.endswith(" 0%")  # no window known: no divide by zero
    assert context_bar(console, 500, 100, width=10).plain.startswith("█" * 10)  # never overdraws
    console.print(context_bar(console, 95, 100))
    assert "38;2;248;113;113" in buf.getvalue()  # #F87171, the dark theme's red
    ascii_console, _ = make_test_console(80, "dark", True)
    assert context_bar(ascii_console, 50, 100, width=10).plain == "#####..... 50%"


def test_risk_badges() -> None:
    console, _ = make_test_console(80, "dark", False)
    assert risk_badge(console, "write").plain.strip() == "MEDIUM  changes files"
    assert "HIGH" in risk_badge(console, "exec").plain
    assert "LOW" in risk_badge(console, "read").plain
    assert "MYSTERY" in risk_badge(console, "mystery").plain  # unknown kinds still show something
    plain, _ = make_test_console(80, "dark", True)
    assert risk_badge(plain, "exec").plain == "[HIGH] runs a command"


def test_asciify_and_fit_line() -> None:
    assert asciify("✓ done · 3 steps…") == "+ done - 3 steps..."
    console, _ = make_test_console(30, "dark", False)
    line = fit_line(console, Text("x" * 80))
    assert line.cell_len <= 29 and line.plain.endswith("…")
    plain, _ = make_test_console(30, "dark", True)
    assert fit_line(plain, Text("x" * 80)).plain.endswith("...")
    assert fit_line(console, Text("short")).plain == "short"


# ---------------------------------------------------------------- tool cards
def test_tool_header_summarises_bulky_arguments_and_never_wraps() -> None:
    assert describe_args({"path": "a.py", "content": "1\n2\n3\n"}) == "path=a.py  content=<3 lines>"
    assert describe_args({"content": ""}) == "content=<1 line>"
    console, _ = make_test_console(60, "dark", False)
    header = tool_header(console, "run_command", {"command": "x" * 300})
    assert header.cell_len < 60


def test_tool_result_is_collapsed_and_says_how_to_expand() -> None:
    console, _ = make_test_console(80, "dark", False)
    out = [t.plain for t in tool_result_lines(console, "read_file", "a\nb\nc\nd\n", True)]
    assert out[0].strip().startswith("✓ 4 lines") and out[-1].strip() == "… 2 more lines"
    hinted = tool_result_lines(console, "read_file", "a\nb\nc\nd", True, expand_hint=True)
    assert hinted[-1].plain.endswith("/last to expand")
    shell = tool_result_lines(console, "run_command", "\n".join(map(str, range(9))), True)
    assert len(shell) == 1 + 6 + 1  # a command's output is shown more fully
    fail = tool_result_lines(console, "edit_file", "ERROR x", False, error_code="TOOL_FAILED")
    assert "TOOL_FAILED" in fail[0].plain and fail[1].plain.strip() == "ERROR x"
    assert tool_result_lines(console, "x", "", True)[0].plain.endswith("no output")
    slow = tool_result_lines(console, "x", "a", True, seconds=2.0)[0].plain
    fast = tool_result_lines(console, "x", "a", True, seconds=0.2)[0].plain
    assert "2.0s" in slow and "0.2s" not in fast  # sub-half-second timings are noise


def test_diff_text_colours_added_and_removed_lines() -> None:
    text = diff_text("--- a/x\n+++ b/x\n@@ -1 +1 @@\n-old\n+new\n ctx")
    by_text = {text.plain[s.start : s.end].strip(): str(s.style) for s in text.spans}
    assert by_text["-old"] == "pablo.err" and by_text["+new"] == "pablo.ok"
    assert by_text["@@ -1 +1 @@"] == "pablo.tool"


# ---------------------------------------------------------------- status line
def ev(kind: str, **data: object) -> Event:
    return Event(kind, data)


def manifest(step: int, total: int = 500, usable: int = 1000) -> SimpleNamespace:
    return SimpleNamespace(step_id=step, total_tokens=total, usable=usable)


def test_status_follows_real_events_and_counts_from_one() -> None:
    t = StatusTracker(max_steps=30, first_step=17)  # a chat session that is already at step 17
    assert t.label() == "Thinking" and t.step_number == 1
    t.feed(ev("context", manifest=manifest(17, 620, 1000)))
    assert t.ctx_pct == 62 and t.step_number == 1
    t.feed(ev("tool_call", name="read_file", args={}))
    assert t.label() == "Running read_file"
    t.feed(ev("tool_result", name="read_file", ok=True, output=""))
    t.feed(ev("step", step_id=17, request_tokens=100, response_tokens=20))
    assert t.tokens == 120 and t.step_number == 2 and t.label() == "Thinking"
    t.feed(ev("repair", error="bad", attempt=1))
    assert t.label() == "Repairing reply (1)"
    t.phase = "approval"
    assert t.label() == "Waiting for your answer"


def test_status_line_text_matches_the_spec() -> None:
    t = StatusTracker(max_steps=30, started=0.0)
    t.tokens, t.current_step = 2100, 3
    line = t.render(12.0, UNICODE_GLYPHS, 100, frame=0).plain
    assert line == "⠋ Thinking · Step 3/30 · 12s · 2.1k tokens · Ctrl+C to stop"
    assert t.render(12.0, ASCII_GLYPHS, 100).plain.startswith("| Thinking | Step 3/30")


def test_status_line_drops_the_least_important_parts_when_narrow() -> None:
    t = StatusTracker(max_steps=30, started=0.0)
    t.ctx_pct = 95
    widths = {w: t.render(5.0, UNICODE_GLYPHS, w).plain for w in (20, 40, 60, 100)}
    for width, text in widths.items():
        assert cell_len(text) <= width
    assert "Thinking" in widths[20] and "Ctrl+C" not in widths[40] and "Ctrl+C" in widths[100]
    assert "ctx 95%" in widths[100]


def test_team_status_has_no_step_denominator_and_names_the_task() -> None:
    t = StatusTracker(max_steps=None)
    t.feed(ev("task_start", task_id="t2", title="x"))
    line = t.render(1.0, UNICODE_GLYPHS, 80).plain
    assert t.label() == "t2 Thinking" and "Step 1 " in line and "Step 1/" not in line


# ---------------------------------------------------------------- live line
def test_live_line_only_on_a_real_terminal() -> None:
    piped = PabloConsole(UIConfig(), file=io.StringIO())
    assert not live_allowed(piped)
    status = LiveStatus(piped, StatusTracker())
    status.start()
    status.stop()  # nothing started, nothing to clean up
    assert status._live is None
    tty, _ = make_test_console(80, "dark", False)
    assert live_allowed(tty)
    plain, _ = make_test_console(80, "dark", True)
    assert not live_allowed(plain)
    off = PabloConsole(UIConfig(live=False), file=io.StringIO(), force_terminal=True, _environ={})
    assert not live_allowed(off)


def test_live_line_draws_and_always_restores_the_cursor() -> None:
    console, buf = make_test_console(80, "dark", False)
    status = LiveStatus(console, StatusTracker(max_steps=5))
    status.start()
    status.start()  # starting twice is harmless
    time.sleep(0.3)
    with status.paused():
        assert status._live is None  # stopped while the user is being asked something
    assert status._live is not None
    status.stop()
    status.stop()
    raw = buf.getvalue()
    assert "Thinking" in raw and raw.count("\x1b[?25l") == raw.count("\x1b[?25h") >= 2


# ---------------------------------------------------------------- errors
def test_stop_reasons_get_what_why_next() -> None:
    assert explain_stop("finished", "ok") is None
    budget = explain_stop("budget", "step limit reached (30)")
    assert budget and "step limit" in budget.what and budget.why == "step limit reached (30)"
    assert any("--max-steps" in s for s in budget.next_steps)
    chat = explain_stop("budget", "token limit reached (9)", chat=True)
    assert chat and "token limit" in chat.what and any("/team" in s for s in chat.next_steps)
    stuck = explain_stop("stuck", "the same call was repeated 3 times", chat=True)
    assert stuck and any("/undo" in s for s in stuck.next_steps)
    one_shot = explain_stop("stuck", "x")
    assert one_shot and not any("/undo" in s for s in one_shot.next_steps)
    assert explain_stop("cancelled", "")  # always explained
    odd = explain_stop("mystery", "?")
    assert odd and "mystery" in odd.what


@pytest.mark.parametrize(
    ("message", "headline", "advice"),
    [
        (
            "connection error: All connection attempts failed",
            "reach the model server",
            "ollama serve",
        ),
        ("HTTP 404: model 'x' not found", "does not have that model", "ollama pull"),
        ("HTTP 400: prompt exceeds the context length", "context window", "OLLAMA_CONTEXT_LENGTH"),
        ("HTTP 503: overloaded", "server hit an error", "restart"),
        ("server sent invalid JSON: 'x'", "not what Pablo expects", "/v1"),
        ("something unforeseen", "model request failed", "pablo doctor"),
    ],
)
def test_model_errors_are_explained(message: str, headline: str, advice: str) -> None:
    err = explain_model_error(message)
    assert headline in err.what and advice in " ".join(err.next_steps) and err.why == message


def test_error_stop_turns_the_loop_message_into_advice() -> None:
    err = explain_stop("error", "model error: connection error: refused")
    assert err and err.what.startswith("Stopped: can't reach") and "refused" in (err.why or "")


def test_exceptions_become_advice_and_tracebacks_need_debug() -> None:
    assert "not allowed" in explain_exception(PermissionError("x")).what
    assert "not found" in explain_exception(FileNotFoundError("x")).what
    odd = explain_exception(ZeroDivisionError("boom"))
    assert "ZeroDivisionError" in odd.what and any("--debug" in s for s in odd.next_steps)
    try:
        raise ValueError("boom")
    except ValueError as exc:
        quiet, qbuf = make_test_console(80, "dark", False)
        render_error(quiet, explain_exception(exc), exc=exc)
        assert "Traceback" not in qbuf.getvalue() and "boom" in qbuf.getvalue()
        sink = io.StringIO()
        loud = PabloConsole(UIConfig(debug=True), file=sink, width=80)
        render_error(loud, explain_exception(exc), exc=exc)
        assert "Traceback" in sink.getvalue()


def test_error_block_layout_and_ascii() -> None:
    err = FriendlyError("Broke", "because", ("do a", "do b"))
    console, buf = make_test_console(80, "dark", True)
    text = render(console, buf, *error_block(console, err))
    assert text.isascii()
    assert text.splitlines() == ["x Broke", "  Why  because", "  Next -> do a", "       -> do b"]


# ---------------------------------------------------------------- prompts
def test_help_text_lists_every_command_in_the_old_layout() -> None:
    text = help_text()
    assert text.startswith("Commands:\n  /help            show this help")
    assert "  /mode [name]     show or set the mode" in text
    for usage, _ in SLASH_COMMANDS:
        assert usage in text
    assert "/last" in text


def test_slash_completion_and_suggestions() -> None:
    assert slash_candidates("/he") == ["/help"]
    assert slash_candidates("/") == command_names() and "/pin" in command_names()
    assert slash_candidates("/zzz") == []
    assert suggest_command("/contxt") == "/context" and suggest_command("/hepl") == "/help"
    assert suggest_command("/qqqqqq") is None


def test_line_reader_falls_back_to_plain_input(monkeypatch: pytest.MonkeyPatch) -> None:
    console, _ = make_test_console(80, "dark", False)
    reader = LineReader(console, enhance=False)
    monkeypatch.setattr("builtins.input", lambda prompt="": "hello there")
    assert reader.read() == "hello there"
    reader.close()  # nothing to save, nothing to fail


def test_readline_prompt_marks_escape_codes_as_zero_width(monkeypatch: pytest.MonkeyPatch) -> None:
    readline = pytest.importorskip("readline")
    console, _ = make_test_console(80, "dark", False)
    reader = LineReader(console, enhance=False)
    reader._readline = readline
    seen: list[str] = []
    monkeypatch.setattr("builtins.input", lambda prompt="": seen.append(prompt) or "x")
    reader.read()
    shown = ANSI.sub("", seen[0].replace("\x01", "").replace("\x02", ""))
    assert "\x01\x1b[" in seen[0] and "\x02" in seen[0] and shown == "pablo> "


def test_history_can_be_turned_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PABLO_NO_HISTORY", "1")
    assert history_file() is None
    monkeypatch.delenv("PABLO_NO_HISTORY")
    path = history_file()
    assert path is not None and path.name == "chat_history"


def test_history_file_is_private_on_posix(tmp_path: Path) -> None:
    import os
    import stat

    from pablo.ui.prompts import _private

    target = tmp_path / "deep" / "history"
    _private(target)
    assert target.exists()
    if os.name == "posix":
        assert stat.S_IMODE(target.stat().st_mode) == 0o600


def test_prompt_toolkit_completes_slash_commands_when_installed() -> None:
    pytest.importorskip("prompt_toolkit")
    from prompt_toolkit.completion import CompleteEvent
    from prompt_toolkit.document import Document

    console, _ = make_test_console(80, "dark", False)
    try:
        session = LineReader(console, enhance=False)._make_prompt_toolkit()
    except Exception as exc:  # Windows without a console (CI): prompt_toolkit cannot start
        if type(exc).__name__ == "NoConsoleScreenBufferError":
            pytest.skip("prompt_toolkit needs a real Windows console")
        raise
    found = list(session.completer.get_completions(Document("/he"), CompleteEvent()))
    assert [c.text for c in found] == ["/help"]
    assert list(session.completer.get_completions(Document("fix a bug"), CompleteEvent())) == []


# ---------------------------------------------------------------- welcome screen
def test_welcome_reflects_the_real_state() -> None:
    console, buf = make_test_console(100, "dark", False)
    up = WelcomeState(Path("/p"), "http://x/v1", ["qwen3:4b", "b", "c", "d"], True, 2, "r_1")
    text = render(console, buf, welcome_screen(console, up, show_banner=False))
    assert "reachable" in text and "4 models (qwen3:4b, b, c +1)" in text
    assert "2 saved here" in text and "last r_1" in text
    assert "pablo chat -m qwen3:4b" in text and "pablo check" in text
    console2, buf2 = make_test_console(100, "dark", False)
    down = WelcomeState(Path("/p"), "http://x/v1", None, False, 0, None)
    text2 = render(console2, buf2, welcome_screen(console2, down, show_banner=False))
    assert "not reachable" in text2 and "pablo doctor" in text2 and "not found" in text2
    assert "none yet" in text2 and "pablo chat -m <model>" in text2
    empty = WelcomeState(Path("/p"), "http://x/v1", [], True, 0, None)
    console3, buf3 = make_test_console(100, "dark", False)
    assert "ollama pull" in render(
        console3, buf3, welcome_screen(console3, empty, show_banner=False)
    )


def test_welcome_does_not_invent_other_harnesses() -> None:
    console, buf = make_test_console(100, "dark", False)
    state = WelcomeState(Path("/p"), "http://x/v1", ["m"], True, 0, None)
    text = render(console, buf, welcome_screen(console, state)).lower()
    for name in ("claude code", "antigravity", "gemini", "codex", "parallel"):
        assert name not in text
    assert "in turn" in text  # team mode really is sequential


def test_gather_state_uses_the_probe_and_the_workspace(tmp_path: Path) -> None:
    seen: list[str] = []

    def probe(endpoint: str) -> list[str] | None:
        seen.append(endpoint)
        return ["m1"]

    state = gather_welcome_state(tmp_path, "http://h:1/v1", probe=probe)
    assert seen == ["http://h:1/v1"] and state.models == ["m1"] and state.sessions == 0
    assert gather_welcome_state(tmp_path, probe=lambda _e: None).models is None
