"""Render every screen in every look and report layout problems. Used by `pablo check` and tests.

A "look" is a theme plus plain on/off; a "layout" is a look at one terminal width. For each
layout this renders the real widgets with awkward text (long paths, square brackets) and reports
lines wider than the terminal, escape codes where there should be none, and non-ASCII in plain mode.
"""

from __future__ import annotations

import io
import re
from pathlib import Path

from rich.cells import cell_len
from rich.console import RenderableType

from pablo.runtime.loop import ApprovalRequest
from pablo.ui.banner import banner
from pablo.ui.errors import error_block, explain_stop
from pablo.ui.panels import (
    RunSummary,
    WelcomeState,
    approval_panel,
    check_found_line,
    draft_line,
    engine_result_line,
    restored_line,
    summary_card,
    tool_header,
    tool_result_lines,
    welcome_screen,
)
from pablo.ui.status import StatusTracker
from pablo.ui.theme import PabloConsole, glyphs_for, resolve_config
from pablo.ui.widgets import context_bar

WIDTHS = (60, 80, 120)
LOOKS: tuple[tuple[str, bool], ...] = (
    ("dark", False),
    ("light", False),
    ("mono", False),
    ("dark", True),
)
TRICKY = "[proj] [bold]"  # square brackets must show up literally, never be read as styling
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
COLOUR = re.compile(r"\x1b\[[0-9;]*(?:3[0-7]|4[0-7]|9[0-7]|38|48)[;m]")


def make_test_console(width: int, theme: str, plain: bool) -> tuple[PabloConsole, io.StringIO]:
    buffer = io.StringIO()
    cfg = resolve_config(theme, plain=plain or None, env={})
    console = PabloConsole(
        cfg, file=buffer, width=width, force_terminal=True, color_system="truecolor",
        legacy_windows=False, _environ={},
    )  # fmt: skip
    return console, buffer


def samples(console: PabloConsole) -> list[RenderableType]:
    """Real widgets with realistic and awkward content."""
    g = glyphs_for(console)
    state = WelcomeState(
        Path(f"/Users/someone/projects/{TRICKY}/a/very/long/folder/name"),
        "http://localhost:11434/v1",
        ["qwen3:4b", "llama3.1:8b", "gemma3:4b", "phi4-mini"],
        True,
        3,
        "r_20261205_210816_aa75",
    )
    request = ApprovalRequest(
        "edit_file", f"edit_file {TRICKY}.txt", "--- a/x\n+++ b/x\n@@ -1 +1 @@\n-one\n+two",
        "this changes a file", "write", True,
    )  # fmt: skip
    run = RunSummary(
        "finished", f"Fixed {TRICKY} and the tests pass.", 7, 12.3, 2100,
        ["calc.py", "test_calc.py"], 2500, 4096, "r_20261205_210816_aa75", True,
    )  # fmt: skip
    tracker = StatusTracker(max_steps=30)
    tracker.tokens, tracker.ctx_pct = 2100, 62
    stop = explain_stop("budget", "step limit reached (30)", chat=True)
    assert stop is not None
    long_args = {"path": f"src/{TRICKY}/deeply/nested/module.py", "content": "x\n" * 40}
    items: list[RenderableType] = [
        welcome_screen(console, state),
        banner(console),
        tool_header(console, "write_file", long_args),
        tool_header(console, "edit_file", long_args, task_id=f"r1_{TRICKY}"),
        engine_result_line(
            console,
            {
                "engine": "claude",
                "status": "finished",
                "passed": True,
                "verified": True,
                "files": ["a.py", f"{TRICKY}.py"],
                "chosen": True,
                "check": "12 passed, 17 failed",
            },
        ),
        engine_result_line(
            console,
            {
                "engine": "claude",
                "status": "finished",
                "passed": False,
                "verified": False,
                "files": ["shop/cart.py"],
                "chosen": False,
                "check": "0 passed, 0 failed, 3 errors",
                "reason": f"made `pytest -q {TRICKY}` worse (10 passed, 19 failed -> 3 errors)",
            },
            task_id="r1_t3",
        ),
        engine_result_line(
            console,
            {
                "engine": "pablo",
                "status": "budget",
                "passed": False,
                "verified": False,
                "files": [],
                "chosen": False,
            },
            task_id="r1_t2",
        ),
        check_found_line(
            console,
            {
                "command": f'"/Users/someone/{TRICKY}/.venv/bin/python" -m unittest -q',
                "source": "detected",
                "ok": False,
                "score": "0 passed, 2 failed",
            },
        ),
        draft_line(
            console,
            {
                "status": "kept",
                "files": ["calc.py", f"{TRICKY}.py", "a.py", "b.py", "c.py"],
                "before": "0 passed, 2 failed",
                "after": "1 passed, 1 failed",
                "command": "python -m unittest -q",
            },
        ),
        draft_line(
            console,
            {
                "status": "discarded",
                "files": ["calc.py"],
                "before": "1 passed, 1 failed",
                "after": "0 passed, 0 failed, 1 errors",
                "command": "python -m unittest -q",
            },
        ),
        restored_line(
            console,
            {
                "command": f"pytest -q {TRICKY}",
                "before": "10 passed, 19 failed",
                "after": "0 passed, 0 failed, 2 errors",
                "files": ["shop/cart.py", f"shop/{TRICKY}.py", "a", "b", "c"],
            },
        ),
        *tool_result_lines(
            console, "run_command", "line\n" * 12, True, seconds=2.0, expand_hint=True
        ),
        *tool_result_lines(
            console,
            "edit_file",
            f"ERROR {TRICKY}\nHINT read it first",
            False,
            error_code="TOOL_FAILED",
        ),  # fmt: skip
        approval_panel(console, request),
        summary_card(console, run),
        *error_block(console, stop),
        context_bar(console, 50, 100),
        context_bar(console, 75, 100),
        context_bar(console, 95, 100),
        tracker.render(12.0, g, console.width),
    ]
    return items


def check_layout(width: int, theme: str, plain: bool) -> list[str]:
    """Problems found for one layout; an empty list means it is fine."""
    console, buffer = make_test_console(width, theme, plain)
    for item in samples(console):
        console.print(item)
    raw = buffer.getvalue()
    label = f"{'plain' if plain else theme}@{width}"
    problems: list[str] = []
    text = ANSI.sub("", raw)
    for line in text.splitlines():
        if cell_len(line) > width:
            problems.append(f"{label}: line is {cell_len(line)} columns wide: {line[:50]!r}")
            break
    if plain and ANSI.search(raw):
        problems.append(f"{label}: plain output contains escape codes")
    if plain and not text.isascii():
        bad = next(ch for ch in text if not ch.isascii())
        problems.append(f"{label}: plain output contains non-ASCII {bad!r}")
    if theme == "mono" and not plain and COLOUR.search(raw):
        problems.append(f"{label}: mono theme emitted colour codes")
    if TRICKY not in " ".join(text.split()):
        problems.append(f"{label}: square brackets did not show literally")
    return problems


def render_matrix() -> tuple[int, list[str]]:
    """(number of layouts checked, problems)."""
    problems: list[str] = []
    count = 0
    for theme, plain in LOOKS:
        for width in WIDTHS:
            count += 1
            problems += check_layout(width, theme, plain)
    return count, problems
