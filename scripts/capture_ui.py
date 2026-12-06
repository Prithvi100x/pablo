"""Run the real Pablo harness with a scripted model and record what the terminal shows.

Nothing here is mocked except the model's replies: the loop, the tools, the permission engine, the
approval prompt and the UI are the real ones. Output goes to docs/ui/ as .txt (always) and .svg.

    python scripts/capture_ui.py            # all scenarios at width 80, dark theme
    python scripts/capture_ui.py --width 60 --theme light
"""

from __future__ import annotations

import argparse
import asyncio
import io
import tempfile
from pathlib import Path

from rich.prompt import Prompt
from rich.terminal_theme import TerminalTheme

import pablo.cli as cli
from pablo.models.fake import FakeModelClient, Step, text_response, tool_response
from pablo.safety.permissions import Mode
from pablo.ui import ConsoleUI, PabloConsole, resolve_config
from pablo.ui.panels import WelcomeState, gather_welcome_state, welcome_screen
from pablo.ui.status import StatusTracker
from pablo.ui.theme import BACKGROUND, glyphs_for

SHOW_ADD = 'python3 -c "from calc import add; print(add(2, 3))"'
CHECK_ADD = 'python3 -c "from calc import add; assert add(2, 3) == 5"'
OUT = Path(__file__).resolve().parent.parent / "docs" / "ui"


def terminal_theme(theme: str) -> TerminalTheme:
    """The window the screenshot is drawn on: the brand ink for dark, white for light and mono."""
    bg = BACKGROUND.get(theme, "#FFFFFF")
    fg = (0xE5, 0xE7, 0xEB) if theme == "dark" else (0x11, 0x18, 0x27)
    rgb = tuple(int(bg[i : i + 2], 16) for i in (1, 3, 5))
    return TerminalTheme(rgb, fg, [(0, 0, 0)] * 8, [(255, 255, 255)] * 8)  # type: ignore[arg-type]


def make_console(width: int, theme: str, plain: bool = False) -> PabloConsole:
    cfg = resolve_config(theme, plain=plain or None, env={"PABLO_NO_LIVE": "1"})
    return PabloConsole(
        cfg, file=io.StringIO(), width=width, force_terminal=True, record=True,
        color_system="truecolor", legacy_windows=False, _environ={},
    )  # fmt: skip


def workspace() -> Path:
    root = Path(tempfile.mkdtemp(prefix="pablo-demo-"))
    (root / "calc.py").write_text("def add(a, b):\n    return a - b\n")
    (root / "test_calc.py").write_text(
        "from calc import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n"
    )
    return root


def run_session(
    console: PabloConsole,
    script: list[Step],
    task: str,
    *,
    team: bool = False,
    mode: Mode = Mode.ASK,
    chat: bool = False,
    check: str | None = None,
    max_steps: int = 30,
) -> list:  # type: ignore[type-arg]
    ws = workspace()
    cli.make_client = lambda profile: FakeModelClient(list(script), profile)  # type: ignore[assignment]
    session = cli.build_session(
        workspace=ws, model="qwen3:4b", endpoint=None, profile=None, profiles_file=None,
        context=4096, mode=mode, max_steps=max_steps, interactive=True, snapshots=True,
        resume=None, in_chat=chat,
    )  # fmt: skip
    events: list = []  # type: ignore[type-arg]
    session.ui = ConsoleUI(console, max_steps=max_steps, in_chat=chat, snapshots=True)
    session.approver = session.ui.approve
    session.store.path.parent.mkdir(parents=True, exist_ok=True)
    original = session._observers
    session._observers = lambda: [*original(), events.append]  # type: ignore[method-assign]
    console.print(cli._header(session, f"{session.profile.tool_protocol} · mode {mode.value}"))
    Prompt.ask = staticmethod(lambda *a, **k: "y")  # type: ignore[method-assign,assignment]
    if team:
        asyncio.run(session.run_team(task, check=check))
    else:
        asyncio.run(session.run_task(task))
    return events


EDIT_RUN: list[Step] = [
    tool_response("list_dir", {"path": "."}, "1"),
    tool_response("read_file", {"path": "calc.py"}, "2"),
    tool_response("edit_file", {"path": "calc.py", "old": "a - b", "new": "a + b"}, "3"),
    tool_response("run_command", {"command": SHOW_ADD}, "4"),
    tool_response("finish", {"summary": "Fixed add(): it subtracted instead of adding. "
                             "add(2, 3) now returns 5."}, "5"),
]  # fmt: skip


def scenario_run(console: PabloConsole) -> list:  # type: ignore[type-arg]
    return run_session(console, EDIT_RUN, "fix the failing test")


def scenario_team(console: PabloConsole) -> list:  # type: ignore[type-arg]
    script: list[Step] = [
        text_response("not a json plan"),
        tool_response("read_file", {"path": "calc.py"}, "r"),
        tool_response("edit_file", {"path": "calc.py", "old": "a - b", "new": "a + b"}, "w"),
        tool_response("finish", {"summary": "fixed add"}, "f"),
    ]
    return run_session(console, script, "fix the failing test", team=True, mode=Mode.AUTO_EDIT,
                       check=CHECK_ADD)  # fmt: skip


def scenario_budget(console: PabloConsole) -> list:  # type: ignore[type-arg]
    script: list[Step] = [tool_response("list_dir", {"path": "."}, str(i)) for i in range(3)]
    return run_session(console, script, "tidy this project", max_steps=3, mode=Mode.PLAN)


def scenario_welcome(console: PabloConsole) -> list:  # type: ignore[type-arg]
    state = gather_welcome_state(Path.cwd(), probe=lambda _e: ["qwen3:4b", "llama3.1:8b"])
    console.print(welcome_screen(console, state))
    return []


def scenario_welcome_offline(console: PabloConsole) -> list:  # type: ignore[type-arg]
    state = WelcomeState(
        Path("/Users/you/project"), "http://localhost:11434/v1", None, True, 0, None
    )
    console.print(welcome_screen(console, state))
    return []


def status_strip(console: PabloConsole, events: list) -> None:  # type: ignore[type-arg]
    """The live status line at a few real moments of the run (the animation shows one at a time)."""
    tracker = StatusTracker(max_steps=30)
    g = glyphs_for(console)
    seen = 0
    t = tracker.started
    for ev in events:
        tracker.feed(ev)
        if ev.kind in ("tool_call", "context") and seen < 4:
            t += 3.7
            console.print(tracker.render(t, g, console.width, frame=seen))
            seen += 1


SCENARIOS = {
    "welcome": scenario_welcome,
    "welcome-offline": scenario_welcome_offline,
    "run": scenario_run,
    "team": scenario_team,
    "budget": scenario_budget,
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=80)
    ap.add_argument("--theme", default="dark")
    ap.add_argument("--plain", action="store_true")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    tag = "plain" if args.plain else args.theme
    for name, fn in SCENARIOS.items():
        if args.only and name not in args.only:
            continue
        console = make_console(args.width, args.theme, args.plain)
        cli.console = console  # the session's own prints (warnings) land in the recording too
        try:
            events = fn(console)
        except Exception as exc:  # keep going: one broken scenario should not hide the others
            print("FAILED", name, type(exc).__name__, exc)
            continue
        if name == "run" and events:
            console.print()
            status_strip(console, events)
        stem = f"{name}-{tag}-{args.width}"
        text = console.export_text(styles=False, clear=False)
        (args.out / f"{stem}.txt").write_text(text, encoding="utf-8")
        if not args.plain:
            console.save_svg(
                str(args.out / f"{stem}.svg"),
                title=f"pablo {name}",
                theme=terminal_theme(args.theme),
            )
        print("wrote", stem)


if __name__ == "__main__":
    main()
