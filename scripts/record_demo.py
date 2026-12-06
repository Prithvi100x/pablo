"""Record a real Pablo run (real model, real tools, real UI) as a screenshot and an animation.

    .venv/bin/python scripts/record_demo.py --model qwen3:4b-instruct

Writes docs/demo/demo.svg (the whole run) and docs/demo/demo-animated.svg (the same run, replayed:
each line appears in the order it was printed, with the waiting compressed so it plays in about
20 seconds, then loops). Nothing is scripted: the model's replies come from the server. The only
stand-in is the person at the keyboard, who answers "y" to every approval prompt.
"""

from __future__ import annotations

import argparse
import asyncio
import re
import tempfile
import time
from pathlib import Path
from typing import Any

from capture_ui import make_console, terminal_theme  # type: ignore[import-not-found]
from rich.prompt import Prompt
from rich.text import Text

import pablo.cli as cli
import pablo.runtime.verify as verify_module
from pablo.safety.permissions import Mode
from pablo.ui import ConsoleUI

OUT = Path(__file__).resolve().parent.parent / "docs" / "demo"
TASK = "Make the tests pass."
FILES = {
    "stats.py": (
        "def mean(values):\n"
        '    """The average of a non-empty list of numbers."""\n'
        "    return sum(values) / (len(values) + 1)\n\n\n"
        "def median(values):\n"
        '    """The middle value; for an even count, the average of the two middle values."""\n'
        "    ordered = sorted(values)\n"
        "    mid = len(ordered) // 2\n"
        "    return ordered[mid]\n"
    ),
    "test_stats.py": (
        "import unittest\n\nfrom stats import mean, median\n\n\n"
        "class Stats(unittest.TestCase):\n"
        "    def test_mean(self):\n"
        "        self.assertEqual(mean([2, 4, 6]), 4)\n\n"
        "    def test_median_odd(self):\n"
        "        self.assertEqual(median([3, 1, 2]), 2)\n\n"
        "    def test_median_even(self):\n"
        "        self.assertEqual(median([4, 1, 3, 2]), 2.5)\n"
    ),
}


def project() -> Path:
    root = Path(tempfile.mkdtemp(prefix="pablo-demo-"))
    for name, text in FILES.items():
        (root / name).write_text(text)
    return root


def record(model: str, width: int, verify: bool) -> tuple[Any, list[tuple[float, int]]]:
    console = make_console(width, "dark")
    cli.console = console
    marks: list[tuple[float, int]] = []  # (seconds since start, lines printed so far)
    started = time.monotonic()
    original_print = console.print

    def timed_print(*args: Any, **kwargs: Any) -> None:
        original_print(*args, **kwargs)
        lines = console.export_text(styles=False, clear=False).count("\n")
        marks.append((time.monotonic() - started, lines))

    console.print = timed_print  # type: ignore[method-assign]
    # display only: show the interpreter as "python3" rather than this machine's venv path (the
    # detection itself is the real one, and python3 runs the same unittest suite)
    verify_module.sys = type("S", (), {"executable": "python3"})()  # type: ignore[assignment]
    session = cli.build_session(
        workspace=project(), model=model, endpoint=None, profile=None, profiles_file=None,
        context=None, mode=Mode.AUTO_EDIT, max_steps=20, interactive=True, snapshots=False,
        resume=None, verify=verify,
    )  # fmt: skip
    session.ui = ConsoleUI(console, max_steps=20)
    session.approver = session.ui.approve
    Prompt.ask = staticmethod(lambda *a, **k: "y")  # type: ignore[method-assign,assignment]
    flag = " --verify" if verify else ""
    console.print(Text(f'$ pablo run "{TASK}" -m {model} --mode auto-edit{flag}', "pablo.muted"))
    header = Text("pablo", style="bold")  # cli._header, with the temp folder shown as ~/stats-demo
    header.append(" · ", style="pablo.faint")
    header.append(session.profile.name, style="pablo.accent")
    header.append(f" · {session.profile.tool_protocol} · mode auto-edit · ~/stats-demo",
                  style="pablo.muted")  # fmt: skip
    console.print(header)
    result = asyncio.run(session.run_task(TASK))
    print(f"status={result.status} steps={result.steps} seconds={time.monotonic() - started:.0f}")
    return console, marks


def animate(svg: str, marks: list[tuple[float, int]], play: float = 18.0, hold: float = 5.0) -> str:
    """Reveal each line of a Rich SVG at the moment it was printed (compressed), then loop."""
    if not marks:
        return svg
    # every print gets at least a short beat and long waits are capped; then it is scaled to `play`
    line_time: dict[int, float] = {}
    clock = last_t = 0.0
    last_line = 0
    for t, lines in marks:
        clock += min(max(t - last_t, 0.15), 2.5)
        for n in range(last_line, lines):
            line_time[n] = clock
        last_t, last_line = t, lines
    scale = play / max(clock, 0.001)
    total = play + hold
    css = []
    for n, at in sorted(line_time.items()):
        start = 100 * at * scale / total
        css.append(
            f"@keyframes k{n}{{0%,{start:.2f}%{{opacity:0}}{min(start + 0.3, 100):.2f}%,100%"
            f"{{opacity:1}}}}.L{n}{{opacity:0;animation:k{n} {total:.1f}s linear infinite}}"
        )
    # Rich gives every text run a clip path named after its line (...-line-<n>): group by line
    out = re.sub(
        r'(<text[^>]*clip-path="url\(#[\w-]+-line-(\d+)\)"[^>]*>.*?</text>)',
        lambda m: f'<g class="L{m.group(2)}">{m.group(1)}</g>',
        svg,
        flags=re.S,
    )
    return out.replace("</style>", "\n" + "\n".join(css) + "\n</style>", 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3:4b-instruct")
    ap.add_argument("--width", type=int, default=92)
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    console, marks = record(args.model, args.width, not args.no_verify)
    stem = "demo" if not args.no_verify else "demo-loop"
    still = console.export_svg(title="pablo run", theme=terminal_theme("dark"), clear=False)
    (args.out / f"{stem}.svg").write_text(still, encoding="utf-8")
    (args.out / f"{stem}-animated.svg").write_text(animate(still, marks), encoding="utf-8")
    (args.out / f"{stem}.txt").write_text(console.export_text(styles=False), encoding="utf-8")
    print("wrote", args.out / f"{stem}.svg", "and", args.out / f"{stem}-animated.svg")


if __name__ == "__main__":
    main()
