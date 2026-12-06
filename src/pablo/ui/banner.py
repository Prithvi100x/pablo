"""The PABLO banner: a six-line block logo with an amber to teal gradient, and fallbacks."""

from __future__ import annotations

from rich.console import Console, Group, RenderableType
from rich.text import Text

from pablo import __version__
from pablo.ui.theme import Palette, config_of, glyphs_for

FULL = (
    "██████╗  █████╗ ██████╗ ██╗      ██████╗ ",
    "██╔══██╗██╔══██╗██╔══██╗██║     ██╔═══██╗",
    "██████╔╝███████║██████╔╝██║     ██║   ██║",
    "██╔═══╝ ██╔══██║██╔══██╗██║     ██║   ██║",
    "██║     ██║  ██║██████╔╝███████╗╚██████╔╝",
    "╚═╝     ╚═╝  ╚═╝╚═════╝ ╚══════╝ ╚═════╝ ",
)
ASCII = (
    " ____   _    ____  _     ___  ",
    "|  _ \\ / \\  | __ )| |   / _ \\ ",
    "| |_) / _ \\ |  _ \\| |  | | | |",
    "|  __/ ___ \\| |_) | |__| |_| |",
    "|_|  /_/   \\_\\____/|____\\___/ ",
)
TAGLINE = "multi-agent harness for small local models"
FULL_MIN_WIDTH = 70  # narrower terminals get the one-line banner


def blend(start: str, end: str, t: float) -> str:
    """Linear blend of two #RRGGBB colours."""
    a = [int(start[i : i + 2], 16) for i in (1, 3, 5)]
    b = [int(end[i : i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(a, b, strict=True))


def _gradient_line(line: str, palette: Palette) -> Text:
    text = Text(no_wrap=True, overflow="crop")
    if palette.gradient is None:
        text.append(line, style="bold")
        return text
    start, end = palette.gradient
    span = max(len(line) - 1, 1)
    for i, ch in enumerate(line):
        text.append(ch, style=blend(start, end, i / span) if ch != " " else None)
    return text


def compact_banner(console: Console, *, tagline: bool = True) -> Text:
    g = glyphs_for(console)
    line = Text()
    line.append("| " if g.ascii else "▌ ", style="pablo.accent")
    line.append("pablo", style="bold")
    line.append(f" {__version__}", style="pablo.muted")
    if tagline:
        line.append(f" {g.sep} {TAGLINE}", style="pablo.muted")
    return line


def banner(console: Console) -> RenderableType:
    """The banner that fits this terminal: full, compact, or ASCII."""
    cfg = config_of(console)
    g = glyphs_for(console)
    if console.width < FULL_MIN_WIDTH:
        return compact_banner(console, tagline=console.width >= 52)
    art = ASCII if g.ascii else FULL
    lines: list[RenderableType] = [_gradient_line(row, cfg.palette) for row in art]
    sub = Text()
    sub.append(f"v{__version__}", style="pablo.accent")
    sub.append(f" {g.sep} {TAGLINE}", style="pablo.muted")
    return Group(*lines, sub)
