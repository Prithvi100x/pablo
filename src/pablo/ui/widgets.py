"""Small reusable pieces: number formats, the context bar, risk badges, cards."""

from __future__ import annotations

from typing import Literal

from rich import box
from rich.console import Console, RenderableType
from rich.panel import Panel
from rich.text import Text

from pablo.ui.theme import config_of, glyphs_for

Level = Literal["ok", "warn", "err"]

# Context fullness: green below 70%, yellow from 70% up to (not including) 90%, red from 90%.
WARN_AT = 70
ERR_AT = 90


def fmt_tokens(n: int) -> str:
    if n < 1000:
        return str(n)
    value = f"{n / 1000:.1f}"
    return f"{value.removesuffix('.0')}k"


def fmt_duration(seconds: float) -> str:
    if seconds < 10:
        return f"{seconds:.1f}s"
    if seconds < 60:
        return f"{round(seconds)}s"
    minutes, rest = divmod(round(seconds), 60)
    return f"{minutes}m {rest:02d}s"


def short(value: object, limit: int = 70, ellipsis: str = "…") -> str:
    text = str(value).replace("\n", "\\n")
    return text if len(text) <= limit else text[: max(limit - len(ellipsis), 1)] + ellipsis


_ASCII_MAP = str.maketrans(
    {
        "✓": "+",
        "✗": "x",
        "✖": "x",
        "·": "-",
        "…": "...",
        "→": "->",
        "━": "-",
        "●": "*",
        "▶": ">",
        "↻": "~",
    }
)


def asciify(text: str) -> str:
    """Swap the symbols Pablo itself uses for ASCII (text written by the model is left alone)."""
    return text.translate(_ASCII_MAP)


def fit_line(console: Console, line: Text, width: int | None = None) -> Text:
    """Cut a one-line Text to the terminal width, ending in the glyph set's ellipsis."""
    limit = max((width or console.width) - 1, 8)
    if line.cell_len <= limit:
        return line
    ellipsis = glyphs_for(console).ellipsis
    line.truncate(limit - len(ellipsis), overflow="crop")
    line.append(ellipsis, style="pablo.faint")
    return line


def context_level(pct: float) -> Level:
    if pct >= ERR_AT:
        return "err"
    if pct >= WARN_AT:
        return "warn"
    return "ok"


def context_bar(console: Console, used: int, cap: int, *, width: int = 20) -> Text:
    """A bar like `████░░░░ 62%` that turns yellow at 70% and red at 90%."""
    g = glyphs_for(console)
    pct = 100 * used / cap if cap else 0.0
    filled = min(width, round(width * pct / 100))
    style = f"pablo.{context_level(pct)}"
    bar = Text()
    bar.append(g.bar_full * filled, style=style)
    bar.append(g.bar_empty * (width - filled), style="pablo.faint")
    bar.append(f" {round(pct)}%", style=style)
    return bar


RISK_INFO: dict[str, tuple[str, Level, str]] = {
    "read": ("LOW", "ok", "reads only"),
    "write": ("MEDIUM", "warn", "changes files"),
    "exec": ("HIGH", "err", "runs a command"),
}


def risk_badge(console: Console, risk: str) -> Text:
    """`MEDIUM · changes files`. Reverse video in colour themes, [BRACKETS] in plain mode."""
    label, level, what = RISK_INFO.get(risk, (risk.upper(), "warn", "needs your OK"))
    if config_of(console).plain:
        return Text(f"[{label}] {what}")
    badge = Text()
    badge.append(f" {label} ", style=f"pablo.badge.{level}")
    badge.append(f" {what}", style=f"pablo.{level}")
    return badge


def card(
    console: Console,
    body: RenderableType,
    *,
    title: str | Text | None = None,
    level: str = "border",
    subtitle: str | None = None,
) -> RenderableType:
    """A bordered panel, or in plain mode a header line followed by the body, with no box."""
    from rich.console import Group  # local: keeps the import list short at the top

    if config_of(console).plain:
        head = Text(f"== {title.plain if isinstance(title, Text) else title} ==") if title else None
        return Group(head, body) if head else body
    return Panel(
        body,
        title=title,
        title_align="left",
        subtitle=subtitle,
        subtitle_align="right",
        border_style=f"pablo.{level}",
        box=box.ROUNDED,
        padding=(0, 1),
        expand=True,
    )
