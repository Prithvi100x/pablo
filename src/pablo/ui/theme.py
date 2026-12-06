"""Colours, glyphs and the shared console. Every other UI module asks this one how to look.

Brand: amber #F5A623 is the accent, teal #2DD4BF the secondary, ink #0F1115 the logo background.
Pablo never paints a background in the terminal (that fights the user's own theme); the ink colour
is for logos and docs. Secondary text uses a lighter grey than the brand's #6B7280 because that grey
is only 3.9:1 on ink, below the 4.5:1 that tests/test_ui_theme.py enforces for every text colour.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from rich.console import Console, ConsoleOptions, RenderableType
from rich.errors import MissingStyle
from rich.segment import Segment
from rich.theme import Theme

THEMES = ("dark", "light", "mono")
THEME_CHOICES = (*THEMES, "auto")

BRAND_AMBER = "#F5A623"
BRAND_TEAL = "#2DD4BF"
BRAND_INK = "#0F1115"


@dataclass(frozen=True)
class Palette:
    name: str
    accent: str  # amber: prompt, step markers, titles
    tool: str  # teal: tool names, information
    text: str
    muted: str  # readable secondary text
    faint: str  # borders and rules only; never body text
    ok: str
    warn: str
    err: str
    gradient: tuple[str, str] | None  # banner colours, left to right


DARK = Palette(
    "dark", accent=BRAND_AMBER, tool=BRAND_TEAL, text="#E5E7EB", muted="#9CA3AF", faint="#6B7280",
    ok="#34D399", warn="#FBBF24", err="#F87171", gradient=(BRAND_AMBER, BRAND_TEAL),
)  # fmt: skip
LIGHT = Palette(
    "light", accent="#B45309", tool="#0F766E", text="#111827", muted="#4B5563", faint="#9CA3AF",
    ok="#15803D", warn="#B45309", err="#B91C1C", gradient=("#B45309", "#0F766E"),
)  # fmt: skip
# Mono carries meaning with bold, dim and symbols, never with colour.
MONO = Palette(
    "mono", accent="bold", tool="bold", text="", muted="dim", faint="dim",
    ok="bold", warn="bold", err="bold", gradient=None,
)  # fmt: skip
PALETTES = {p.name: p for p in (DARK, LIGHT, MONO)}

# Text colours are checked against this background by the contrast test.
BACKGROUND = {"dark": BRAND_INK, "light": "#FFFFFF"}


def rich_theme(p: Palette) -> Theme:
    """Semantic style names. UI code says 'pablo.ok', never a colour."""
    return Theme(
        {
            "pablo.accent": p.accent,
            "pablo.title": f"bold {p.accent}".strip(),
            "pablo.tool": p.tool,
            "pablo.text": p.text,
            "pablo.muted": p.muted,
            "pablo.faint": p.faint,
            "pablo.ok": p.ok,
            "pablo.warn": p.warn,
            "pablo.err": f"bold {p.err}" if p.err != "bold" else "bold",
            "pablo.border": p.faint,
            "pablo.note": f"italic {p.muted}".strip(),
            "pablo.badge.ok": f"reverse {p.ok}".strip(),
            "pablo.badge.warn": f"reverse {p.warn}".strip(),
            "pablo.badge.err": f"bold reverse {p.err}".replace("bold reverse bold", "bold reverse"),
        }
    )


@dataclass(frozen=True)
class Glyphs:
    dot: str
    play: str
    ok: str
    fail: str
    retry: str
    ellipsis: str
    rule: str
    bar_full: str
    bar_empty: str
    sep: str
    arrow: str
    spinner: tuple[str, ...]
    ascii: bool = False


UNICODE_GLYPHS = Glyphs(
    dot="●", play="▶", ok="✓", fail="✗", retry="↻", ellipsis="…", rule="━", bar_full="█",
    bar_empty="░", sep="·", arrow="→", spinner=tuple("⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"), ascii=False,
)  # fmt: skip
ASCII_GLYPHS = Glyphs(
    dot="*", play=">", ok="+", fail="x", retry="~", ellipsis="...", rule="-", bar_full="#",
    bar_empty=".", sep="|", arrow="->", spinner=tuple("|/-\\"), ascii=True,
)  # fmt: skip


@dataclass(frozen=True)
class UIConfig:
    theme: str = "dark"
    plain: bool = False  # no colour, no boxes, ASCII only, no spinner: for logs and screen readers
    banner: bool = True
    ascii_only: bool = False
    live: bool = True  # the animated status line (also off when output is not a terminal)
    debug: bool = False

    @property
    def palette(self) -> Palette:
        return PALETTES["mono" if self.plain else self.theme]


def _truthy(value: str | None) -> bool:
    return value is not None and value.strip().lower() not in ("", "0", "false", "no", "off")


def _auto_theme(env: Mapping[str, str]) -> str:
    """COLORFGBG is 'foreground;background' in ANSI colours; a background of 7 or 15 is light."""
    parts = env.get("COLORFGBG", "").split(";")
    return "light" if parts and parts[-1] in ("7", "15") else "dark"


def resolve_config(
    theme: str | None = None,
    *,
    plain: bool | None = None,
    no_banner: bool = False,
    debug: bool = False,
    env: Mapping[str, str] | None = None,
) -> UIConfig:
    """Decide how Pablo looks. Order: command-line flag, then PABLO_* variables, then NO_COLOR."""
    env = os.environ if env is None else env
    is_plain = plain if plain is not None else _truthy(env.get("PABLO_PLAIN"))
    chosen, source = theme, "--theme"
    if chosen is None and env.get("PABLO_THEME"):
        chosen, source = env["PABLO_THEME"], "PABLO_THEME"
    if chosen is None:
        chosen = "mono" if env.get("NO_COLOR") else "auto"  # no-color.org: any non-empty value
    chosen = chosen.strip().lower()
    if chosen not in THEME_CHOICES:
        raise ValueError(
            f"{source} '{chosen}' is not a theme. Choose one of: dark, light, mono, auto."
        )
    if chosen == "auto":
        chosen = _auto_theme(env)
    return UIConfig(
        theme="mono" if is_plain else chosen,
        plain=is_plain,
        banner=not no_banner and not is_plain,
        ascii_only=is_plain or _truthy(env.get("PABLO_ASCII")),
        live=not is_plain and not _truthy(env.get("PABLO_NO_LIVE")),
        debug=debug or _truthy(env.get("PABLO_DEBUG")),
    )


def glyphs_for(console: Console, config: UIConfig | None = None) -> Glyphs:
    """ASCII symbols when asked, or when the terminal cannot show Unicode (old Windows consoles)."""
    cfg = config or config_of(console)
    if cfg.ascii_only or console.options.ascii_only or console.legacy_windows:
        return ASCII_GLYPHS
    return UNICODE_GLYPHS


# One-for-one swaps, so widths stay the same. A safety net for strings written without the glyph
# set in mind (and for older code): in ASCII mode nothing Pablo prints is non-ASCII.
_ASCII_1TO1 = str.maketrans(
    {"·": "-", "✓": "+", "✗": "x", "✖": "x", "–": "-", "—": "-", "×": "x", "─": "-", "━": "-",
     "…": ".", "→": ">", "≠": "!", "●": "*", "▶": ">", "↻": "~", "█": "#", "░": ".", "▌": "|"}
)  # fmt: skip


class PabloConsole(Console):
    """The one shared console. `configure` re-styles it in place because other modules import it.

    In ASCII mode (--plain, PABLO_ASCII) it reports an ASCII encoding, so Rich itself draws tables
    and panels with ASCII boxes, and it swaps Pablo's own symbols for ASCII ones on the way out.
    """

    config: UIConfig

    def __init__(self, config: UIConfig | None = None, **kwargs: Any) -> None:
        self.config = config or UIConfig()
        self._extra = dict(kwargs)
        self._legacy_windows = False
        super().__init__(**self._build_kwargs(self.config, kwargs))

    # Rich treats every Windows output without virtual-terminal support as an old console,
    # pipes and files included, and then writes through the console API in the OEM code page
    # (which crashed on "✓" when output was redirected). Only a real console is a legacy one.
    @property
    def legacy_windows(self) -> bool:  # WINDOWS-VERIFY
        return self._legacy_windows and self.is_terminal

    @legacy_windows.setter
    def legacy_windows(self, value: bool) -> None:
        self._legacy_windows = value

    @staticmethod
    def _build_kwargs(config: UIConfig, extra: dict[str, Any]) -> dict[str, Any]:
        kwargs: dict[str, Any] = {"theme": rich_theme(config.palette), "highlight": False}
        kwargs.update(extra)
        if config.plain:
            kwargs["color_system"] = None  # no escape codes at all, not even bold
        elif config.theme == "mono":
            kwargs["no_color"] = True  # keep bold and dim, drop every colour
        return kwargs

    @property
    def encoding(self) -> str:
        if self.config.ascii_only or self.config.plain:
            return "ascii"
        return super().encoding

    def render(
        self, renderable: RenderableType, options: ConsoleOptions | None = None
    ) -> Iterable[Segment]:
        segments = super().render(renderable, options)
        if not (self.config.ascii_only or self.config.plain):
            return segments
        return (
            seg if seg.control else Segment(seg.text.translate(_ASCII_1TO1), seg.style)
            for seg in segments
        )

    def configure(self, config: UIConfig) -> None:
        self.config = config
        Console.__init__(self, **self._build_kwargs(config, self._extra))


def make_console(config: UIConfig | None = None, **kwargs: Any) -> PabloConsole:
    return PabloConsole(config, **kwargs)


def config_of(console: Console) -> UIConfig:
    """The UIConfig behind a console. A plain rich Console (as tests make) gets the default look."""
    cfg = getattr(console, "config", None)
    return cfg if isinstance(cfg, UIConfig) else UIConfig(plain=False)


def ensure_theme(console: Console) -> None:
    """Make sure the semantic style names exist, even on a console Pablo did not create."""
    try:
        console.get_style("pablo.accent")
    except MissingStyle:
        console.push_theme(rich_theme(config_of(console).palette))
