"""Theme and configuration: how Pablo decides what to look like."""

from __future__ import annotations

import io

import pytest
from rich.console import Console

from pablo.ui.theme import (
    ASCII_GLYPHS,
    BACKGROUND,
    PALETTES,
    UNICODE_GLYPHS,
    PabloConsole,
    UIConfig,
    glyphs_for,
    resolve_config,
)


# ---------- configuration precedence ----------
def test_default_is_auto_which_is_dark() -> None:
    cfg = resolve_config(env={})
    assert cfg.theme == "dark" and cfg.banner and cfg.live and not cfg.plain and not cfg.ascii_only


def test_flag_beats_environment_beats_no_color() -> None:
    assert resolve_config("light", env={"PABLO_THEME": "mono", "NO_COLOR": "1"}).theme == "light"
    assert resolve_config(env={"PABLO_THEME": "light", "NO_COLOR": "1"}).theme == "light"
    assert resolve_config(env={"NO_COLOR": "1"}).theme == "mono"


def test_empty_no_color_is_ignored_as_the_standard_says() -> None:
    assert resolve_config(env={"NO_COLOR": ""}).theme == "dark"


def test_auto_reads_colorfgbg() -> None:
    assert resolve_config(env={"COLORFGBG": "0;15"}).theme == "light"
    assert resolve_config(env={"COLORFGBG": "15;0"}).theme == "dark"


def test_unknown_theme_says_where_it_came_from() -> None:
    with pytest.raises(ValueError, match="--theme 'neon'.*dark, light, mono, auto"):
        resolve_config("neon", env={})
    with pytest.raises(ValueError, match="PABLO_THEME 'neon'"):
        resolve_config(env={"PABLO_THEME": "neon"})


def test_plain_means_no_colour_no_boxes_ascii_no_banner_no_animation() -> None:
    cfg = resolve_config("dark", plain=True, env={})
    assert cfg.plain and cfg.theme == "mono" and cfg.ascii_only
    assert not cfg.banner and not cfg.live
    assert resolve_config(env={"PABLO_PLAIN": "1"}).plain


def test_no_banner_and_other_switches() -> None:
    assert not resolve_config(no_banner=True, env={}).banner
    assert resolve_config(env={"PABLO_ASCII": "1"}).ascii_only
    assert not resolve_config(env={"PABLO_NO_LIVE": "1"}).live
    assert resolve_config(env={"PABLO_DEBUG": "yes"}).debug and not resolve_config(env={}).debug
    assert not resolve_config(env={"PABLO_PLAIN": "0"}).plain


# ---------- palettes ----------
def _luminance(hex_colour: str) -> float:
    def channel(i: int) -> float:
        c = int(hex_colour[i : i + 2], 16) / 255
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    return 0.2126 * channel(1) + 0.7152 * channel(3) + 0.0722 * channel(5)


def _contrast(a: str, b: str) -> float:
    hi, lo = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


@pytest.mark.parametrize("name", ["dark", "light"])
def test_every_text_colour_is_readable(name: str) -> None:
    """WCAG AA: 4.5:1 for body text. `faint` is for borders and rules only, so it is exempt."""
    palette, background = PALETTES[name], BACKGROUND[name]
    for field in ("accent", "tool", "text", "muted", "ok", "warn", "err"):
        ratio = _contrast(getattr(palette, field), background)
        assert ratio >= 4.5, f"{name}.{field} {getattr(palette, field)} is only {ratio:.1f}:1"


def test_brand_colours_are_the_specified_ones() -> None:
    dark = PALETTES["dark"]
    assert dark.accent == "#F5A623" and dark.tool == "#2DD4BF" and dark.text == "#E5E7EB"
    assert dark.faint == "#6B7280"  # the brand grey, kept for borders


def test_mono_palette_has_no_colours() -> None:
    mono = PALETTES["mono"]
    for field in ("accent", "tool", "text", "muted", "faint", "ok", "warn", "err"):
        assert "#" not in getattr(mono, field)
    assert mono.gradient is None


# ---------- glyphs ----------
def test_glyph_sets_cover_the_same_symbols() -> None:
    assert UNICODE_GLYPHS.__dataclass_fields__.keys() == ASCII_GLYPHS.__dataclass_fields__.keys()
    for field in ASCII_GLYPHS.__dataclass_fields__:
        value = getattr(ASCII_GLYPHS, field)
        text = "".join(value) if isinstance(value, tuple) else str(value)
        assert text.isascii(), f"ascii glyph {field} is not ASCII"


def test_ascii_glyphs_when_asked_or_when_the_terminal_cannot_show_unicode() -> None:
    utf = PabloConsole(UIConfig(), file=io.StringIO(), legacy_windows=False, _environ={})
    assert glyphs_for(utf) is UNICODE_GLYPHS
    assert glyphs_for(PabloConsole(UIConfig(ascii_only=True), file=io.StringIO())) is ASCII_GLYPHS

    class Latin1(io.StringIO):
        encoding = "ascii"

    old = PabloConsole(UIConfig(), file=Latin1(), legacy_windows=False, _environ={})
    assert glyphs_for(old) is ASCII_GLYPHS
    assert glyphs_for(Console(file=Latin1())) is ASCII_GLYPHS  # a plain rich Console works too


# ---------- the shared console ----------
def test_configure_restyles_the_same_object_in_place() -> None:
    buf = io.StringIO()
    console = PabloConsole(
        resolve_config("dark", env={}), file=buf, force_terminal=True, color_system="truecolor",
        _environ={},
    )  # fmt: skip
    console.print("hi", style="pablo.ok")
    coloured = buf.getvalue()
    assert "\x1b[38" in coloured
    same = console
    console.configure(resolve_config("dark", plain=True, env={}))
    assert console is same and console.config.plain
    buf.truncate(0)
    buf.seek(0)
    console.print("hi", style="pablo.ok")
    assert "\x1b" not in buf.getvalue()


def test_mono_keeps_bold_but_drops_colour() -> None:
    buf = io.StringIO()
    console = PabloConsole(
        resolve_config("mono", env={}), file=buf, force_terminal=True, color_system="truecolor",
        _environ={},
    )  # fmt: skip
    console.print("title", style="pablo.title")
    out = buf.getvalue()
    assert "\x1b[1m" in out and "38;" not in out


def test_a_plain_rich_console_still_gets_the_style_names() -> None:
    from pablo.ui.theme import ensure_theme

    console = Console(file=io.StringIO())
    ensure_theme(console)
    assert console.get_style("pablo.accent") is not None


# ---------- ASCII mode at the console level ----------
def test_ascii_mode_swaps_pablos_symbols_one_for_one() -> None:
    buf = io.StringIO()
    console = PabloConsole(UIConfig(ascii_only=True), file=buf, width=80)
    console.print("a · b ✓ c ✗ d – e × f ── g")
    assert buf.getvalue() == "a - b + c x d - e x f -- g\n"  # same width as the original
    unicode_buf = io.StringIO()
    PabloConsole(UIConfig(), file=unicode_buf, width=80).print("a · ✓")
    assert unicode_buf.getvalue() == "a · ✓\n"  # untouched when Unicode is fine


def test_ascii_mode_makes_rich_draw_ascii_tables_and_panels() -> None:
    from rich.panel import Panel
    from rich.table import Table

    buf = io.StringIO()
    console = PabloConsole(UIConfig(ascii_only=True), file=buf, width=40, _environ={})
    table = Table("run id", "steps")
    table.add_row("r_1", "3")
    console.print(table)
    console.print(Panel("hello"))
    out = buf.getvalue()
    assert out.isascii() and "+--" in out and "|" in out
    assert console.options.ascii_only


def test_ascii_mode_leaves_the_users_own_text_alone() -> None:
    buf = io.StringIO()
    PabloConsole(UIConfig(ascii_only=True), file=buf, width=80).print("café naïve 日本語")
    assert "café naïve 日本語" in buf.getvalue()  # only Pablo's own symbols are swapped
