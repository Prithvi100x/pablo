"""Pablo logo set. One geometry, several colourways. viewBox is 64x64."""
from __future__ import annotations

from pathlib import Path

AMBER, TEAL, INK, WHITE = "#F5A623", "#2DD4BF", "#0F1115", "#FFFFFF"
TEAL_DARK = "#0D9488"

# The P: a bracket-like frame with chamfered corners (the harness) ...
FRAME = (
    "M10 14 L18 6 H44 L56 18 V34 L46 46 H24 V58 H10 Z "
    "M24 16 H41 L46 21 V31 L41 36 H24 Z"
)
# ... holding a square core (the small model) ...
CORE = '<rect x="30" y="21" width="10" height="10" rx="2" fill="{c}"/>'
# ... and a prompt cursor  >_  growing out of its foot.
CURSOR = (
    '<path d="M30 49 L38 54 L30 59" fill="none" stroke="{c}" stroke-width="4" '
    'stroke-linecap="round" stroke-linejoin="round"/>'
    '<rect x="42" y="56" width="12" height="4" rx="2" fill="{c}"/>'
)


def mark(frame: str, core: str, cursor: str | None, with_cursor: bool = True) -> str:
    parts = [f'<path d="{FRAME}" fill="{frame}" fill-rule="evenodd"/>', CORE.format(c=core)]
    if with_cursor:
        parts.append(CURSOR.format(c=cursor or frame))
    return "".join(parts)


def svg(body: str, bg: str | None = None, rx: int = 0) -> str:
    background = f'<rect width="64" height="64" rx="{rx}" fill="{bg}"/>' if bg else ""
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" width="512" height="512" '
        f'role="img" aria-label="Pablo logo">{background}{body}</svg>\n'
    )


# B: a solid faceted P whose counter (the hole) is a prompt chevron; an underscore sits at its foot.
# Pure evenodd path, no <mask>: masks render inconsistently on GitHub, favicons and some viewers.
B_SHAPE = (
    "M10 14 L18 6 H44 L56 18 V34 L46 46 H24 V58 H10 Z "
    "M26 16 H33 L46 27 L33 38 H26 L38 27 Z"
)
B_UNDERSCORE = '<rect x="30" y="52" width="24" height="6" rx="3" fill="{c}"/>'


def variant_b(solid: str, accent: str) -> str:
    return f'<path d="{B_SHAPE}" fill="{solid}" fill-rule="evenodd"/>' + B_UNDERSCORE.format(c=accent)


def icon(inner: str, scale: float = 0.82) -> str:
    """App icon: ink rounded square, mark centred (its bbox centre is 33,33)."""
    t = 32 - 33 * scale
    return svg(f'<g transform="translate({t:.2f} {t:.2f}) scale({scale})">{inner}</g>', bg=INK, rx=14)


FILES = {
    "pablo-logo-a.svg": svg(mark(TEAL, AMBER, TEAL)),
    "pablo-logo-b.svg": svg(variant_b(TEAL, AMBER)),
    "pablo-icon-c.svg": icon(mark(TEAL, AMBER, TEAL)),
    "pablo-logo-white.svg": svg(mark(WHITE, WHITE, WHITE)),
    "pablo-logo-on-light.svg": svg(mark(INK, AMBER, TEAL_DARK)),
    "pablo-favicon.svg": svg(mark(TEAL, AMBER, TEAL, with_cursor=False)),
}

if __name__ == "__main__":
    out = Path(__file__).parent
    for name, text in FILES.items():
        (out / name).write_text(text, encoding="utf-8")
    print("wrote", ", ".join(FILES))
