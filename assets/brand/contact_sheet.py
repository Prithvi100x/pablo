"""Render every logo at 16/24/32/64/128 px so small-size legibility can be judged by eye."""
from __future__ import annotations

import io
import sys
from pathlib import Path

import cairosvg
from PIL import Image

SIZES = [16, 24, 32, 64, 128]
CELL = 140
HERE = Path(__file__).parent


def render(name: str, size: int, bg: tuple[int, int, int, int]) -> Image.Image:
    png = cairosvg.svg2png(url=str(HERE / name), output_width=size, output_height=size)
    im = Image.open(io.BytesIO(png)).convert("RGBA")
    canvas = Image.new("RGBA", im.size, bg)
    canvas.alpha_composite(im)
    return canvas


def main(names: list[str], out: str) -> None:
    sheet = Image.new("RGB", (len(SIZES) * CELL, len(names) * CELL), (40, 40, 48))
    for row, name in enumerate(names):
        bg = (255, 255, 255, 255) if "on-light" in name else (15, 17, 21, 255)
        x = 0
        for size in SIZES:
            im = render(name, size, bg)
            if size <= 32:  # enlarge without smoothing so the real pixels are visible
                im = im.resize((size * 4, size * 4), Image.NEAREST)
            sheet.paste(im.convert("RGB"), (x + (CELL - im.width) // 2, row * CELL + (CELL - im.height) // 2))
            x += CELL
    sheet.save(HERE / out)
    print("saved", HERE / out, sheet.size)


if __name__ == "__main__":
    main(sys.argv[2:] or sorted(p.name for p in HERE.glob("pablo-*.svg")), sys.argv[1] if len(sys.argv) > 1 else "contact.png")
