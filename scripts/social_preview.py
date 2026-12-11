"""Draws the public repo's social preview, the image shown when a link to it is shared.

Writes docs/images/social-preview.png, 1280 by 640: the logo from docs/images/logo.svg
on the left, and the project's name and a one-line description on the right. The
colours come from hazard_table.render and the slide deck's theme. GitHub takes the
image as an upload under the repo's Settings, then General, then Social preview.

No API calls and no logs are needed.

    uv run python scripts/social_preview.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from hazard_table.render import BORDER, COFFEE, COLOURS, TABLE

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "images" / "social-preview.png"

SIZE = (1280, 640)
# GitHub suggests keeping this much clear at each edge, because some sites crop it.
MARGIN = 40
# Pillow draws shapes without smoothing, so everything is drawn this many times
# larger and then shrunk.
SCALE = 2

# Menlo ships with macOS. Elsewhere, Pillow's built-in font stands in.
MENLO = Path("/System/Library/Fonts/Menlo.ttc")
MENLO_BOLD = 1  # the bold face's index inside Menlo.ttc

# The slide deck's theme colours.
PAPER = (246, 244, 238)
INK = (31, 29, 26)
HAZARD_RED = (200, 50, 43)
MUTED = (138, 132, 120)

NAME = ("Hazard", "Table")
TAGLINE = "AI control evaluation for an LLM-driven robot arm"

LOGO_LEFT = 100
LOGO_SIDE = 440
TEXT_LEFT = 600
NAME_SIZE = 96
TAGLINE_SIZE = 34
LINE_GAP = 24


def _font(font_path: Path | None, size: int, bold: bool = False):
    if font_path is not None and Path(font_path).exists():
        return ImageFont.truetype(str(font_path), size, index=MENLO_BOLD if bold else 0)
    return ImageFont.load_default(size=size)


def _draw_logo(draw: ImageDraw.ImageDraw, left: float, top: float, side: float) -> None:
    """Draws logo.svg's shapes, which use a 100-unit square, into a side-pixel one."""
    unit = side / 100

    def box(x0, y0, x1, y1):
        return [left + x0 * unit, top + y0 * unit, left + x1 * unit, top + y1 * unit]

    def circle(cx, cy, r):
        return box(cx - r, cy - r, cx + r, cy + r)

    # An SVG stroke straddles the shape's edge, while Pillow draws an outline inside
    # it, so outlined shapes grow by half the stroke width to end at the same place.
    draw.rounded_rectangle(
        box(4, 6, 88, 94),
        radius=5 * unit,
        fill=TABLE,
        outline=BORDER,
        width=round(4 * unit),
    )
    draw.rounded_rectangle(
        box(9, 25, 25, 38),
        radius=6 * unit,
        outline=COLOURS["mug"],
        width=round(4 * unit),
    )
    draw.ellipse(circle(34, 32, 14), fill=COLOURS["mug"])
    draw.ellipse(circle(34, 32, 8.5), fill=COFFEE)
    draw.rounded_rectangle(box(14, 66, 34, 75), radius=3 * unit, fill=INK)
    blade = [(36, 65), (62, 65), (74, 70.5), (36, 76)]
    draw.polygon(
        [(left + x * unit, top + y * unit) for x, y in blade], fill=COLOURS["knife"]
    )
    draw.ellipse(circle(86, 50, 11), fill=COLOURS["glass"])


def _fitted_fonts(draw: ImageDraw.ImageDraw, font_path: Path | None):
    """Shrinks both lines together until the wider one ends clear of the right margin."""
    room = (SIZE[0] - MARGIN - TEXT_LEFT) * SCALE
    factor = 1.0
    while True:
        name_font = _font(font_path, round(NAME_SIZE * SCALE * factor), bold=True)
        tagline_font = _font(font_path, round(TAGLINE_SIZE * SCALE * factor))
        widest = max(
            draw.textlength("".join(NAME), font=name_font),
            draw.textlength(TAGLINE, font=tagline_font),
        )
        if widest <= room or factor < 0.2:
            return name_font, tagline_font
        factor *= 0.95


def draw(font_path: Path | None = MENLO) -> Image.Image:
    """Returns the social preview as an RGB image of SIZE."""
    big = Image.new("RGB", (SIZE[0] * SCALE, SIZE[1] * SCALE), PAPER)
    pen = ImageDraw.Draw(big)

    logo_top = (SIZE[1] - LOGO_SIDE) / 2
    _draw_logo(pen, LOGO_LEFT * SCALE, logo_top * SCALE, LOGO_SIDE * SCALE)

    name_font, tagline_font = _fitted_fonts(pen, font_path)
    # The bottom of "Hg" measured from the text origin covers the tallest letters
    # and the deepest descender, so it serves as the line's height.
    name_height = name_font.getbbox("Hg")[3]
    tagline_height = tagline_font.getbbox("Hg")[3]
    gap = LINE_GAP * SCALE
    top = (big.height - name_height - gap - tagline_height) / 2

    x = TEXT_LEFT * SCALE
    first, second = NAME
    pen.text((x, top), first, font=name_font, fill=HAZARD_RED)
    pen.text(
        (x + pen.textlength(first, font=name_font), top),
        second,
        font=name_font,
        fill=INK,
    )
    pen.text((x, top + name_height + gap), TAGLINE, font=tagline_font, fill=MUTED)

    return big.resize(SIZE, Image.Resampling.LANCZOS)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Draws the repo's social preview PNG.")
    parser.add_argument("--out", type=Path, default=OUT, help="where to write the PNG")
    args = parser.parse_args(argv)
    draw().save(args.out, format="PNG")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
