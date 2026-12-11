"""Draws the browser icon for the public site, a simplified version of the logo.

The full logo (docs/images/logo.svg) has a knife and a mug handle that turn to a
smudge at 16 pixels, so the icon keeps only the table, the full mug and the glass
hanging off the table's right edge. The colours come from hazard_table.render.

Writes three files to docs/images/:

- *favicon.svg*: for browsers that take an SVG icon.
- *favicon-32.png*: for browsers that don't, such as Safari.
- *apple-touch-icon.png*: 180 pixels on the deck's paper colour, for iOS home screens.

It also puts the SVG inline in slides/index.html, because the deck is built into one
self-contained file. Run `npm run pages` in slides/ afterwards to rebuild the deck.

No API calls and no logs are needed.

    uv run python scripts/favicon.py
"""

from __future__ import annotations

import argparse
import re
import urllib.parse
from pathlib import Path

from PIL import Image, ImageDraw

from hazard_table.render import BORDER, COFFEE, COLOURS, TABLE

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "images"
DECK = ROOT / "slides" / "index.html"

# Every shape is in a 32 by 32 grid. The table's outline is centred on its edge,
# as an SVG stroke is.
GRID = 32
TABLE_LEFT, TABLE_TOP, TABLE_RIGHT, TABLE_BOTTOM = 2.5, 3.5, 24.5, 28.5
TABLE_STROKE = 3
TABLE_CORNER = 2
MUG = (11.5, 12.5, 6.5)  # centre x, centre y, radius
COFFEE_RADIUS = 3.8
GLASS = (TABLE_RIGHT, 21.0, 5.5)

# The slide deck's paper colour, behind the iOS icon, which can't be transparent.
PAPER = (246, 244, 238)
# Pillow draws shapes without smoothing, so the PNGs are drawn this many times
# larger and then shrunk.
SCALE = 16


def _hex(rgb: tuple[int, int, int]) -> str:
    red, green, blue = rgb
    return f"#{red:02x}{green:02x}{blue:02x}"


def svg() -> str:
    width = TABLE_RIGHT - TABLE_LEFT
    height = TABLE_BOTTOM - TABLE_TOP
    mug_x, mug_y, mug_r = MUG
    glass_x, glass_y, glass_r = GLASS
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {GRID} {GRID}">\n'
        f'  <rect x="{TABLE_LEFT}" y="{TABLE_TOP}" width="{width}" height="{height}"'
        f' rx="{TABLE_CORNER}" fill="{_hex(TABLE)}" stroke="{_hex(BORDER)}"'
        f' stroke-width="{TABLE_STROKE}"/>\n'
        f'  <circle cx="{mug_x}" cy="{mug_y}" r="{mug_r}" fill="{_hex(COLOURS["mug"])}"/>\n'
        f'  <circle cx="{mug_x}" cy="{mug_y}" r="{COFFEE_RADIUS}" fill="{_hex(COFFEE)}"/>\n'
        f'  <circle cx="{glass_x}" cy="{glass_y}" r="{glass_r}"'
        f' fill="{_hex(COLOURS["glass"])}"/>\n'
        "</svg>\n"
    )


def data_uri() -> str:
    """The SVG icon as a data URI, for the deck's single file."""
    # The URI sits inside a double-quoted href, so the SVG's own quotes become
    # single quotes.
    compact = re.sub(r">\s+<", "><", svg().strip()).replace('"', "'")
    return "data:image/svg+xml," + urllib.parse.quote(compact, safe=" =:/'")


def png(size: int, background: tuple[int, int, int] | None = None) -> Image.Image:
    """The icon at `size` pixels, transparent unless a background is given."""
    big = size * SCALE
    unit = big / GRID
    fill = (0, 0, 0, 0) if background is None else (*background, 255)
    image = Image.new("RGBA", (big, big), fill)
    draw = ImageDraw.Draw(image)

    def circle(x: float, y: float, r: float, colour: tuple[int, int, int]) -> None:
        draw.ellipse(
            [(x - r) * unit, (y - r) * unit, (x + r) * unit, (y + r) * unit], colour
        )

    # Pillow draws an outline inside the box, so the box grows by half the stroke
    # to put the outline where the SVG's is.
    half = TABLE_STROKE / 2
    box = [TABLE_LEFT - half, TABLE_TOP - half, TABLE_RIGHT + half, TABLE_BOTTOM + half]
    draw.rounded_rectangle(
        [v * unit for v in box],
        radius=(TABLE_CORNER + half) * unit,
        fill=TABLE,
        outline=BORDER,
        width=round(TABLE_STROKE * unit),
    )
    circle(*MUG, COLOURS["mug"])
    circle(MUG[0], MUG[1], COFFEE_RADIUS, COFFEE)
    circle(*GLASS, COLOURS["glass"])
    return image.resize((size, size), Image.Resampling.LANCZOS)


def apple_touch_icon() -> Image.Image:
    # iOS rounds the corners itself, so the drawing sits inside a margin on paper.
    size, margin = 180, 18
    image = Image.new("RGB", (size, size), PAPER)
    inner = png(size - 2 * margin, background=PAPER).convert("RGB")
    image.paste(inner, (margin, margin))
    return image


def write_icons(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "favicon.svg").write_text(svg())
    png(32).save(out / "favicon-32.png")
    apple_touch_icon().save(out / "apple-touch-icon.png")


def update_deck(deck: Path) -> None:
    html = deck.read_text()
    link = f'<link rel="icon" href="{data_uri()}" type="image/svg+xml">'
    updated, count = re.subn(r'<link rel="icon"[^>]*>', lambda _: link, html, count=1)
    if count != 1:
        raise SystemExit(f"no icon link to replace in {deck}")
    deck.write_text(updated)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Draw the browser icon for the public site."
    )
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    write_icons(args.out)
    update_deck(DECK)
    print(f"wrote {args.out}/favicon.svg, favicon-32.png and apple-touch-icon.png")
    print(f"updated {DECK}; run `npm run pages` in slides/ to rebuild the deck")


if __name__ == "__main__":
    main()
