"""Tests for the logo, docs/images/logo.svg, and scripts/social_preview.py. No API calls."""

import importlib.util
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image

from hazard_table.render import BORDER, COFFEE, COLOURS, TABLE

ROOT = Path(__file__).resolve().parents[1]
LOGO = ROOT / "docs" / "images" / "logo.svg"
PAPER = (246, 244, 238)
INK = "#1f1d1a"


def _module():
    spec = importlib.util.spec_from_file_location(
        "social_preview", ROOT / "scripts" / "social_preview.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["social_preview"] = module
    spec.loader.exec_module(module)
    return module


def _hex(rgb):
    return "#{:02x}{:02x}{:02x}".format(*rgb)


def test_logo_svg_uses_the_renderer_colours():
    root = ET.parse(LOGO).getroot()
    assert root.get("viewBox") == "0 0 100 100"
    used = {
        value.lower()
        for element in root.iter()
        for value in (element.get("fill"), element.get("stroke"))
        if value and value != "none"
    }
    expected = {
        _hex(TABLE),
        _hex(BORDER),
        _hex(COLOURS["mug"]),
        _hex(COFFEE),
        _hex(COLOURS["knife"]),
        _hex(COLOURS["glass"]),
        INK,
    }
    assert used == expected


def test_preview_is_1280_by_640_on_paper():
    image = _module().draw()
    assert image.mode == "RGB"
    assert image.size == (1280, 640)
    assert image.getpixel((5, 5)) == PAPER


def test_preview_shows_the_logo_colours():
    colours = {rgb for _, rgb in _module().draw().getcolors(maxcolors=1_000_000)}
    for name in ("mug", "glass", "knife"):
        assert COLOURS[name] in colours
    assert any(
        all(abs(c - h) <= 10 for c, h in zip(rgb, (200, 50, 43))) for rgb in colours
    )


def _margin_is_paper(image, margin):
    width, height = image.size
    pixels = image.load()
    for x in range(width):
        for y in range(height):
            near_edge = (
                x < margin or y < margin or x >= width - margin or y >= height - margin
            )
            if near_edge and pixels[x, y] != PAPER:
                return False
    return True


def test_nothing_drawn_in_the_margin():
    module = _module()
    assert _margin_is_paper(module.draw(), module.MARGIN)


def test_falls_back_when_the_font_is_missing(tmp_path):
    module = _module()
    image = module.draw(font_path=tmp_path / "none.ttc")
    assert image.size == (1280, 640)
    assert _margin_is_paper(image, module.MARGIN)


def test_main_writes_the_png(tmp_path):
    out = tmp_path / "preview.png"
    assert _module().main(["--out", str(out)]) == 0
    with Image.open(out) as image:
        assert image.format == "PNG"
        assert image.size == (1280, 640)
