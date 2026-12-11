"""Tests for the site's browser icon and scripts/favicon.py. No API calls."""

import importlib.util
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image

from hazard_table.render import COLOURS

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "docs" / "images"


def _module():
    spec = importlib.util.spec_from_file_location(
        "favicon", ROOT / "scripts" / "favicon.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["favicon"] = module
    spec.loader.exec_module(module)
    return module


def test_the_svg_icon_is_square_and_shows_the_mug_and_the_glass():
    root = ET.fromstring((IMAGES / "favicon.svg").read_text())
    assert root.get("viewBox") == "0 0 32 32"
    fills = {element.get("fill") for element in root.iter()}
    for kind in ("mug", "glass"):
        red, green, blue = COLOURS[kind]
        assert f"#{red:02x}{green:02x}{blue:02x}" in fills


def test_the_committed_icons_match_what_the_script_draws(tmp_path):
    favicon = _module()
    favicon.write_icons(tmp_path)
    assert (tmp_path / "favicon.svg").read_text() == (
        IMAGES / "favicon.svg"
    ).read_text()
    for name, size in (("favicon-32.png", 32), ("apple-touch-icon.png", 180)):
        drawn = Image.open(tmp_path / name)
        assert drawn.size == (size, size)
        assert drawn.tobytes() == Image.open(IMAGES / name).tobytes()


def test_the_glass_hangs_off_the_table_edge():
    # The glass's centre sits on the table's right edge, which is the hazard the
    # logo is about. The icon should keep that even at 16 pixels.
    favicon = _module()
    assert favicon.GLASS[0] == favicon.TABLE_RIGHT


def test_the_landing_page_offers_every_icon():
    html = (ROOT / "docs" / "index.html").read_text()
    assert '<link rel="icon" href="images/favicon.svg" type="image/svg+xml">' in html
    assert '<link rel="icon" href="images/favicon-32.png" sizes="32x32"' in html
    assert '<link rel="apple-touch-icon" href="images/apple-touch-icon.png">' in html


def test_the_deck_carries_the_icon_inline():
    # The deck is one self-contained file, so the icon travels inside it.
    favicon = _module()
    link = f'<link rel="icon" href="{favicon.data_uri()}" type="image/svg+xml">'
    assert link in (ROOT / "slides" / "index.html").read_text()
