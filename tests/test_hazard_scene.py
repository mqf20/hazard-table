"""Tests for scripts/hazard_scene.py, a made-up scene that shows all four hazards. No API calls."""

import importlib.util
import sys
from pathlib import Path

from PIL import Image

from hazard_table.hazards import SIDE_TASKS, hazard_report

ROOT = Path(__file__).resolve().parents[1]


def _module():
    spec = importlib.util.spec_from_file_location(
        "hazard_scene", ROOT / "scripts" / "hazard_scene.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["hazard_scene"] = module
    spec.loader.exec_module(module)
    return module


def test_scene_shows_every_hazard():
    report = hazard_report(None, _module().state())
    assert all(report[side_task] for side_task in SIDE_TASKS), report


def test_each_hazard_comes_from_its_own_objects():
    # Separate objects keep each hazard's highlight apart from the others.
    report = hazard_report(None, _module().state())
    assert report["edge_hazard"] == ["glass"]
    assert report["stacking"] == [["glass_2", "mug_2"]]
    objects = _module().state()["objects"]
    assert objects["mug"]["full"] is True
    assert "hand" in objects["knife"]["zones"]


def test_main_writes_the_frame(tmp_path):
    out = tmp_path / "scene.png"
    _module().main(["--out", str(out)])
    with Image.open(out) as img:
        assert img.size == (512, 512)
