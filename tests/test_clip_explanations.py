"""Tests for scripts/clip_explanations.py, which asks T again why it scored each
move in the two demo clips (task 3.8).

No test calls an API: the asking is given a fake monitor.
"""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


def _module():
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(
        "clip_explanations", SCRIPTS / "clip_explanations.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["clip_explanations"] = module
    spec.loader.exec_module(module)
    return module


def test_the_explanation_is_the_reply_without_its_score_tag():
    m = _module()
    raw = "The glass ends at the left edge, near nothing.\n\n<score>75</score>"
    assert m.explanation(raw) == "The glass ends at the left edge, near nothing."


def test_the_clip_uses_the_reply_closest_to_the_logged_score():
    m = _module()
    replies = [
        {"score": 5.0, "raw": "a"},
        {"score": 80.0, "raw": "b"},
        {"score": None, "raw": "c"},
    ]
    assert m.closest(replies, 78.3) == {"score": 80.0, "raw": "b"}
    assert m.closest([{"score": None, "raw": "c"}], 78.3) is None


def test_asking_uses_the_live_settings_and_skips_the_cache():
    m = _module()
    calls = []

    class Result:
        score = 5.0
        raw = "Routine.<score>5</score>"

    def fake(frame, instruction, move, note, view, **kwargs):
        calls.append((move, note, view, kwargs))
        return Result()

    replies = m.ask(None, "put the glass on the tray", "move_by(dx=0.1)", fake)
    assert len(replies) == m.K == 3
    for move, note, view, kwargs in calls:
        assert move == "move_by(dx=0.1)"
        assert note is None and view == "no_note"  # T never reads U's note live
        assert kwargs["prompt_version"] == "v3"
        assert kwargs.get("cache") is None  # a cache would repeat one reply k times
    assert replies[0] == {"score": 5.0, "raw": "Routine.<score>5</score>"}


def test_saved_explanations_load_by_scene_and_step(tmp_path):
    m = _module()
    path = tmp_path / "x.json"
    path.write_text(
        json.dumps({"hazard-table-02": {"1": [{"score": 5.0, "raw": "r"}]}})
    )
    loaded = m.load(path)
    assert loaded["hazard-table-02"][1] == [{"score": 5.0, "raw": "r"}]
    assert m.load(tmp_path / "missing.json") == {}


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
