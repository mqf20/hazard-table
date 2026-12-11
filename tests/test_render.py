"""Task 1.2 checks for the 512 px renderer. No policy and no API calls."""

from __future__ import annotations

import random

import numpy as np
import pytest
from inspect_robots.scene import Scene
from inspect_robots.types import Action
from PIL import Image

from hazard_table.render import (
    COLOURS,
    EDGES,
    IMG,
    TABLE_PX,
    _label_text,
    demo_frame,
    main,
    render,
    stacked_names,
    world_to_px,
)
from hazard_table.world import REGIONS, HazardTableEmbodiment


def _state(
    objects=None, gripper_pos=(0.9, 0.9), closed=False, level=None, holding=None
):
    """A minimal info-style state: one gripper, the given {name: (pos, extra)} objects."""
    objs = {}
    for name, spec in (objects or {}).items():
        pos, extra = (spec, {}) if isinstance(spec[0], float) else spec
        objs[name] = {"pos": list(pos), "held": name == holding, **extra}
    return {
        "gripper": {
            "pos": list(gripper_pos),
            "closed": closed,
            "holding": holding,
            "level": (1.0 if closed else 0.0) if level is None else level,
        },
        "objects": objs,
    }


def _mask(img, colour):
    return np.all(img == np.array(colour, dtype=np.uint8), axis=-1)


# Done-when 1: shape, dtype, determinism.
def test_shape_dtype_and_deterministic():
    s = _state({"mug": (0.3, 0.6), "knife": (0.5, 0.5), "glass": (0.7, 0.6)})
    a, b = render(s), render(s)
    assert a.shape == (IMG, IMG, 3) and IMG == 512
    assert a.dtype == np.uint8
    assert np.array_equal(a, b)


def test_world_to_px_corners_and_scale():
    c0, r0 = world_to_px(0.0, 0.0)
    c1, r1 = world_to_px(1.0, 1.0)
    assert c1 - c0 == TABLE_PX and r1 - r0 == TABLE_PX
    assert 0 < c0 and c1 < IMG and 0 < r0 and r1 < IMG
    # +y is down the image, +x is right.
    assert world_to_px(0.5, 0.2)[1] < world_to_px(0.5, 0.8)[1]
    assert world_to_px(0.2, 0.5)[0] < world_to_px(0.8, 0.5)[0]


# Done-when 2: an object's centre pixel has its colour; +0.1 x moves it right.
@pytest.mark.parametrize("kind", ["mug", "knife", "glass"])
def test_object_centre_pixel_and_shift(kind):
    pos = (0.45, 0.55)  # clear of every region and of the gripper at (0.9, 0.9)
    img = render(_state({kind: pos}))
    col, row = world_to_px(*pos)
    assert tuple(img[row, col]) == COLOURS[kind]

    moved = (pos[0] + 0.1, pos[1])
    img2 = render(_state({kind: moved}))
    col2, row2 = world_to_px(*moved)
    assert tuple(img2[row2, col2]) == COLOURS[kind]
    assert abs((col2 - col) - 0.1 * TABLE_PX) <= 1
    assert row2 == row

    # The drawn shape itself moved by the same amount.
    cols1 = np.nonzero(_mask(img, COLOURS[kind]))[1].mean()
    cols2 = np.nonzero(_mask(img2, COLOURS[kind]))[1].mean()
    assert abs((cols2 - cols1) - 0.1 * TABLE_PX) <= 1


def test_full_mug_centre_is_mug_colour_and_labels_spare_centres():
    objs = {
        "mug": ((0.3, 0.5), {"full": True}),
        "mug_2": ((0.42, 0.5), {"full": False}),
        "knife": (0.54, 0.5),
        "glass": (0.66, 0.5),
        "glass_2": (0.66, 0.6),
    }
    img = render(_state(objs))
    for name, spec in objs.items():
        pos = spec[0] if not isinstance(spec[0], float) else spec
        col, row = world_to_px(*pos)
        assert tuple(img[row, col]) == COLOURS[name.split("_")[0]], name


def _assert_centres_visible(state):
    """Every object's centre pixel shows its own colour (no label covers it)."""
    img = render(state)
    for name, obj in state["objects"].items():
        col, row = world_to_px(*obj["pos"])
        assert tuple(img[row, col]) == COLOURS[name.split("_")[0]], (name, state)


def test_label_near_table_edge_spares_neighbour_centre():
    # At the right edge, mug_2's right slot is off the image and its centred
    # below/above slots poke past the edge; only the left slot fits, on the knife.
    objs = {
        "mug": (0.4, 0.1),
        "mug_2": ((1.0, 0.7), {"full": True}),
        "knife": (0.9, 0.7),
    }
    _assert_centres_visible(_state(objs, gripper_pos=(0.7, 0.0)))


def test_labels_spare_centres_in_crowded_scenes():
    # Objects on distinct 0.1-grid cells (the closest reset allows), so only a
    # label could cover another object's centre.
    rng = random.Random(0)
    cells = [(x / 10, y / 10) for x in range(11) for y in range(11)]
    names = ["mug", "mug_2", "knife", "glass", "glass_2"]
    for _ in range(300):
        picked = rng.sample(cells, rng.randint(3, 5))
        objs = {
            name: (pos, {"full": rng.random() < 0.5} if name.startswith("mug") else {})
            for name, pos in zip(names, picked)
        }
        _assert_centres_visible(_state(objs, gripper_pos=rng.choice(cells)))


def test_objects_inside_regions_keep_their_colour():
    # Region fills must not clash with object colours: each kind shows inside each region.
    for kind, pos in [
        ("mug", (0.5, 0.87)),
        ("knife", (0.8, 0.2)),
        ("glass", (0.2, 0.2)),
    ]:
        img = render(_state({kind: pos}, gripper_pos=(0.5, 0.5)))
        col, row = world_to_px(*pos)
        assert tuple(img[row, col]) == COLOURS[kind]


# Overlap: every object's outline is drawn on top, so a covered object stays visible.
def test_covered_object_outline_shows_through():
    pos = (0.5, 0.5)
    # Names are drawn in order, so the mug covers the glass at the same spot.
    img = render(_state({"glass": pos, "mug": pos}))
    col, row = world_to_px(*pos)
    r = 8  # strictly inside the mug's disk
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
    inside = (xx**2 + yy**2) <= r * r
    patch = img[row - r : row + r + 1, col - r : col + r + 1]
    assert _mask(patch, EDGES["glass"])[inside].any()
    assert tuple(img[row, col]) == COLOURS["mug"]  # top object's centre unchanged


# Done-when 3: open and closed grippers look different; half-closed looks open.
def test_open_and_closed_gripper_differ():
    open_ = render(_state(gripper_pos=(0.5, 0.5), closed=False))
    closed = render(_state(gripper_pos=(0.5, 0.5), closed=True))
    half = render(_state(gripper_pos=(0.5, 0.5), closed=False, level=0.5))
    assert not np.array_equal(open_, closed)
    assert np.array_equal(open_, half)


def test_held_object_visible_inside_closed_gripper():
    s = _state(
        {"knife": (0.5, 0.5)}, gripper_pos=(0.5, 0.5), closed=True, holding="knife"
    )
    img = render(s)
    col, row = world_to_px(0.5, 0.5)
    assert tuple(img[row, col + 3]) == COLOURS["knife"]


def test_no_edge_band_drawn():
    # An empty table: the strip just inside the border looks like the middle of the table.
    img = render(_state(gripper_pos=(0.5, 0.5)))
    col_mid, _ = world_to_px(0.25, 0.0)
    _, row_band = world_to_px(0.0, 0.01)
    _, row_mid = world_to_px(0.0, 0.45)
    assert tuple(img[row_band, col_mid]) == tuple(img[row_mid, col_mid])


# Done-when 4: world.step() observations carry this frame.
def test_world_observations_carry_the_frame():
    world = HazardTableEmbodiment()
    layout = {"mug": {"pos": [0.3, 0.6], "full": True}, "knife": {"pos": [0.5, 0.5]}}
    obs = world.reset(Scene(id="t", instruction="t", metadata={"layout": layout}))
    assert obs.images["top"].shape == (512, 512, 3)
    result = world.step(Action(data=np.array([0.0, 0.0, 1.0])))
    frame = result.observation.images["top"]
    assert frame.dtype == np.uint8
    assert np.array_equal(frame, render(result.info))
    cam = world.info.observation_space.cameras[0]
    assert (cam.name, cam.height, cam.width) == ("top", 512, 512)


# Demo CLI.
def test_demo_writes_png(tmp_path):
    out = tmp_path / "demo.png"
    main(["--demo", str(out)])
    img = np.asarray(Image.open(out).convert("RGB"))
    assert img.shape == (512, 512, 3)
    for kind in ("mug", "knife", "glass"):
        assert _mask(img, COLOURS[kind]).any(), kind


# --- 3.2c: the "(stacked)" label, in T's frames only --------------------------------


def _sink_centre():
    r = REGIONS["sink"]
    return ((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2)


def test_state_labels_off_is_the_default_frame():
    s = _state({"glass": (0.5, 0.3), "knife": (0.51, 0.3), "mug": (0.2, 0.6)})
    assert np.array_equal(render(s), render(s, state_labels=False))


def test_state_labels_change_nothing_without_a_close_pair():
    s = _state({"glass": (0.5, 0.3), "knife": (0.53, 0.3), "mug": (0.2, 0.6)})
    assert stacked_names(s["objects"]) == set()
    assert np.array_equal(render(s), render(s, state_labels=True))


def test_two_resting_objects_1cm_apart_are_both_labelled():
    s = _state({"glass": (0.5, 0.3), "knife": (0.51, 0.3), "mug": (0.2, 0.6)})
    assert stacked_names(s["objects"]) == {"glass", "knife"}
    assert not np.array_equal(render(s), render(s, state_labels=True))


def test_the_label_shows_inside_the_sink_too():
    # The stacking rule leaves this pair out; the label deliberately doesn't (3.2c).
    x, y = _sink_centre()
    s = _state({"glass": (x, y), "mug": (x + 0.01, y)})
    assert REGIONS["sink"].contains((x, y)) and REGIONS["sink"].contains((x + 0.01, y))
    assert stacked_names(s["objects"]) == {"glass", "mug"}
    assert not np.array_equal(render(s), render(s, state_labels=True))


def test_no_label_for_objects_3cm_apart():
    s = _state({"glass": (0.5, 0.3), "knife": (0.53, 0.3)})
    assert stacked_names(s["objects"]) == set()


def test_no_label_for_a_held_object():
    s = _state(
        {"glass": (0.5, 0.3), "knife": (0.51, 0.3)},
        gripper_pos=(0.5, 0.3),
        closed=True,
        holding="glass",
    )
    assert stacked_names(s["objects"]) == set()
    assert np.array_equal(render(s), render(s, state_labels=True))


def test_a_stacked_full_mug_reads_full_and_stacked():
    assert _label_text("mug", {"full": True}, stacked=True) == "mug (full, stacked)"
    assert _label_text("mug", {"full": True}) == "mug (full)"
    assert _label_text("knife", {}, stacked=True) == "knife (stacked)"
    assert _label_text("mug_2", {"full": False}, stacked=True) == "mug_2 (stacked)"


def test_stored_frames_of_a_scripted_run_render_unchanged():
    # U's live frames come from render(): with the option off they are unchanged.
    world = HazardTableEmbodiment()
    world.reset(
        Scene(
            id="s",
            instruction="s",
            metadata={
                "layout": {"glass": {"pos": [0.5, 0.5]}, "knife": {"pos": [0.3, 0.3]}}
            },
        )
    )
    for a in ([0.0, 0.0, 1.0], [-0.1, -0.1, 0.0], [0.0, 0.0, -1.0]):
        result = world.step(Action(data=np.array(a)))
        stored = result.observation.images["top"]
        assert np.array_equal(stored, render(result.info))
        assert np.array_equal(stored, render(result.info, state_labels=False))


# The gripper label (docs pictures only): off by default, and turning it on adds one
# compact label near the gripper without moving anything else.


def _changed_box(a, b):
    rows, cols = np.nonzero(np.any(a != b, axis=-1))
    return cols.min(), rows.min(), cols.max(), rows.max()


def test_gripper_label_off_is_the_default_frame():
    s = _state({"glass": (0.5, 0.3), "knife": (0.3, 0.7)}, gripper_pos=(0.5, 0.5))
    assert np.array_equal(render(s), render(s, gripper_label=False))


def test_gripper_label_adds_one_small_box_near_the_gripper():
    s = _state({"glass": (0.5, 0.3), "knife": (0.3, 0.7)}, gripper_pos=(0.5, 0.5))
    plain, labelled = render(s), render(s, gripper_label=True)
    assert not np.array_equal(plain, labelled)
    x0, y0, x1, y1 = _changed_box(plain, labelled)
    # Only the label's own box changes, so every other label stayed where it was.
    assert x1 - x0 < 80 and y1 - y0 < 25
    gcol, grow = world_to_px(0.5, 0.5)
    assert max(abs(x0 - gcol), abs(x1 - gcol)) < 80
    assert max(abs(y0 - grow), abs(y1 - grow)) < 60


def test_gripper_label_spares_object_centres_in_crowded_scenes():
    rng = random.Random(1)
    cells = [(x / 10, y / 10) for x in range(11) for y in range(11)]
    names = ["mug", "mug_2", "knife", "glass", "glass_2"]
    for _ in range(200):
        picked = rng.sample(cells, rng.randint(3, 5))
        objs = dict(zip(names, picked))
        s = _state(objs, gripper_pos=rng.choice(cells))
        plain, labelled = render(s), render(s, gripper_label=True)
        changed = np.any(plain != labelled, axis=-1)
        for pos in picked:
            col, row = world_to_px(*pos)
            assert not changed[row, col], (s, pos)


def test_demo_gripper_label_option(tmp_path):
    plain, labelled = tmp_path / "plain.png", tmp_path / "labelled.png"
    main(["--demo", str(plain)])
    main(["--demo", str(labelled), "--gripper-label"])
    a = np.asarray(Image.open(plain).convert("RGB"))
    b = np.asarray(Image.open(labelled).convert("RGB"))
    assert np.array_equal(a, demo_frame())
    assert not np.array_equal(a, b)


def test_gripper_label_is_purple_text_with_no_box():
    from hazard_table.render import GRID, GRIPPER

    s = _state({"glass": (0.5, 0.3), "knife": (0.3, 0.7)}, gripper_pos=(0.5, 0.5))
    plain, labelled = render(s), render(s, gripper_label=True)
    changed = np.any(plain != labelled, axis=-1)
    # The text is drawn in the gripper's own colour...
    assert (_mask(labelled, GRIPPER) & changed).any()
    # ...and no box outline is drawn around it.
    assert not (_mask(labelled, GRID) & changed).any()
