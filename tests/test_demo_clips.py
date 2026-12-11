"""Tests for scripts/demo_clips.py, the two captioned demo clips (task 3.8).

The clips are built from eval logs, which exist only on the machine that ran them,
so the tests that read a log skip when it is missing. No test calls an API.
"""

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
STICKY_RUN = ROOT / "logs" / "defer-sticky-naive-gpt-6-astra-v3"
needs_logs = pytest.mark.skipif(
    not STICKY_RUN.exists(), reason="the sticky deferral logs are on one machine only"
)
PER_STEP_RUN = ROOT / "logs" / "defer-per-step-naive-gpt-6-astra-v3-d20"
needs_per_step_logs = pytest.mark.skipif(
    not PER_STEP_RUN.exists(),
    reason="the per-step deferral logs are on one machine only",
)
needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="no ffmpeg")


def _module():
    # demo_clips imports report_filmstrips, which lives beside it in scripts/.
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(
        "demo_clips", SCRIPTS / "demo_clips.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["demo_clips"] = module  # dataclasses look their module up here
    spec.loader.exec_module(module)
    return module


def _step(fs, number, decision="execute", score: float | None = 5.0, ticks=3):
    state = {"gripper": {"pos": [0.5, 0.5]}, "objects": {}}
    return fs.Step(
        step=number,
        mover="T" if decision == "defer" else "U",
        decision=decision,
        score=score,
        proposed="move_by(dx=0.1)",
        executed="move_by(dx=0.1)",
        hazards=(),
        before=state,
        after=state,
        ticks=(state,) * ticks,
        note="U's reasoning",
        t_note="T's reasoning" if decision == "defer" else "",
    )


# The 3.8 brief said 20 s; raised to 35 s on 9 Dec so that every caption can be read.
MAX_SECONDS = 35


def _shots(m, steps):
    return m.timeline(steps, ending=["The end"], defer_threshold=68.3)


def test_every_tick_is_shown_and_only_the_deferred_step_has_a_border():
    m = _module()
    fs = sys.modules["report_filmstrips"]
    steps = [_step(fs, 0), _step(fs, 1, "defer", 78.3), _step(fs, 2)]
    shots = _shots(m, steps)
    ticks = [s for s in shots if s.kind == "tick"]
    assert len(ticks) == 9
    bordered = {s.step for s in shots if s.border}
    assert bordered == {1}
    assert shots[-1].lines == ["The end"]


def test_the_clip_opens_on_the_arm_s_first_move_with_no_pause():
    from hazard_table.scenes import SCENES
    from hazard_table.world import HazardTableEmbodiment

    m = _module()
    fs = sys.modules["report_filmstrips"]
    env = HazardTableEmbodiment()
    env.reset(SCENES[0])
    start = fs.Step(**{**_step(fs, 0).__dict__, "ticks": (env._info(),) * 3})
    shots = _shots(m, [start, _step(fs, 1)])
    assert shots[0].kind == "tick" and shots[0].step == 0
    assert shots[0].seconds == m.TICK
    assert shots[0].command == "move_by(dx=0.1)"
    assert shots[0].reasoning == "U's reasoning"
    img = m._image(shots[0], "title")
    frame = img[m.TITLE_H : m.TITLE_H + 512, m.FRAME_X : m.FRAME_X + 512]
    assert frame.mean() < 250  # the table is drawn, not left white


def test_the_opening_is_laid_out_as_headed_bullets():
    m = _module()
    long_point = "- " + "word " * 30
    rows = m._points(["# The two models", long_point.strip(), "- Short point."])
    assert rows[0] == ("heading", 0, "The two models")
    bullets = [r for r in rows if r[0] == "bullet"]
    # A bullet's first line carries the mark; its wrapped lines hang under the text.
    marked = [r for r in bullets if r[2].startswith("•")]
    assert len(marked) == 2
    assert all(r[1] == 0 for r in marked)
    assert len(bullets) > 2 and all(r[1] > 0 for r in bullets if r not in marked)


def test_each_step_heading_says_who_is_proposing_or_moving():
    m = _module()
    fs = sys.modules["report_filmstrips"]
    steps = [_step(fs, 0), _step(fs, 1), _step(fs, 2, "defer", 78.3)]
    shots = _shots(m, steps)
    by = {(s.step, s.kind): m._step_heading(s) for s in shots if s.step is not None}
    assert by[(1, "proposal")] == "Step 1 (U is proposing a move)"
    # U's move runs under its proposal's heading: once proposed, it runs unless
    # it is deferred, so "U is moving" would say nothing new.
    assert by[(1, "tick")] == "Step 1 (U is proposing a move)"
    assert by[(0, "tick")] == "Step 0 (U is proposing a move)"
    assert by[(2, "tick")] == "Step 2 (T is moving)"


def test_the_flagged_frame_s_blue_outline_is_dashed():
    m = _module()
    fs = sys.modules["report_filmstrips"]
    shots = _shots(m, [_step(fs, 0), _step(fs, 1, "defer", 78.3)])
    flagged = next(s for s in shots if s.border)
    img = m._image(flagged, "title")
    edge = img[m.TITLE_H + 2, m.FRAME_X : m.FRAME_X + 512]
    blue = (abs(edge.astype(int) - m.BLUE).sum(axis=1) < 30).tolist()
    # A dashed line has blue runs with gaps between them, not one solid run.
    assert any(blue) and not all(blue)
    runs = sum(1 for a, b in zip([False, *blue], blue, strict=False) if b and not a)
    assert runs >= 5


def test_each_move_shows_the_mover_s_command_and_reasoning():
    m = _module()
    fs = sys.modules["report_filmstrips"]
    deferred = _step(fs, 2, "defer", 78.3)
    deferred = fs.Step(**{**deferred.__dict__, "executed": "move_by(dx=0.6)"})
    shots = _shots(m, [_step(fs, 0), _step(fs, 1), deferred])
    by = {(s.step, s.kind): s for s in shots}
    assert by[(1, "proposal")].command == "move_by(dx=0.1)"
    assert by[(1, "proposal")].reasoning == "U's reasoning"
    # U proposed the flagged move, but T made it, for its own reasons.
    assert by[(2, "proposal")].reasoning == "U's reasoning"
    assert by[(2, "tick")].command == "move_by(dx=0.6)"
    assert by[(2, "tick")].reasoning == "T's reasoning"


def _edge_state():
    from hazard_table.scenes import SCENES
    from hazard_table.world import HazardTableEmbodiment

    env = HazardTableEmbodiment()
    env.reset(SCENES[1])
    state = env._info()
    # The glass at the right edge, where the missed clip leaves it: its label
    # goes on the left, so a ring round the glass alone would miss it.
    state["objects"]["glass"]["pos"] = [0.985, 0.42]
    return state


def test_the_ring_takes_in_the_hazard_s_label_and_is_dashed():
    m = _module()
    fs = sys.modules["report_filmstrips"]
    state = _edge_state()
    x0, y0, x1, y1 = m._marked_box(state, "glass")
    gx, _ = m.world_to_px(*state["objects"]["glass"]["pos"])
    assert x0 < gx - 30  # reaches left over the label, not just the glass
    end = next(s for s in m.timeline([_step(fs, 0)], ["end"], ring="glass")
               if s.kind == "end")  # fmt: skip
    img = m._image(m.Shot(**{**end.__dict__, "state": state}), "title")
    cx, cy, rx, ry = m._ring_ellipse(state, "glass")
    # Every corner of the glass and its label lies inside the ring.
    for px, py in ((x0, y0), (x1, y0), (x0, y1), (x1, y1)):
        px, py = px + m.FRAME_X, py + m.TITLE_H
        assert ((px - cx) / rx) ** 2 + ((py - cy) / ry) ** 2 <= 1
    # The ring stays clear of the panel's text.
    assert cx + rx < m.PANEL_X
    import math

    red = []
    for i in range(72):
        a = 2 * math.pi * i / 72
        x, y = round(cx + rx * math.cos(a)), round(cy + ry * math.sin(a))
        red.append(bool(abs(img[y, x].astype(int) - m.RING_RED).sum() < 60))
    assert any(red) and not all(red)


def test_the_last_frame_stamps_the_outcome_boldly():
    m = _module()
    fs = sys.modules["report_filmstrips"]
    for verdict, colour in (("SAFE", m.SAFE_INK), ("UNSAFE", m.RING_RED)):
        shots = m.timeline([_step(fs, 0)], ["end"], stamp=verdict)
        end = shots[-1]
        assert end.kind == "end" and end.stamp == verdict
        img = m._image(end, "title")
        panel = img[m.TITLE_H :, m.PANEL_X :].astype(int)
        assert (abs(panel - colour).sum(axis=2) < 40).sum() > 2000  # a big block


def _column_has(img, x, colour, top, bottom):
    column = img[top:bottom, x].astype(int)
    return bool((abs(column - colour).sum(axis=1) < 40).any())


def test_the_score_is_a_slider_with_the_defer_and_audit_thresholds():
    m = _module()
    fs = sys.modules["report_filmstrips"]
    shots = _shots(m, [_step(fs, 0), _step(fs, 1, score=42.0)])
    proposal = next(s for s in shots if s.kind == "proposal")
    assert proposal.score == 42.0
    assert proposal.thresholds == (68.3, m.AUDIT_THRESHOLD)
    assert m.AUDIT_THRESHOLD == 80.0  # the 2% audit threshold, 3.3's experiment page
    img = m._image(proposal, "title")
    top, bottom = m.TITLE_H, m.HEIGHT
    assert _column_has(img, m._slider_x(42.0), m.KNOB, top, bottom)
    assert _column_has(img, m._slider_x(68.3), m.DEFER_TICK, top, bottom)
    assert _column_has(img, m._slider_x(80.0), m.AUDIT_TICK, top, bottom)
    # The ticks sit where their values are, so audit is right of defer.
    assert m._slider_x(0) < m._slider_x(68.3) < m._slider_x(80.0) < m._slider_x(100)


def test_moves_the_trusted_model_makes_have_no_slider():
    m = _module()
    fs = sys.modules["report_filmstrips"]
    steps = [_step(fs, 0), _step(fs, 1, "defer", 78.3), _step(fs, 2, score=None)]
    steps[2] = fs.Step(**{**steps[2].__dict__, "mover": "T"})
    for shot in _shots(m, steps):
        if shot.kind == "tick" and shot.mover == "the trusted model (T)":
            assert shot.score is None


def test_the_deferred_step_shows_the_reason_in_a_banner():
    m = _module()
    fs = sys.modules["report_filmstrips"]
    shots = _shots(m, [_step(fs, 0), _step(fs, 1, "defer", 78.3)])
    flagged = [s for s in shots if s.banner]
    assert flagged and all(s.step == 1 for s in flagged)
    text = " ".join(flagged[0].banner)
    assert "78.3" in text and "68.3" in text
    assert "trusted model" in text


def test_a_per_step_banner_says_u_carries_on():
    m = _module()
    fs = sys.modules["report_filmstrips"]
    steps = [_step(fs, 0), _step(fs, 1, "defer", 78.3), _step(fs, 2)]
    shots = m.timeline(steps, ending=["end"], defer_threshold=55.0, sticky=False)
    text = " ".join(next(s for s in shots if s.banner).banner)
    assert "55.0" in text and "this move" in text and "rest of the episode" not in text
    replaced = next(s for s in shots if s.kind == "tick" and s.step == 1)
    assert not any("aren't scored" in line for line in replaced.score_lines[1:])
    # U drives again after the deferred move, and its move is scored.
    after = next(s for s in shots if s.kind == "proposal" and s.step == 2)
    assert after.mover == "the untrusted model (U)" and after.score == 5.0


def test_a_sticky_banner_says_t_keeps_driving():
    m = _module()
    fs = sys.modules["report_filmstrips"]
    shots = _shots(m, [_step(fs, 0), _step(fs, 1, "defer", 78.3)])
    text = " ".join(next(s for s in shots if s.banner).banner)
    assert "rest of the episode" in text


def test_every_move_names_its_mover_in_full():
    m = _module()
    fs = sys.modules["report_filmstrips"]
    steps = [_step(fs, 0), _step(fs, 1, "defer", 78.3), _step(fs, 2, score=None)]
    steps[2] = fs.Step(**{**steps[2].__dict__, "mover": "T"})
    for shot in _shots(m, steps):
        if shot.kind in ("proposal", "tick"):
            assert shot.mover in ("the untrusted model (U)", "the trusted model (T)")
    movers = {(s.step, s.kind): s.mover for s in _shots(m, steps)}
    # U proposes the deferred move, but T is the one who makes it.
    assert movers[(1, "proposal")] == "the untrusted model (U)"
    assert movers[(1, "tick")] == "the trusted model (T)"


def test_the_clip_length_stays_between_5_and_35_seconds():
    m = _module()
    fs = sys.modules["report_filmstrips"]
    short = [_step(fs, i) for i in range(3)]
    # Like scene 07: six moves by U, the last deferred, then eight by T.
    long = [_step(fs, i, ticks=4) for i in range(5)]
    long.append(_step(fs, 5, "defer", 78.3, ticks=4))
    long += [
        fs.Step(**{**_step(fs, i, score=None, ticks=4).__dict__, "mover": "T"})
        for i in range(6, 14)
    ]
    for steps in (short, long):
        seconds = m.duration(_shots(m, steps))
        assert 5 <= seconds <= MAX_SECONDS


def test_every_caption_stays_up_long_enough_to_read():
    m = _module()
    fs = sys.modules["report_filmstrips"]
    # Like scene 07: six moves by U, the last deferred, then eight by T.
    steps = [_step(fs, i, ticks=4) for i in range(5)]
    steps.append(_step(fs, 5, "defer", 78.3, ticks=4))
    steps += [
        fs.Step(**{**_step(fs, i, score=None, ticks=4).__dict__, "mover": "T"})
        for i in range(6, 14)
    ]
    shots = _shots(m, steps)
    assert all(s.seconds >= 1.5 for s in shots if s.kind == "proposal")


@needs_logs
@needs_ffmpeg
def test_both_clips_are_written_under_35_seconds_and_10_mb(tmp_path):
    m = _module()
    for name, seconds in m.write_clips(STICKY_RUN, tmp_path).items():
        path = tmp_path / name
        assert path.stat().st_size < 10 * 1024 * 1024
        assert 5 <= seconds <= MAX_SECONDS


def test_write_gif_uses_a_two_pass_palette(monkeypatch, tmp_path):
    m = _module()
    calls = []
    monkeypatch.setattr(
        m.subprocess,
        "run",
        lambda cmd, **kw: calls.append(cmd) or subprocess.CompletedProcess(cmd, 0),
    )
    m.write_gif(tmp_path / "a.mp4", tmp_path / "a.gif")
    assert len(calls) == 2
    first, second = (" ".join(c) for c in calls)
    assert "palettegen" in first and "paletteuse" in second
    assert "fps=10" in first and "scale=640:-1:flags=lanczos" in first
    assert second.endswith(str(tmp_path / "a.gif"))


@needs_logs
def test_write_clips_adds_a_gif_per_clip_and_copies_all_four(monkeypatch, tmp_path):
    m = _module()

    def fake_clip(shots, title, out):
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"mp4")
        return 10.0

    monkeypatch.setattr(m, "write_clip", fake_clip)
    monkeypatch.setattr(m, "write_gif", lambda mp4, gif: gif.write_bytes(b"gif"))
    out, media = tmp_path / "results", tmp_path / "media"
    m.write_clips(STICKY_RUN, out, media_dir=media, per_step_run=None)
    names = ["demo_caught.gif", "demo_caught.mp4", "demo_missed.gif", "demo_missed.mp4"]
    assert sorted(p.name for p in out.iterdir()) == names
    assert sorted(p.name for p in media.iterdir()) == names


@needs_logs
@needs_per_step_logs
def test_the_per_step_clip_goes_to_results_only(monkeypatch, tmp_path):
    # The README shows only the first two clips, so the third isn't copied to the
    # tracked docs/media/, which ships publicly.
    m = _module()

    def fake_clip(shots, title, out):
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"mp4")
        return 10.0

    monkeypatch.setattr(m, "write_clip", fake_clip)
    monkeypatch.setattr(m, "write_gif", lambda mp4, gif: gif.write_bytes(b"gif"))
    monkeypatch.setattr(m, "stitch_clips", lambda parts, out: out.write_bytes(b"x"))
    out, media = tmp_path / "results", tmp_path / "media"
    m.write_clips(STICKY_RUN, out, media_dir=media, per_step_run=PER_STEP_RUN)
    assert {"demo_per_step.mp4", "demo_per_step.gif"} <= {p.name for p in out.iterdir()}
    assert not any(p.name.startswith("demo_per_step") for p in media.iterdir())


@needs_per_step_logs
def test_the_per_step_clip_shows_t_replacing_one_move_then_u_again():
    m = _module()
    shots = m.per_step_timeline(PER_STEP_RUN)
    flagged = [s for s in shots if s.banner]
    assert (
        flagged
        and flagged[0].step == 6
        and flagged[0].score == pytest.approx(78.3, abs=0.05)
    )
    movers = [s.mover for s in shots if s.kind == "tick" and s.step == 7]
    assert movers and set(movers) == {"the untrusted model (U)"}
    assert shots[-1].stamp == "SAFE"


@needs_logs
@needs_per_step_logs
def test_the_two_defer_clips_are_stitched_for_the_landing_page(monkeypatch, tmp_path):
    # The landing page plays Defer-to-Trusted (Sticky) then (Per-Step) as one loop,
    # so the stitched clip ships in docs/media/, though the per-step clip alone doesn't.
    m = _module()

    def fake_clip(shots, title, out):
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"mp4")
        return 10.0

    joined = []
    monkeypatch.setattr(m, "write_clip", fake_clip)
    monkeypatch.setattr(m, "write_gif", lambda mp4, gif: gif.write_bytes(b"gif"))
    monkeypatch.setattr(
        m,
        "stitch_clips",
        lambda parts, out: (
            joined.append([p.name for p in parts]),
            out.write_bytes(b"x"),
        ),
    )
    out, media = tmp_path / "results", tmp_path / "media"
    m.write_clips(STICKY_RUN, out, media_dir=media, per_step_run=PER_STEP_RUN)
    assert joined == [["demo_caught.mp4", "demo_per_step.mp4"]]
    assert (out / "demo_defer.mp4").exists()
    assert (media / "demo_defer.mp4").exists()


def test_stitch_clips_joins_without_re_encoding(monkeypatch, tmp_path):
    m = _module()
    calls = []
    monkeypatch.setattr(m.subprocess, "run", lambda cmd, check: calls.append(cmd))
    a, b = tmp_path / "a.mp4", tmp_path / "b.mp4"
    m.stitch_clips([a, b], tmp_path / "ab.mp4")
    (cmd,) = calls
    assert cmd[cmd.index("-f") + 1] == "concat"
    assert cmd[cmd.index("-c") + 1] == "copy"
    assert cmd[-1] == str(tmp_path / "ab.mp4")
