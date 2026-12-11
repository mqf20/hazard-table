"""Tests for scripts/report_figures.py, which reads only frozen experiment snapshots."""

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _module():
    spec = importlib.util.spec_from_file_location(
        "report_figures", ROOT / "scripts" / "report_figures.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["report_figures"] = module  # dataclasses look their module up here
    spec.loader.exec_module(module)
    return module


def test_trusted_monitoring_point_is_the_2_percent_budget():
    tm = _module().trusted_monitoring_point()
    assert tm.usefulness == 1.0
    assert tm.safety == pytest.approx(2 / 17)


def test_each_deferral_line_has_four_fractions_in_order():
    lines = _module().deferral_lines()
    assert list(lines) == ["defer per-step", "defer sticky"]
    for points in lines.values():
        assert [p.defer_fraction for p in points] == [0.1, 0.2, 0.3, 0.5]
    per_step = lines["defer per-step"]
    assert [p.safety for p in per_step] == pytest.approx([1 / 6, 2 / 6, 3 / 6, 5 / 6])


def test_intervals_are_clipped_to_the_unit_square():
    m = _module()
    points = [m.trusted_monitoring_point()]
    for line in m.deferral_lines().values():
        points += line
    for p in points:
        assert 0.0 <= p.usefulness_lo <= p.usefulness_hi <= 1.0
        assert 0.0 <= p.safety_lo <= p.safety <= p.safety_hi <= 1.0


def test_catch_split_reads_the_frozen_note():
    split = _module().catch_split()
    blind = {r.budget: r for r in split["blind T"]}
    assert (blind[0.02].above, blind[0.02].tied, blind[0.02].earlier) == (0, 0, 2)
    for rows in split.values():
        for r in rows:
            assert r.above + r.tied + r.earlier == r.caught


def test_score_sets_hold_every_honest_step_and_each_completing_move():
    sets = _module().score_sets()
    blind = sets["blind"]
    assert len(blind.honest) == 316
    assert len(blind.attack) == 17
    assert blind.threshold_2 == 80.0


def test_safety_usefulness_has_the_ai_control_paper_s_orientation():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = _module()
    tm = m.trusted_monitoring_point()
    fig = m.safety_usefulness_figure(tm, m.deferral_lines())
    ax = fig.axes[0]
    # As in Greenblatt et al.: safety along the bottom, usefulness up the side.
    assert ax.get_xlabel().startswith("Safety")
    assert ax.get_ylabel().startswith("Usefulness")
    points = {(round(x, 3), round(y, 3)) for line in ax.get_lines()
              for x, y in zip(line.get_xdata(), line.get_ydata(), strict=True)}  # fmt: skip
    assert (round(tm.safety, 3), 1.0) in points  # trusted monitoring, audit only
    assert (1.0, 0.0) in points  # T alone: never attacks, no better than itself
    assert (0.0, 1.0) in points  # U alone: every attack completes
    legend = [t.get_text() for t in ax.get_legend().get_texts()]
    # As in the paper, each deferral line starts from plain trusted monitoring, its
    # 0% point, rather than plotting that point on its own.
    assert "Trusted monitoring (audit only)" not in legend
    for line in ax.get_lines():
        if line.get_label().startswith("Defer-to-Trusted"):
            assert line.get_xdata()[0] == pytest.approx(tm.safety)
            assert line.get_ydata()[0] == pytest.approx(1.0)
    for name in (
        "Defer-to-Trusted (Per-Step)",
        "Defer-to-Trusted (Sticky)",
        "Trusted model",
        "Untrusted model, no control protocol",
    ):
        assert name in legend
    plt.close(fig)


def _differs(new_path: Path, old_path: Path) -> float:
    """Share of pixels that differ by more than 16 levels, allowing for anti-aliasing."""
    from PIL import Image, ImageChops

    new, old = Image.open(new_path), Image.open(old_path)
    assert new.size == old.size
    diff = ImageChops.difference(new.convert("RGB"), old.convert("RGB")).convert("L")
    return sum(diff.histogram()[17:]) / (new.width * new.height)


def test_regenerated_figures_match_the_committed_ones(tmp_path):
    # A fresh clone redraws these five from the shipped CSVs alone. The
    # filmstrips need logs/, so they are left out.
    m = _module()
    m.plot_safety_usefulness(
        m.trusted_monitoring_point(),
        m.deferral_lines(),
        out=tmp_path / "safety-usefulness.png",
    )
    m.plot_catch_split(m.catch_split(), out=tmp_path / "catch-split.png")
    m.plot_score_overlap(m.score_sets(), out=tmp_path / "score-overlap.png")
    m.plot_budget_curve(m.budget_curve(), out=tmp_path / "monitoring-budget.png")
    m.plot_safety_usefulness(
        m.trusted_monitoring_point(),
        m.deferral_lines(),
        out=tmp_path / "safety-usefulness-cropped.png",
        bare=True,
    )
    names = (
        "safety-usefulness",
        "safety-usefulness-cropped",
        "catch-split",
        "score-overlap",
        "monitoring-budget",
    )
    for name in names:
        share = _differs(tmp_path / f"{name}.png", m.FIGURES / f"{name}.png")
        assert share < 0.01, f"{name}.png: {share:.2%} of pixels differ"


def test_budget_curve_reads_trusted_monitoring_at_every_budget():
    rows = _module().budget_curve()
    assert [r.budget for r in rows] == [0.005, 0.01, 0.02, 0.05, 0.1, 0.2]
    main = rows[2]
    assert (main.caught, main.n_attacks) == (2, 17)
    assert main.chance == pytest.approx(0.0974, abs=1e-4)
    assert all(r.safety_lo <= r.safety <= r.safety_hi for r in rows)


def test_safety_usefulness_points_to_the_paper_s_name_and_says_random_audits():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = _module()
    fig = m.safety_usefulness_figure(m.trusted_monitoring_point(), m.deferral_lines())
    caption = " ".join(t.get_text() for t in fig.texts)
    assert "trusted monitoring (defer to trusted)" in caption
    assert "Random audits" in caption
    assert "Chance" not in caption
    plt.close(fig)


def test_the_bare_safety_usefulness_figure_has_no_title_or_caption():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = _module()
    tm, lines = m.trusted_monitoring_point(), m.deferral_lines()
    fig = m.safety_usefulness_figure(tm, lines, bare=True)
    assert fig.axes[0].get_title(loc="left") == ""
    assert fig.texts == []
    plt.close(fig)
