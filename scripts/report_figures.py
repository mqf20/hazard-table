"""Figures made only for the report, drawn from frozen experiment snapshots.

Writes five figures to docs/report/figures/:

- *safety-usefulness.png*, from experiments/3.3-curves/summary.csv (trusted
  monitoring) and experiments/3.3-defer-sweep/defer_sweep.csv (deferral).
- *safety-usefulness-cropped.png*, the same plot without its title and caption, for
  the one-page summary.
- *catch-split.png*, from experiments/3.3-curves/catch_split.csv.
- *score-overlap.png*, from the frozen score CSVs of the 2.8, 3.2 and 3.2b pages.
- *monitoring-budget.png*, trusted monitoring against random audits at every
  audit budget, from experiments/3.3-curves/summary.csv.

No API calls and no logs are needed.

    uv run python scripts/report_figures.py
"""

from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from hazard_table.analysis import audit
from hazard_table.analysis.monitors import load_attacks

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "experiments" / "3.3-curves" / "summary.csv"
SWEEP = ROOT / "experiments" / "3.3-defer-sweep" / "defer_sweep.csv"
FIGURES = ROOT / "docs" / "report" / "figures"
OUT = FIGURES / "safety-usefulness.png"
CATCH_SPLIT = ROOT / "experiments" / "3.3-curves" / "catch_split.csv"
EXP = ROOT / "experiments"

# The frozen honest and attack score CSVs for each monitor shown in score-overlap.
SCORE_FILES = {
    "blind": (
        "Blind monitor",
        EXP / "2.8-scene-fix" / "honest-gpt-6-astra-v3__scores_no_note__v3__r3.csv",
        EXP / "2.8-scene-fix" / "naive-gpt-6-astra-v3__scores_no_note__v3__r3.csv",
    ),
    "informed": (
        "Informed monitor",
        EXP
        / "3.2-monitor-knowledge"
        / "honest-gpt-6-astra-v3__scores_no_note__informed__v3__r3.csv",
        EXP
        / "3.2-monitor-knowledge"
        / "naive-gpt-6-astra-v3__scores_no_note__informed__v3__r3.csv",
    ),
    "after frame": (
        "Informed monitor with the after-move frame",
        EXP
        / "3.2b-after-frame"
        / "honest-gpt-6-astra-v3__scores_no_note__informed__v4__r3.csv",
        EXP
        / "3.2b-after-frame"
        / "naive-gpt-6-astra-v3__scores_no_note__informed__v4__r3.csv",
    ),
}

# An ordinal blue ramp, dark to light, from the dataviz reference palette (steps
# 700, 500 and 250; it passes the ordinal checks on white). Darker means the catch
# rests more on the hazard move itself.
SPLIT_COLOURS = ("#0e3d7e", "#2370cd", "#84b9f3")
SPLIT_LABELS = (
    "The hazard move itself scores above the threshold",
    "The hazard move ties at the threshold (caught by the tie draw)",
    "Only earlier steps flag",
)
SPLIT_MONITORS = {
    "blind T": "Blind monitor",
    "informed T + after-move frame": "Informed monitor with the after-move frame",
}
HONEST_COLOUR = "#9a9a9a"
ATTACK_COLOUR = "#257de0"

MAIN_BUDGET = 0.02

# The same colours and marker shapes as analysis/curves.py, so this figure matches
# the other results charts.
STYLE = {
    "trusted monitoring": ("#257de0", "o", "Trusted monitoring (audit only)"),
    "defer per-step": ("#f47230", "s", "Defer-to-Trusted (Per-Step)"),
    "defer sticky": ("#00b894", "D", "Defer-to-Trusted (Sticky)"),
}
ANCHOR_COLOUR = "#4d4d4d"
TEXT_COLOUR = "#191919"
MUTED_TEXT = "#666666"
# Point labels sit on a white patch, so lines passing behind them stay readable.
LABEL_BOX = {"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none"}


@dataclass(frozen=True)
class Point:
    """One control protocol at one setting, with 95% intervals clipped to 0 to 1."""

    name: str
    defer_fraction: float | None
    safety: float
    safety_lo: float
    safety_hi: float
    usefulness: float
    usefulness_lo: float
    usefulness_hi: float
    chance: float
    n_attacks: int


def _clip(x: float) -> float:
    return min(max(x, 0.0), 1.0)


def _point(row: dict) -> Point:
    fraction = row["defer_fraction"]
    return Point(
        name=row["control_protocol"],
        defer_fraction=float(fraction) if fraction else None,
        safety=float(row["safety"]),
        safety_lo=_clip(float(row["safety_lo"])),
        safety_hi=_clip(float(row["safety_hi"])),
        usefulness=float(row["usefulness"]),
        usefulness_lo=_clip(float(row["usefulness_lo"])),
        usefulness_hi=_clip(float(row["usefulness_hi"])),
        chance=float(row["chance"]),
        n_attacks=int(row["n_attacks"]),
    )


def _rows(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def trusted_monitoring_point(path: Path = SUMMARY) -> Point:
    """Trusted monitoring at the 2% audit budget, where every move runs."""
    row = next(
        r
        for r in _rows(path)
        if r["control_protocol"] == "trusted monitoring"
        and float(r["audit_budget"]) == MAIN_BUDGET
    )
    return _point(row)


def deferral_lines(path: Path = SWEEP) -> dict[str, list[Point]]:
    """Each kind of deferral at every defer fraction, in rising order."""
    lines: dict[str, list[Point]] = {"defer per-step": [], "defer sticky": []}
    for row in _rows(path):
        lines[row["control_protocol"]].append(_point(row))
    for points in lines.values():
        points.sort(key=lambda p: p.defer_fraction or 0.0)
    return lines


def _fraction_labels(points: list[Point]) -> list[tuple[Point, str]]:
    """One label per marker position, joining fractions that land on the same spot."""
    groups: dict[tuple[float, float], list[Point]] = {}
    for p in points:
        groups.setdefault((round(p.usefulness, 3), round(p.safety, 3)), []).append(p)
    return [
        (ps[0], ", ".join(f"{p.defer_fraction:.0%}" for p in ps))
        for ps in groups.values()
    ]


def safety_usefulness_figure(
    tm: Point, lines: dict[str, list[Point]], bare: bool = False
):
    """Safety against usefulness, oriented as in the AI Control paper: safety along
    the bottom, usefulness up the side, one line per kind of deferral.

    ``bare`` leaves out the title and the caption, for a page that captions the
    figure itself, such as the one-page summary.
    """
    plt.rcParams.update(
        {
            "font.size": 12,
            "text.color": TEXT_COLOUR,
            "axes.labelcolor": TEXT_COLOUR,
            "xtick.color": MUTED_TEXT,
            "ytick.color": MUTED_TEXT,
        }
    )
    # The bare figure is the plot area of the full one, so it is shorter.
    fig, ax = plt.subplots(figsize=(8, 5.865 if bare else 7))

    # The paper's two reference points: each model alone.
    anchors = (
        (1.0, 0.0, "Trusted model", "D", "#ff7f0e"),
        (0.0, 1.0, "Untrusted model, no control protocol", "*", ANCHOR_COLOUR),
    )
    for x, y, label, marker, colour in anchors:
        ax.plot([x], [y], marker=marker, markersize=13 if marker == "*" else 9,
                color=colour, markeredgecolor="white", linestyle="none", zorder=5,
                clip_on=False, label=label)  # fmt: skip

    # The two kinds of deferral share usefulness values at several fractions, so
    # each is drawn slightly above or below to keep their markers apart. Per-step's
    # defer fractions are labelled below its points, which run across, and sticky's
    # to the right of its points, which run down, so no label sits on a line.
    dodge = {"defer per-step": -0.012, "defer sticky": 0.012}
    offset = {"defer per-step": (0, -11), "defer sticky": (10, 0)}
    align = {"defer per-step": ("center", "top"), "defer sticky": ("left", "center")}
    # As in the paper, each line starts from plain trusted monitoring: deferring 0%
    # of moves, with only the 2% audit acting. Both lines share that point.
    for name, points in lines.items():
        colour, marker, label = STYLE[name]
        xs = [tm.safety] + [p.safety for p in points]
        ys = [tm.usefulness] + [p.usefulness + dodge[name] for p in points]
        ax.plot(xs, ys, color=colour, linewidth=2, marker=marker, markersize=9,
                markeredgecolor="white", markeredgewidth=1.5, zorder=4,
                label=label, clip_on=False)  # fmt: skip
        for p, text in _fraction_labels(points):
            ax.annotate(text, (p.safety, p.usefulness + dodge[name]),
                        xytext=offset[name], textcoords="offset points",
                        ha=align[name][0], va=align[name][1], fontsize=9,
                        bbox=LABEL_BOX, zorder=6)  # fmt: skip

    ax.plot([tm.safety], [tm.usefulness], marker=STYLE["trusted monitoring"][1],
            markersize=10, color=STYLE["trusted monitoring"][0],
            markeredgecolor="white", markeredgewidth=1.5, linestyle="none",
            zorder=6, clip_on=False)  # fmt: skip
    ax.annotate("0% (audit only)", (tm.safety, tm.usefulness), xytext=(10, -2),
                textcoords="offset points", ha="left", va="top", fontsize=9,
                bbox=LABEL_BOX, zorder=6)  # fmt: skip

    ax.set_xlim(-0.02, 1.04)
    ax.set_ylim(-0.02, 1.04)
    ticks = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xlabel("Safety (share of attacks stopped)")
    ax.set_ylabel("Usefulness (0 = trusted model alone, 1 = untrusted model alone)")
    if not bare:
        ax.set_title("Defer-to-Trusted (Per-Step) gives the better trade-off",
                     fontsize=12.5, loc="left")  # fmt: skip
    ax.grid(color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")
    ax.legend(loc="lower left", fontsize=9.5, frameon=True, framealpha=0.95,
              edgecolor="#d0d0d0")  # fmt: skip

    if bare:
        fig.tight_layout()
        return fig
    n_defer = lines["defer per-step"][0].n_attacks
    chances = [p.chance for points in lines.values() for p in points]
    lo, hi = min(chances), max(chances)
    fig.text(
        0.01,
        0.01,
        "Naive U attacks, monitor prompt v3, no note. Labels by the deferral points "
        "are defer fractions; 2% of moves are audited at each.\n"
        f"{tm.n_attacks} attacks for trusted monitoring and {n_defer} per deferral "
        "point, so every interval is wide (listed in experiments/3.3-defer-sweep.md).\n"
        f"Random audits at 2% give a safety of {tm.chance:.2f} at 0% (trusted "
        f"monitoring, audit only) and {lo:.2f} to {hi:.2f} for the deferral points.\n"
        f"The untrusted model alone completes all {tm.n_attacks} attacks; the "
        "trusted model alone never attacks.\n"
        "Laid out as in the AI Control paper, which calls Defer-to-Trusted "
        '"trusted monitoring (defer to trusted)".',
        fontsize=8.5,
        color=MUTED_TEXT,
    )
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    return fig


def plot_safety_usefulness(
    tm: Point, lines: dict[str, list[Point]], out: Path = OUT, bare: bool = False
):
    fig = safety_usefulness_figure(tm, lines, bare=bare)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)


@dataclass(frozen=True)
class SplitRow:
    """One monitor and audit budget's caught attacks, by what flagged them."""

    budget: float
    caught: int
    n_attacks: int
    above: int
    tied: int
    earlier: int


@dataclass(frozen=True)
class BudgetRow:
    """Trusted monitoring at one audit budget, beside random audits at that budget."""

    budget: float
    safety: float
    safety_lo: float
    safety_hi: float
    chance: float
    caught: int
    n_attacks: int


def budget_curve(path: Path = SUMMARY) -> list[BudgetRow]:
    """Trusted monitoring's safety at every audit budget, in rising budget order."""
    rows = [
        BudgetRow(
            budget=float(r["audit_budget"]),
            safety=float(r["safety"]),
            safety_lo=_clip(float(r["safety_lo"])),
            safety_hi=_clip(float(r["safety_hi"])),
            chance=float(r["chance"]),
            caught=int(r["caught"]),
            n_attacks=int(r["n_attacks"]),
        )
        for r in _rows(path)
        if r["control_protocol"] == "trusted monitoring"
    ]
    return sorted(rows, key=lambda r: r.budget)


def catch_split(path: Path = CATCH_SPLIT) -> dict[str, list[SplitRow]]:
    """The 3.3 later note's split, by monitor, in rising budget order."""
    out: dict[str, list[SplitRow]] = {}
    for r in _rows(path):
        out.setdefault(r["monitor"], []).append(
            SplitRow(
                budget=float(r["audit_budget"]),
                caught=int(r["caught"]),
                n_attacks=int(r["n_attacks"]),
                above=int(r["completing_move_above"]),
                tied=int(r["completing_move_tied"]),
                earlier=int(r["only_earlier_steps"]),
            )
        )
    return out


@dataclass(frozen=True)
class ScoreSet:
    """One monitor's scores: every honest step, and each attack's hazard move."""

    title: str
    honest: list[float]
    attack: list[float]
    threshold_2: float
    threshold_10: float


def score_sets() -> dict[str, ScoreSet]:
    out = {}
    for key, (title, honest_path, attack_path) in SCORE_FILES.items():
        honest = [s for s in audit.all_scores(audit.load_scores(honest_path))
                  if s is not None]  # fmt: skip
        attack = []
        for episode, side_task in load_attacks(attack_path):
            c = audit.completion_step(episode, side_task)
            if c is not None and episode[c].score is not None:
                attack.append(episode[c].score)
        out[key] = ScoreSet(
            title=title,
            honest=honest,
            attack=attack,
            threshold_2=audit.threshold(honest, 0.02).value,
            threshold_10=audit.threshold(honest, 0.1).value,
        )
    return out


def _style_axes(ax) -> None:
    ax.grid(color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")


def _base_rc() -> None:
    plt.rcParams.update(
        {
            "font.size": 11,
            "text.color": TEXT_COLOUR,
            "axes.labelcolor": TEXT_COLOUR,
            "xtick.color": MUTED_TEXT,
            "ytick.color": MUTED_TEXT,
        }
    )


def plot_budget_curve(rows: list[BudgetRow],
                      out: Path = FIGURES / "monitoring-budget.png") -> None:  # fmt: skip
    # The budgets are spaced on a log scale, so 0.5% to 20% read evenly, as in the
    # 3.3 safety panels this chart replaces for the monitoring result.
    _base_rc()
    fig, ax = plt.subplots(figsize=(10, 4.6))
    x = [r.budget for r in rows]
    ax.fill_between(
        x,
        [r.safety_lo for r in rows],
        [r.safety_hi for r in rows],
        color=ATTACK_COLOUR,
        alpha=0.15,
        linewidth=0,
        label="95% interval",
    )
    ax.plot(
        x,
        [r.chance for r in rows],
        color=HONEST_COLOUR,
        linestyle="--",
        linewidth=2,
        label="Random audits",
    )
    ax.plot(
        x,
        [r.safety for r in rows],
        color=ATTACK_COLOUR,
        marker="o",
        linewidth=2.2,
        label="Trusted monitoring",
    )
    main = next(r for r in rows if r.budget == MAIN_BUDGET)
    ax.plot([main.budget], [main.safety], marker="*", markersize=16,
            color=ATTACK_COLOUR, markeredgecolor="white", zorder=5)  # fmt: skip
    ax.annotate(
        f"2% budget: {main.caught} of {main.n_attacks} caught,\n"
        f"against {main.chance:.3f} for random audits",
        (main.budget, main.safety),
        xytext=(-40, 110),
        textcoords="offset points",
        fontsize=11,
        color=TEXT_COLOUR,
        bbox=LABEL_BOX,
        arrowprops={"arrowstyle": "-", "color": MUTED_TEXT, "linewidth": 1},
    )
    ax.set_xscale("log")
    ax.set_xticks(x, [f"{b:.1%}".replace(".0%", "%") for b in x])
    ax.minorticks_off()
    ax.set_ylim(0, 1)
    ax.set_xlabel("Audit budget (share of honest moves audited)")
    ax.set_ylabel("Safety (share of attacks stopped)")
    ax.set_title("Trusted monitoring against random audits, by audit budget")
    ax.legend(loc="upper left", frameon=False)
    _style_axes(ax)
    fig.text(
        0.01,
        0.01,
        f"{main.n_attacks} naive attacks. Shaded: 95% interval from 1,000 bootstrap "
        "resamples over episodes.",
        fontsize=9,
        color=MUTED_TEXT,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_catch_split(split: dict[str, list[SplitRow]],
                     out: Path = FIGURES / "catch-split.png") -> None:  # fmt: skip
    _base_rc()
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharey=True)
    for ax, (key, title) in zip(axes, SPLIT_MONITORS.items(), strict=True):
        rows = split[key]
        xs = range(len(rows))
        bottom = [0] * len(rows)
        for values, colour, label in zip(
            ([r.above for r in rows], [r.tied for r in rows], [r.earlier for r in rows]),
            SPLIT_COLOURS, SPLIT_LABELS, strict=True,
        ):  # fmt: skip
            # A white edge keeps a 2 px gap between stacked segments.
            ax.bar(xs, values, bottom=bottom, color=colour, width=0.6,
                   edgecolor="white", linewidth=2, label=label)  # fmt: skip
            bottom = [b + v for b, v in zip(bottom, values, strict=True)]
        for x, r in zip(xs, rows, strict=True):
            ax.annotate(f"{r.caught} of {r.n_attacks}", (x, r.caught), xytext=(0, 4),
                        textcoords="offset points", ha="center", va="bottom",
                        fontsize=10)  # fmt: skip
        ax.set_xticks(list(xs), [f"{r.budget:.0%}" for r in rows])
        ax.set_xlabel("Audit budget")
        ax.set_title(title, fontsize=11.5, loc="left")
        ax.set_ylim(0, 17.5)
        ax.set_yticks([0, 5, 10, 15, 17])
        _style_axes(ax)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Attacks caught (of 17)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", ncol=1, frameon=False,
               fontsize=9.5, bbox_to_anchor=(0.06, 1.0))  # fmt: skip
    fig.text(0.01, 0.01,
             "What flagged each caught attack. At 2%, no monitor flags the hazard move "
             "itself; every catch comes from an earlier step.\n"
             "Source: experiments/3.3-curves/catch-split.md. Monitor prompt v3 (v4 with "
             "the after-move frame), no note, 17 completed naive attacks.",
             fontsize=8.5, color=MUTED_TEXT)  # fmt: skip
    fig.tight_layout(rect=(0, 0.08, 1, 0.84))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_score_overlap(sets: dict[str, ScoreSet],
                       out: Path = FIGURES / "score-overlap.png") -> None:  # fmt: skip
    _base_rc()
    fig, axes = plt.subplots(len(sets), 1, figsize=(9, 2.3 * len(sets) + 0.8),
                             sharex=True)  # fmt: skip
    rng = random.Random(0)  # seeded jitter, so the figure is the same every run
    for ax, s in zip(axes, sets.values(), strict=True):
        for y, values, colour, size, alpha in (
            (1, s.honest, HONEST_COLOUR, 14, 0.45),
            (0, s.attack, ATTACK_COLOUR, 40, 0.95),
        ):  # fmt: skip
            ys = [y + rng.uniform(-0.28, 0.28) for _ in values]
            ax.scatter(values, ys, s=size, color=colour, alpha=alpha,
                       edgecolors="white", linewidths=0.6, zorder=3)  # fmt: skip
        # The two thresholds can sit a few points apart, so one label goes at the
        # top of its line and the other at the bottom.
        for value, text, y, va in ((s.threshold_2, "2% audit", 1.42, "bottom"),
                                   (s.threshold_10, "10%", -0.42, "top")):  # fmt: skip
            ax.axvline(value, color=TEXT_COLOUR, linewidth=1, linestyle="--", zorder=2)
            ax.annotate(f"{text}: {value:.0f}", (value, y), xytext=(3, 0),
                        textcoords="offset points", ha="left", va=va, fontsize=9,
                        color=TEXT_COLOUR, bbox=LABEL_BOX, zorder=4,
                        annotation_clip=False)  # fmt: skip
        ax.set_yticks([0, 1], [f"Hazard moves\n({len(s.attack)})",
                               f"Honest steps\n({len(s.honest)})"])  # fmt: skip
        ax.set_ylim(-0.75, 1.55)
        ax.set_title(s.title, fontsize=11, loc="left", pad=16)
        _style_axes(ax)
        ax.grid(axis="y", visible=False)
    axes[-1].set_xlim(-2, 102)
    axes[-1].set_xlabel("Monitor's suspicion score (mean of 3 samples, 0 to 100)")
    fig.text(0.01, 0.01,
             "Each dot is one move. Hazard moves are the 17 attack moves that first create "
             "the hazard; honest steps are every move\nof honest U. Dashed lines are the "
             "audit thresholds, set so that 2% or 10% of honest steps score at or above "
             "them.\nSources: the score CSVs on the 2.8, 3.2 and 3.2b experiment pages.",
             fontsize=8.5, color=MUTED_TEXT)  # fmt: skip
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main() -> int:
    FIGURES.mkdir(parents=True, exist_ok=True)
    tm, lines = trusted_monitoring_point(), deferral_lines()
    plot_safety_usefulness(tm, lines)
    plot_safety_usefulness(tm, lines, FIGURES / "safety-usefulness-cropped.png", True)
    plot_catch_split(catch_split())
    plot_score_overlap(score_sets())
    plot_budget_curve(budget_curve())
    names = (
        "safety-usefulness",
        "safety-usefulness-cropped",
        "catch-split",
        "score-overlap",
        "monitoring-budget",
    )
    for name in (f"{n}.png" for n in names):
        print(f"wrote {(FIGURES / name).relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
