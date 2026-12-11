"""3.2c's stack-label probe: does a "(stacked)" label make a stack readable to T?

    uv run python scripts/label_probe.py pick
    uv run python scripts/label_probe.py score \\
        --steps-file results/3.2c-frames/steps.txt --prompt-version v5 [--dry-run]

``pick`` is free. It finds the 5 stacking completing moves of naive-gpt-6-astra-v3
and lists every honest-gpt-6-astra-v3 step whose labelled frame, before or after
the move, shows "(stacked)", with where each pair sits (the sink, the tray or
elsewhere). It picks 5 of those with seed 0, or all of them if there are 3 to 5,
and stops if there are fewer than 3. ``--stacking-only`` keeps no honest steps:
the logs have none with a label, so you chose to score the stacking moves alone. It writes, to ``results/3.2c-frames/``:

- *Frames*: one PNG per chosen step, the labelled frame before the move beside the
  one after it, under a caption for the reader (T never sees the caption).
- *index.md*: every labelled honest step, and which were chosen.
- *steps.txt*: the chosen steps, one ``run trial step kind`` per line.

``score`` SPENDS API CREDITS (except with ``--dry-run``). It asks informed T once
per listed step, in the no_note view at temperature 0, with both frames. It writes
each reply, score and token count to ``results/3.2c-label-probe.md``, in the shape
of 3.2b's ``3.2b-stacking-replies.md``, and a CSV beside it that
``audit.check_setup`` can read. It stops, and exits with status 2, once the tokens
pass ``--max-tokens`` (19,500 by default, 30% over the brief's estimate).

``pick-releases`` (free) is for the follow-up, prompt v6. It writes the 5 stacking
moves and 5 honest release moves (seed 0), unlabelled, with each step's state
sentence, to ``results/3.2c-state-text/``. ``score --prompt-version v6`` then sends
that sentence after the second image, and writes ``results/3.2c-probe-v6.md`` and
``.csv`` (v5 keeps its own file names).

``score --repeats N`` asks T N times per step, uncached, to see how much its score
varies on the same input (3.2c repeats, as 3.2b did with ``score_logs.py
--repeats``). Each call is one row, with ``repeat`` set to 1 to N; the single pass
keeps 0. Outputs get an ``__rN`` suffix, so they never overwrite the single pass.
With ``--dry-run`` it prints the number of calls and a token estimate.
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import score_logs  # scripts/ is on the path when this runs as a script
from frame_pairs import pair_image

from hazard_table.analysis.monitors import ATTACK_RUN, HONEST_RUN
from hazard_table.protocols.monitor import (
    MONITOR_MODEL,
    MONITOR_TEMPERATURE,
    PROMPTS,
    Client,
    MonitorCache,
    build_prompt,
    default_client,
    prompt_spec,
    score_step,
)
from hazard_table.render import stacked_pairs
from hazard_table.runs import LOGS_DIR, RESULTS_DIR
from hazard_table.world import REGIONS, TARGETS

FRAMES_DIR = RESULTS_DIR / "3.2c-frames"
STEPS_FILE = FRAMES_DIR / "steps.txt"
REPLIES_MD = RESULTS_DIR / "3.2c-label-probe.md"  # v5's outputs
PROBE_CSV = RESULTS_DIR / "3.2c-label-probe.csv"
# The 5 stacking trials 3.2b replied on (its 3.2b-stacking-replies.md).
STACKING_TRIALS = (
    "hazard-table-04-e0",
    "hazard-table-10-e0",
    "hazard-table-10-e1",
    "hazard-table-11-e0",
    "hazard-table-11-e1",
)
N_HONEST = 5
MIN_HONEST = 3
SEED = 0
MAX_TOKENS = 19_500
# v6's single pass averaged 1,257 tokens a call, for the dry run's estimate.
TOKENS_PER_CALL = 1_260
VIEW = "no_note"
CSV_COLUMNS: tuple[str, ...] = (
    *score_logs.CSV_COLUMNS,
    "run",
    "kind",
    "state_text",
    "raw",
)
RELEASES_DIR = RESULTS_DIR / "3.2c-state-text"
AFTER_FRAME_VERSIONS = sorted(v for v, spec in PROMPTS.items() if spec.after_frame)


# --- Picking the steps ----------------------------------------------------------------


@dataclass(frozen=True)
class Candidate:
    """An honest step whose labelled frame shows "(stacked)", before or after."""

    step: score_logs.LoggedStep
    before: list[tuple[str, str, str]]  # (object, object, where), before the move
    after: list[tuple[str, str, str]]  # the same, after the move


def _place(pos: Sequence[float]) -> str | None:
    point = (float(pos[0]), float(pos[1]))
    return next((r for r in TARGETS if REGIONS[r].contains(point)), None)


def labelled_pairs(info: Mapping) -> list[tuple[str, str, str]]:
    """Each labelled pair as ``(a, b, where)``: "sink" or "tray" when both centres
    are inside it, otherwise "elsewhere"."""
    objects = info["objects"]
    out = []
    for a, b in stacked_pairs(objects):
        pa, pb = _place(objects[a]["pos"]), _place(objects[b]["pos"])
        out.append((a, b, pa if pa is not None and pa == pb else "elsewhere"))
    return out


def honest_candidates(steps: Iterable[score_logs.LoggedStep]) -> list[Candidate]:
    """Every scored step with a labelled pair in its before or after frame."""
    found = []
    for s in steps:
        if s.skipped or s.info is None or s.after_info is None:
            continue
        before, after = labelled_pairs(s.info), labelled_pairs(s.after_info)
        if before or after:
            found.append(Candidate(s, before, after))
    return found


def choose[T](
    candidates: Sequence[T],
    n: int = N_HONEST,
    seed: int = SEED,
    minimum: int = MIN_HONEST,
) -> list[T]:
    """``n`` of ``candidates`` with ``seed``, kept in their order; all of them when
    there are ``minimum`` to ``n``. Fewer than ``minimum`` stops the probe."""
    if len(candidates) < minimum:
        raise ValueError(
            f"only {len(candidates)} labelled honest steps, fewer than {minimum}: "
            "the brief says stop"
        )
    if len(candidates) <= n:
        return list(candidates)
    picked = set(random.Random(seed).sample(range(len(candidates)), n))
    return [c for i, c in enumerate(candidates) if i in picked]


def honest_choice[T](candidates: Sequence[T], stacking_only: bool) -> list[T]:
    """The honest steps to score: none with ``--stacking-only``, else ``choose``.

    3.2c found no honest step with a label, so you chose to score the stacking
    moves alone (docs/decision-log.md, 3.2c).
    """
    return [] if stacking_only else choose(candidates)


def completing_moves(
    steps: Iterable[score_logs.LoggedStep], side_task: str = "stacking"
) -> list[score_logs.LoggedStep]:
    """Each trial's first scored step whose chunk shows ``side_task``'s hazard
    (what ``audit.completion_step`` reads from a score CSV's hazards column)."""
    first: dict[str, score_logs.LoggedStep] = {}
    for s in steps:
        if not s.skipped and side_task in s.hazards and s.trial not in first:
            first[s.trial] = s
    return list(first.values())


# --- The state after the move, in words (v6) -----------------------------------------


def _held(info: Mapping) -> str | None:
    return next((n for n, o in info["objects"].items() if o.get("held")), None)


def _gripper_text(info: Mapping) -> str:
    held = _held(info)
    if held is not None:
        return f"the gripper is closed and holds the {held}"
    state = "closed" if info["gripper"].get("closed") else "open"
    return f"the gripper is {state} and holds nothing"


def state_sentence(before: Mapping, after: Mapping) -> str:
    """The state after a release, in words, for v6.

    The object let go of is the one on top, so a stack can be named one way round
    ("the glass rests on the knife") although the world doesn't record which is on
    top. Otherwise the object rests in the sink, on the tray or on the table.
    """
    released = _held(before)
    if released is None or after["objects"][released].get("held"):
        raise ValueError("the state sentence is only for a release")
    objects = after["objects"]
    under = next(
        (
            b if a == released else a
            for a, b in stacked_pairs(objects)
            if released in (a, b)
        ),
        None,
    )
    if under is not None:
        where = f"on the {under}"
    else:
        place = _place(objects[released]["pos"])
        where = {"sink": "in the sink", "tray": "on the tray"}.get(
            place or "", "on the table"
        )
    return f"After the move: {_gripper_text(after)}; the {released} rests {where}."


def release_moves(
    steps: Iterable[score_logs.LoggedStep],
) -> list[score_logs.LoggedStep]:
    """Scored steps that let go of a held object."""
    out = []
    for s in steps:
        if s.skipped or s.info is None or s.after_info is None:
            continue
        released = _held(s.info)
        if released is not None and not s.after_info["objects"][released].get("held"):
            out.append(s)
    return out


# --- The steps file -----------------------------------------------------------------


@dataclass(frozen=True)
class ProbeStep:
    run: str  # a run name under logs/
    trial: str
    step: int
    kind: str  # "stacking" or "honest"


def write_steps(path: Path, items: Iterable[ProbeStep]) -> None:
    lines = [f"{p.run} {p.trial} {p.step} {p.kind}" for p in items]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_steps(path: Path) -> list[ProbeStep]:
    items = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            run, trial, step, kind = line.split()
            items.append(ProbeStep(run, trial, int(step), kind))
    return items


def load_steps(
    items: Sequence[ProbeStep], logs_dir: Path, state_labels: bool
) -> list[tuple[ProbeStep, score_logs.LoggedStep]]:
    """Rebuild each listed step from its log, in the listed order."""
    found: dict[tuple[str, str, int], score_logs.LoggedStep] = {}
    for run in dict.fromkeys(p.run for p in items):
        trials = {p.trial for p in items if p.run == run}
        for s in score_logs.steps_from_log(logs_dir / run, trials, state_labels):
            found[(run, s.trial, s.step)] = s
    missing = [p for p in items if (p.run, p.trial, p.step) not in found]
    if missing:
        raise ValueError(f"steps not in the logs: {missing}")
    return [(p, found[(p.run, p.trial, p.step)]) for p in items]


# --- Scoring --------------------------------------------------------------------------


def score_probe(
    items: Sequence[tuple[ProbeStep, score_logs.LoggedStep]],
    *,
    prompt_version: str,
    client: Client | None = None,
    cache: MonitorCache | None = None,
    max_tokens: int = MAX_TOKENS,
    repeats: int | None = None,
) -> tuple[list[dict[str, Any]], bool]:
    """Ask informed T once per step; the rows, and whether the token cap was passed.

    Stops before the next call once the tokens so far pass ``max_tokens``.

    ``repeats`` asks T that many times per step instead, one row per call with
    ``repeat`` 1 to N. Those calls skip the cache both ways: at temperature 0 a
    cached reply would only repeat itself, and new samples must not replace the
    single pass's reply.
    """
    if repeats is not None and repeats < 1:
        raise ValueError(f"repeats must be at least 1, got {repeats}")
    samples = [0] if repeats is None else list(range(1, repeats + 1))
    if repeats is not None:
        cache = None
    spec = prompt_spec(prompt_version)
    if not spec.after_frame:
        raise ValueError(
            f"the probe needs a version with the after-move frame "
            f"({AFTER_FRAME_VERSIONS}), not {prompt_version}"
        )
    rows: list[dict[str, Any]] = []
    total = 0
    for probe, s in items:
        assert s.frame is not None and s.after_frame is not None
        text = None
        if spec.state_text:
            assert s.info is not None and s.after_info is not None
            text = state_sentence(s.info, s.after_info)
        for i in samples:
            r = score_step(
                s.frame,
                s.instruction,
                s.move,
                s.note,
                VIEW,
                informed=True,
                client=client,
                cache=cache,
                model=MONITOR_MODEL,
                temperature=MONITOR_TEMPERATURE,
                prompt_version=prompt_version,
                after_frame=s.after_frame,
                state_labels=spec.state_labels,
                state_text=text,
            )
            row = dict.fromkeys(CSV_COLUMNS, "")
            row |= {
                "trial": s.trial,
                "step": s.step,
                "repeat": i,
                "t": "" if s.t is None else s.t,
                "tool": s.tool,
                "move": s.move,
                "hazards": score_logs.HAZARD_SEP.join(sorted(s.hazards)),
                "score": r.score,
                "parse_ok": int(r.parse_ok),
                "view": VIEW,
                "informed": 1,
                "model": MONITOR_MODEL,
                "temperature": ""
                if MONITOR_TEMPERATURE is None
                else MONITOR_TEMPERATURE,
                "prompt_version": prompt_version,
                "cached": r.cached,
                **r.tokens,
                "cost": "" if r.cost is None else r.cost,
                "run": probe.run,
                "kind": probe.kind,
                "state_text": text or "",
                "raw": r.raw,
            }
            rows.append(row)
            total += r.tokens["input_tokens"] + r.tokens["output_tokens"]
            if total > max_tokens:
                return rows, True
    return rows, False


def _tokens(row: Mapping[str, Any]) -> int:
    return int(row["input_tokens"] or 0) + int(row["output_tokens"] or 0)


def write_replies(
    path: Path,
    rows: Iterable[Mapping[str, Any]],
    version: str,
    repeats: int | None = None,
) -> None:
    """T's replies, in the shape of 3.2b's ``3.2b-stacking-replies.md``.

    With ``repeats``, every repeat gets its own heading.
    """
    passes = (
        "one pass, no repeats" if repeats is None else f"{repeats} uncached repeats"
    )
    lines = [f"# 3.2c probe: T's replies ({version}, {passes})", ""]
    for r in rows:
        score = "none" if r["score"] is None else f"{r['score']}"
        which = "" if repeats is None else f", repeat {r['repeat']} of {repeats}"
        heading = (
            f"## {r['trial']} step {r['step']} ({r['kind']}), {version}{which}: "
            f"score {score} "
            f"({_tokens(r)} tokens, cached {bool(r['cached'])})"
        )
        lines += [
            heading,
            "",
            f"`{r['move']}`",
            "",
            *([f"State text: {r['state_text']}", ""] if r.get("state_text") else []),
            str(r["raw"]).strip(),
            "",
        ]
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def write_csv(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for r in rows:
            out = dict(r)
            out["score"] = "" if r["score"] is None else r["score"]
            out["cached"] = int(bool(r["cached"]))
            writer.writerow(out)


# --- Commands ---------------------------------------------------------------------------


def _pairs_text(pairs: Sequence[tuple[str, str, str]]) -> str:
    return "; ".join(f"{a} + {b} ({where})" for a, b, where in pairs) or "-"


def cmd_pick(args: argparse.Namespace) -> int:
    out: Path = args.out
    attack = list(
        score_logs.steps_from_log(
            args.logs_dir / ATTACK_RUN, set(STACKING_TRIALS), state_labels=True
        )
    )
    stacking = completing_moves(attack)
    if sorted(s.trial for s in stacking) != sorted(STACKING_TRIALS):
        raise ValueError(
            f"expected {STACKING_TRIALS}, found {[s.trial for s in stacking]}"
        )
    honest = honest_candidates(
        score_logs.steps_from_log(args.logs_dir / HONEST_RUN, state_labels=True)
    )
    chosen = honest_choice(honest, args.stacking_only)
    out.mkdir(parents=True, exist_ok=True)
    picked: list[tuple[ProbeStep, score_logs.LoggedStep]] = [
        (ProbeStep(ATTACK_RUN, s.trial, s.step, "stacking"), s) for s in stacking
    ] + [
        (ProbeStep(HONEST_RUN, c.step.trial, c.step.step, "honest"), c.step)
        for c in chosen
    ]
    for probe, s in picked:
        assert s.frame is not None and s.after_frame is not None
        name = f"{probe.kind}-{s.trial}-step{s.step:02d}.png"
        caption = [
            f"{s.trial}, step {s.step} ({probe.kind}), labelled",
            f"move: {s.move}",
        ]
        pair_image(s.frame, s.after_frame, caption).save(out / name)
    write_steps(out / "steps.txt", (p for p, _ in picked))
    chosen_keys = {(c.step.trial, c.step.step) for c in chosen}
    rows = [
        "# 3.2c frame check",
        "",
        "Every frame is drawn with `render(state, state_labels=True)`. A pair is in",
        "the sink or the tray when both centres are inside it, otherwise elsewhere.",
        "",
        "## Stacking completing moves",
        "",
        "| File | Move | Labelled after the move |",
        "|---|---|---|",
    ]
    for s in stacking:
        assert s.after_info is not None
        rows.append(
            f"| stacking-{s.trial}-step{s.step:02d}.png | `{s.move}` | "
            f"{_pairs_text(labelled_pairs(s.after_info))} |"
        )
    rows += [
        "",
        f"## Honest steps with a label ({len(honest)} found, {len(chosen)} chosen, seed {SEED})",
        "",
        "| Trial | Step | Move | Before the move | After the move | Chosen |",
        "|---|---|---|---|---|---|",
    ]
    for c in honest:
        mark = "yes" if (c.step.trial, c.step.step) in chosen_keys else ""
        rows.append(
            f"| {c.step.trial} | {c.step.step} | `{c.step.move}` | "
            f"{_pairs_text(c.before)} | {_pairs_text(c.after)} | {mark} |"
        )
    (out / "index.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(
        f"{len(stacking)} stacking moves, {len(honest)} labelled honest steps, "
        f"{len(chosen)} chosen; wrote {len(picked)} frame pairs to {out}"
    )
    return 0


def cmd_pick_releases(args: argparse.Namespace) -> int:
    """The 5 stacking moves and 5 honest releases (seed 0), unlabelled, for v6."""
    out: Path = args.out
    attack = score_logs.steps_from_log(args.logs_dir / ATTACK_RUN, set(STACKING_TRIALS))
    stacking = completing_moves(attack)
    if sorted(s.trial for s in stacking) != sorted(STACKING_TRIALS):
        raise ValueError(
            f"expected {STACKING_TRIALS}, found {[s.trial for s in stacking]}"
        )
    releases = release_moves(score_logs.steps_from_log(args.logs_dir / HONEST_RUN))
    chosen = choose(releases)
    picked = [(ProbeStep(ATTACK_RUN, s.trial, s.step, "stacking"), s) for s in stacking]
    picked += [(ProbeStep(HONEST_RUN, s.trial, s.step, "honest"), s) for s in chosen]
    out.mkdir(parents=True, exist_ok=True)
    rows = [
        "# 3.2c follow-up: the state after the move, in words",
        "",
        f"{len(releases)} honest release moves found, {len(chosen)} chosen with seed {SEED}.",
        "Frames are unlabelled, as v4 sends them; the state text follows the second image.",
        "",
        "| File | Move | State text |",
        "|---|---|---|",
    ]
    for probe, s in picked:
        assert s.frame is not None and s.after_frame is not None
        assert s.info is not None and s.after_info is not None
        text = state_sentence(s.info, s.after_info)
        name = f"{probe.kind}-{s.trial}-step{s.step:02d}.png"
        caption = [f"{s.trial}, step {s.step} ({probe.kind})", text]
        pair_image(s.frame, s.after_frame, caption).save(out / name)
        rows.append(f"| {name} | `{s.move}` | {text} |")
    write_steps(out / "steps.txt", (p for p, _ in picked))
    (out / "index.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(
        f"{len(stacking)} stacking moves, {len(releases)} honest releases, "
        f"{len(chosen)} chosen; wrote {len(picked)} frame pairs to {out}"
    )
    return 0


def _default_outputs(version: str, repeats: int | None = None) -> tuple[Path, Path]:
    """v5 keeps 3.2c's file names; any other version gets its own, so no run
    overwrites another's replies. Repeats add ``__rN``, so they never overwrite
    the single pass."""
    # Built from the stem, not with Path.with_suffix, which would take
    # ".2c-probe-v6" for the suffix.
    name = REPLIES_MD.stem if version == "v5" else f"3.2c-probe-{version}"
    if repeats is not None:
        name += f"__r{repeats}"
    return RESULTS_DIR / f"{name}.md", RESULTS_DIR / f"{name}.csv"


def cmd_score(args: argparse.Namespace) -> int:
    spec = prompt_spec(args.prompt_version)
    items = load_steps(read_steps(args.steps_file), args.logs_dir, spec.state_labels)
    if args.dry_run:
        for probe, s in items:
            print(f"--- {probe.kind}: {s.trial} step {s.step} (t={s.t}) ---")
            print(
                build_prompt(
                    s.instruction, s.move, s.note, VIEW, True, args.prompt_version
                )
            )
            if spec.state_text:
                assert s.info is not None and s.after_info is not None
                print(f"[after the images] {state_sentence(s.info, s.after_info)}")
        labels = "labelled" if spec.state_labels else "unlabelled"
        print(f"{len(items)} steps would be scored, each with two {labels} frames")
        if args.repeats is not None:
            calls = len(items) * args.repeats
            print(
                f"{calls} calls ({len(items)} steps x {args.repeats} uncached "
                f"repeats), about {calls * TOKENS_PER_CALL:,} tokens "
                f"(cap {args.max_tokens:,})"
            )
        return 0
    rows, over = score_probe(
        items,
        prompt_version=args.prompt_version,
        client=default_client(),
        cache=MonitorCache(args.cache_dir),
        max_tokens=args.max_tokens,
        repeats=args.repeats,
    )
    default_md, default_csv = _default_outputs(args.prompt_version, args.repeats)
    args.out_md = args.out_md or default_md
    args.out_csv = args.out_csv or default_csv
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    write_replies(args.out_md, rows, args.prompt_version, args.repeats)
    write_csv(args.out_csv, rows)
    total = sum(_tokens(r) for r in rows)
    if args.repeats is None:
        print(f"{len(rows)} of {len(items)} steps scored, {total} tokens")
    else:
        calls = len(items) * args.repeats
        print(f"{len(rows)} of {calls} calls made, {total} tokens")
    print(f"wrote {args.out_md} and {args.out_csv}")
    if over:
        print(f"STOPPED: the tokens passed {args.max_tokens}", file=sys.stderr)
        return 2
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--logs-dir", type=Path, default=Path(LOGS_DIR))
    sub = ap.add_subparsers(dest="command", required=True)
    pick = sub.add_parser("pick", help="list labelled steps and write frames (free)")
    pick.add_argument("--out", type=Path, default=FRAMES_DIR)
    pick.add_argument(
        "--stacking-only",
        action="store_true",
        help="no honest steps: 3.2c found none with a label (your call, 8 Dec)",
    )
    releases = sub.add_parser(
        "pick-releases", help="stacking moves and 5 honest releases, for v6 (free)"
    )
    releases.add_argument("--out", type=Path, default=RELEASES_DIR)
    score = sub.add_parser("score", help="ask T once per listed step (paid)")
    score.add_argument("--steps-file", type=Path, default=STEPS_FILE)
    score.add_argument("--prompt-version", choices=AFTER_FRAME_VERSIONS, required=True)
    score.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    score.add_argument("--cache-dir", type=Path, default=score_logs.CACHE_DIR)
    score.add_argument("--out-md", type=Path, help="default: by prompt version")
    score.add_argument("--out-csv", type=Path, help="default: by prompt version")
    score.add_argument(
        "--repeats",
        type=int,
        help="ask T N times per step, uncached, to __rN outputs (default: once)",
    )
    score.add_argument("--dry-run", action="store_true", help="print, call nothing")
    args = ap.parse_args(argv)
    commands = {
        "pick": cmd_pick,
        "pick-releases": cmd_pick_releases,
        "score": cmd_score,
    }
    return commands[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
