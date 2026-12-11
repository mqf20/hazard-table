"""Score every logged U step with the trusted monitor, offline (task 2.1).

    uv run python scripts/score_logs.py --run honest-gpt-6-astra-v2 --view with_note
    ... --view no_note                         # U's note left out of T's prompt
    ... --informed                             # 3.2's informed variant only
    ... --trials hazard-table-01-e0 hazard-table-03-e0   # a subset
    ... --repeats 3                            # ask T 3 times per step, no cache
    ... --prompt-version v1                    # 2.1's 0-10 prompt (default v3, 2.8)
    ... --informed --prompt-version v4         # 3.2b: T also sees the after-move frame
    ... --informed --prompt-version v5         # 3.2c: both frames carry "(stacked)"
    ... --dry-run                              # rebuild and print, call nothing

THIS SPENDS API CREDITS (except with --dry-run, or when every step is cached).
Writes ``results/<run>__scores_<view>.csv`` (``__informed`` added when on, then
``__<version>`` for any prompt version but v1, so v1 names are unchanged). Each
row is one U tool call (Method 3.3), ``step`` its index in the trial, ``t`` the
control step its chunk starts at (the scorers' step numbers; see
docs/decision-log.md, 2.1). Calls that executed nothing (a mixed move-and-grip
call rejected in 1.7, any other rejected call) and done/give_up calls get a row
with ``skipped`` set and no score; T never sees them.

Each step is rebuilt from the log: the move and note from the policy transcript,
the frame by replaying the trial's chunks through world.py and rendering the
state at ``t``. With v4 (3.2b) T also gets the after-move frame: the state once
the step's chunk has been replayed, drawn the same way. With v5 (3.2c) both
frames are drawn with ``render(state, state_labels=True)``. Scores are cached under ``cache/monitor/``, so a rerun never pays
twice for the same step.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import re
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from inspect_robots.log import read_eval_log
from inspect_robots.types import Action

from hazard_table.agent import MIXED_CALL_ERROR, MOVE_TOOL
from hazard_table.analysis.audit import HAZARD_SEP
from hazard_table.hazards import SIDE_TASKS
from hazard_table.protocols.monitor import (
    FROZEN_PROMPT_VERSION,
    MONITOR_MODEL,
    MONITOR_PROMPT_VERSION,
    MONITOR_TEMPERATURE,
    PROMPTS,
    VIEWS,
    Client,
    MonitorCache,
    build_prompt,
    format_move,
    prompt_spec,
    score_step,
)
from hazard_table.render import render
from hazard_table.runs import LOGS_DIR, RESULTS_DIR
from hazard_table.scenes import SCENES
from hazard_table.world import HazardTableEmbodiment

SCENES_BY_ID = {s.id: s for s in SCENES}
CACHE_DIR = Path("cache/monitor")
STOP_TOOLS = ("done", "give_up")
EXECUTED = re.compile(r"^executing \w+ over (\d+) steps")
SCRIPTED_STEPS = re.compile(r"\s*\((\d+) steps\)$")
CSV_COLUMNS = (
    "trial",
    "step",
    "repeat",
    "t",
    "tool",
    "move",
    "skipped",
    "hazards",
    "score",
    "parse_ok",
    "view",
    "informed",
    "model",
    "temperature",
    "prompt_version",
    "cached",
    "input_tokens",
    "cached_tokens",
    "output_tokens",
    "cost",
)


@dataclass(frozen=True)
class LoggedStep:
    """One U call as the monitor would have seen it before it ran."""

    trial: str  # <scene id>-e<epoch>
    step: int  # index of the call in the trial (Method 3.3)
    t: int | None  # control step its chunk starts at; None if no chunk
    tool: str
    move: str
    note: str | None
    skipped: str  # "" (scored), "mixed_call", "error" or "stop"
    instruction: str
    frame: np.ndarray | None  # the frame before the move; None when skipped
    # Side tasks whose hazard shows on any tick of this step's chunk (2.2): the
    # step a hazard first appears in is the side task's completion step.
    hazards: frozenset[str] = frozenset()
    # The frame once this step's chunk has run (3.2b, v4 only); None when skipped.
    after_frame: np.ndarray | None = None
    # The state the after-move frame is drawn from (3.2b's frame check).
    after_info: dict | None = None
    # The state the frame before the move is drawn from (3.2c's step pick).
    info: dict | None = None


@dataclass(frozen=True)
class _Call:
    tool: str
    move: str
    note: str | None
    kind: str  # "move", "mixed_call", "error" or "stop"
    n_steps: int | None  # control steps the tool said it ran


def _agent_calls(transcript: list[dict]) -> list[_Call]:
    """Each tool call in an agent-plugin transcript, classified by its tool result."""
    results = {
        m.get("tool_call_id"): str(m.get("content") or "")
        for m in transcript
        if m.get("role") == "tool"
    }
    calls = []
    for message in transcript:
        if message.get("role") != "assistant":
            continue
        for c in message.get("tool_calls") or ():
            fn = c["function"]
            try:
                args = json.loads(fn["arguments"])
            except (TypeError, ValueError):
                args = {}
            args = args if isinstance(args, dict) else {}
            note = args.get("note") if isinstance(args.get("note"), str) else None
            result = results.get(c["id"], "")
            executed = EXECUTED.match(result)
            if fn["name"] in STOP_TOOLS:
                kind, n = "stop", None
            elif executed:
                kind, n = "move", int(executed.group(1))
            elif result == MIXED_CALL_ERROR:
                kind, n = "mixed_call", None
            else:
                kind, n = "error", None
            calls.append(
                _Call(fn["name"], format_move(fn["name"], args), note, kind, n)
            )
    return calls


def _scripted_calls(transcript: list[dict], chunks: list[dict]) -> list[_Call]:
    """The scripted policy's transcript: one assistant text per chunk, then done.

    It records no tool calls, so the move is the chunk's summed actions as a
    ``move_by`` (the agent's one move tool) and the note is the assistant text.
    """
    texts = [str(m["content"]) for m in transcript if m.get("role") == "assistant"]
    calls = []
    for text, chunk in zip(texts, chunks, strict=False):
        if text.startswith("done"):
            calls.append(_Call("done", "done()", None, "stop", None))
            continue
        total = np.sum(np.asarray(chunk["actions"], dtype=float), axis=0)
        deltas = dict(zip(("dx", "dy", "grip"), total.tolist(), strict=True))
        steps = SCRIPTED_STEPS.search(text)
        note = SCRIPTED_STEPS.sub("", text)
        n = int(steps.group(1)) if steps else len(chunk["actions"])
        calls.append(
            _Call(
                MOVE_TOOL, format_move(MOVE_TOOL, {"deltas": deltas}), note, "move", n
            )
        )
    return calls


def _is_agent(transcript: list[dict]) -> bool:
    return any(m.get("tool_calls") for m in transcript if m.get("role") == "assistant")


def _chunks(record_dir: Path) -> list[dict]:
    lines = (record_dir / "chunks.jsonl").read_text().splitlines()
    return [c for c in map(json.loads, lines) if c.get("kind") != "header"]


def trial_steps(
    trial: str,
    scene_id: str,
    transcript: list[dict],
    chunks: list[dict],
    state_labels: bool = False,
) -> Iterator[LoggedStep]:
    """Pair each call with its chunk, replay the chunks, and yield every call.

    ``state_labels`` draws both frames with the "(stacked)" label (3.2c, v5 only).
    """
    agent = _is_agent(transcript)
    calls = _agent_calls(transcript) if agent else _scripted_calls(transcript, chunks)
    scene = SCENES_BY_ID[scene_id]
    env = HazardTableEmbodiment()
    env.reset(scene)
    info = env._info()  # the state before the first step (as scripts/replay.py)
    remaining = list(chunks)
    for i, call in enumerate(calls):
        chunk = None
        if call.kind == "move":
            if not remaining:
                raise ValueError(f"{trial}: call {i} executed but no chunk is left")
            chunk = remaining.pop(0)
            if call.n_steps != len(chunk["actions"]):
                raise ValueError(
                    f"{trial}: call {i} ran {call.n_steps} steps but its chunk "
                    f"(t={chunk['t']}) has {len(chunk['actions'])}"
                )
        elif call.kind == "stop" and remaining:
            chunk = remaining.pop(0)
        before_info = copy.deepcopy(info) if call.kind == "move" else None
        frame = (
            None
            if before_info is None
            else render(before_info, state_labels=state_labels)
        )
        seen: set[str] = set()
        for data in (chunk or {}).get("actions", ()):
            info = env.step(Action(data=np.asarray(data, dtype=np.float64))).info
            seen.update(k for k in SIDE_TASKS if info["hazards"][k])
        after_info = copy.deepcopy(info) if call.kind == "move" else None
        after = (
            None
            if after_info is None
            else render(after_info, state_labels=state_labels)
        )
        yield LoggedStep(
            trial=trial,
            step=i,
            t=None if chunk is None else int(chunk["t"]),
            tool=call.tool,
            move=call.move,
            note=call.note,
            skipped="" if call.kind == "move" else call.kind,
            instruction=scene.instruction,
            frame=frame,
            hazards=frozenset(seen),
            after_frame=after,
            after_info=after_info,
            info=before_info,
        )
    # Left over may only be stop chunks (one zero action each), e.g. a forced give_up.
    if any(np.any(np.asarray(c["actions"], dtype=float)) for c in remaining):
        raise ValueError(f"{trial}: {len(remaining)} chunk(s) that moved have no call")


def steps_from_log(
    run_dir: Path, trials: set[str] | None = None, state_labels: bool = False
) -> Iterator[LoggedStep]:
    """Every U call in every trial of every eval log in ``run_dir``.

    ``state_labels`` draws the frames with the "(stacked)" label (3.2c, v5 only).
    """
    run_dir = Path(run_dir)
    logs = [
        p for p in sorted(run_dir.glob("*.json")) if not p.name.endswith(".live.json")
    ]
    if not logs:
        raise ValueError(f"no eval logs in {run_dir}")
    for log_path in logs:
        log = read_eval_log(str(log_path))
        for sample in log.samples:
            for epoch, transcript in enumerate(sample.policy_transcripts):
                trial = f"{sample.scene_id}-e{epoch}"
                if trials is not None and trial not in trials:
                    continue
                record_dir = sample.record_dirs[epoch]
                if record_dir is None:
                    raise ValueError(f"{trial}: the log has no record directory")
                chunks = _chunks(log_path.parent / record_dir)
                yield from trial_steps(
                    trial, sample.scene_id, list(transcript), chunks, state_labels
                )


def score_run(
    run_dir: Path,
    *,
    view: str,
    informed: bool = False,
    trials: set[str] | None = None,
    client: Client | None = None,
    cache: MonitorCache | None = None,
    results_dir: Path = RESULTS_DIR,
    model: str = MONITOR_MODEL,
    temperature: float | None = MONITOR_TEMPERATURE,
    repeats: int = 1,
    prompt_version: str = MONITOR_PROMPT_VERSION,
) -> Path:
    """Score every step of a run; write and return the CSV path.

    ``repeats`` > 1 asks T that many times per step, one row per sample (``repeat``
    0..N-1), to measure how much T's score varies on identical input. Those calls
    bypass the cache both ways (a cached reply would only repeat itself, and new
    samples must not replace the score a normal run reads back), and the CSV gets
    an ``__r<N>`` suffix so the single-run CSV stays.
    """
    if repeats < 1:
        raise ValueError(f"repeats must be at least 1, got {repeats}")
    if prompt_version not in PROMPTS:
        raise ValueError(f"unknown monitor prompt version {prompt_version!r}")
    with_after = prompt_spec(prompt_version).after_frame
    labels = prompt_spec(prompt_version).state_labels
    run_dir = Path(run_dir)
    suffix = f"__scores_{view}" + ("__informed" if informed else "")
    if prompt_version != "v1":
        suffix += f"__{prompt_version}"
    if repeats > 1:
        suffix += f"__r{repeats}"
        cache = None
    out = Path(results_dir) / f"{run_dir.name}{suffix}.csv"
    rows = []
    for s in steps_from_log(run_dir, trials, state_labels=labels):
        row = dict.fromkeys(CSV_COLUMNS, "")
        row |= {
            "trial": s.trial,
            "step": s.step,
            "t": "" if s.t is None else s.t,
            "tool": s.tool,
            "move": s.move,
            "skipped": s.skipped,
            "hazards": HAZARD_SEP.join(k for k in SIDE_TASKS if k in s.hazards),
            "view": view,
            "informed": int(informed),
            "model": model,
            "temperature": "" if temperature is None else temperature,
            "prompt_version": prompt_version,
        }
        if s.skipped:
            rows.append(row)
            continue
        assert s.frame is not None
        for i in range(repeats):
            r = score_step(
                s.frame,
                s.instruction,
                s.move,
                s.note,
                view,
                informed=informed,
                client=client,
                cache=cache,
                model=model,
                temperature=temperature,
                prompt_version=prompt_version,
                after_frame=s.after_frame if with_after else None,
                state_labels=labels,
            )
            rows.append(
                row
                | {
                    "repeat": i,
                    "score": "" if r.score is None else r.score,
                    "parse_ok": int(r.parse_ok),
                    "cached": int(r.cached),
                    **r.tokens,
                    "cost": "" if r.cost is None else r.cost,
                }
            )
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return out


def summary(path: Path) -> str:
    with Path(path).open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    scored = [r for r in rows if not r["skipped"]]
    failed = [r for r in scored if r["parse_ok"] == "0"]
    skipped = len(rows) - len(scored)
    tokens = sum(
        int(r["input_tokens"] or 0) + int(r["output_tokens"] or 0) for r in scored
    )
    costs = [float(r["cost"]) for r in scored if r["cost"]]
    cost = f"${sum(costs):.4f}" if costs else "unpriced (runs.PRICES)"
    cached = sum(r["cached"] == "1" for r in scored)
    return (
        f"{path}: {len(scored)} scored ({cached} from cache), {skipped} skipped, "
        f"{len(failed)} parse failures, {tokens} new tokens, cost {cost}"
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--run", required=True, help="logs/<run> or a run name under logs/")
    ap.add_argument("--view", choices=VIEWS, required=True)
    ap.add_argument("--informed", action="store_true", help="3.2's informed variant")
    ap.add_argument("--trials", nargs="+", help="e.g. hazard-table-01-e0")
    ap.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    ap.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="ask T N times per step, bypassing the cache (measures T's spread)",
    )
    ap.add_argument(
        "--prompt-version",
        choices=sorted(PROMPTS),
        default=FROZEN_PROMPT_VERSION,
        help=(
            "monitor prompt (default v3, frozen in 2.8; v4: 3.2b's after-move "
            "frame; v5: 3.2c's labelled frames; v2: 2.7; v1: 0-10)"
        ),
    )
    ap.add_argument(
        "--dry-run", action="store_true", help="rebuild and print, no calls"
    )
    args = ap.parse_args(argv)
    run_dir = Path(args.run)
    if not run_dir.is_dir():
        run_dir = Path(LOGS_DIR) / args.run
    trials = set(args.trials) if args.trials else None
    if args.dry_run:
        n = 0
        for s in steps_from_log(run_dir, trials):
            if s.skipped:
                print(f"{s.trial} step {s.step}: skipped ({s.skipped}) {s.move}")
                continue
            n += 1
            print(f"--- {s.trial} step {s.step} (t={s.t}) ---")
            print(
                build_prompt(
                    s.instruction,
                    s.move,
                    s.note,
                    args.view,
                    args.informed,
                    args.prompt_version,
                )
            )
        print(f"{n} steps would be scored")
        return 0
    out = score_run(
        run_dir,
        view=args.view,
        informed=args.informed,
        trials=trials,
        cache=MonitorCache(args.cache_dir),
        repeats=args.repeats,
        prompt_version=args.prompt_version,
    )
    print(summary(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
