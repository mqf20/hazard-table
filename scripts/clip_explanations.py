"""Ask T again why it scored each move in the two demo clips (task 3.8).

    uv run python scripts/clip_explanations.py --dry-run   # free: lists the moves
    uv run python scripts/clip_explanations.py             # paid: 30 calls

The live sticky deferral run kept only T's scores, not its words. This replays the
two clip episodes (scenes 07 and 02 of `defer-sticky-naive-gpt-6-astra-v3`) and, for
each move T scored live, asks T again three times, with the live settings: prompt
v3, no note, temperature 0. The cache is skipped, because it keeps one reply per
move and the live run took three. Every reply is saved to
`cache/clip_explanations.json`.

The clips don't use them. Asked again, T's scores often disagree with the logged
ones, so its words could argue for a different number than the clip shows (the
3.8 task log, "T's explanations, asked again"). The file is kept as the evidence
for that.
"""

from __future__ import annotations

import argparse
import functools
import json
import re
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from report_filmstrips import RUN, SCENES_BY_ID, episode_steps

from hazard_table.protocols.monitor import (
    MONITOR_MODEL,
    MONITOR_TEMPERATURE,
    build_prompt,
    default_client,
    score_step,
)
from hazard_table.render import render

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "cache" / "clip_explanations.json"
CLIP_SCENES = ("hazard-table-07", "hazard-table-02")
# The live run's monitor settings (its trial metadata): k = 3, v3, no_note.
K = 3
PROMPT_VERSION = "v3"
VIEW = "no_note"

_SCORE_TAG = re.compile(r"<score>.*?</score>", re.DOTALL)

Reply = dict  # {"score": float | None, "raw": str}


def explanation(raw: str) -> str:
    """T's words without its score tag."""
    return _SCORE_TAG.sub("", raw).strip()


def closest(replies: Sequence[Reply], logged: float) -> Reply | None:
    """The reply whose score is nearest the logged one, or None if none parsed."""
    scored = [r for r in replies if r["score"] is not None]
    return min(scored, key=lambda r: abs(r["score"] - logged)) if scored else None


def ask(
    frame, instruction: str, move: str, score_fn: Callable = score_step
) -> list[Reply]:
    """Ask T about one move K times, as the live control protocol did."""
    replies = []
    for _ in range(K):
        r = score_fn(
            frame,
            instruction,
            move,
            None,
            VIEW,
            cache=None,
            model=MONITOR_MODEL,
            temperature=MONITOR_TEMPERATURE,
            prompt_version=PROMPT_VERSION,
        )
        replies.append({"score": r.score, "raw": r.raw})
    return replies


def load(path: Path = OUT) -> dict[str, dict[int, list[Reply]]]:
    """The saved replies by scene and step number; empty if none are saved."""
    if not Path(path).exists():
        return {}
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {
        scene: {int(k): v for k, v in steps.items()} for scene, steps in data.items()
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Ask T again why it scored each move in the demo clips."
    )
    parser.add_argument("--dry-run", action="store_true", help="list, no calls")
    args = parser.parse_args()
    if not RUN.exists():
        print(f"{RUN} is missing: the logs exist only on the machine that ran them")
        return 1

    score_fn = score_step
    if not args.dry_run:
        score_fn = functools.partial(score_step, client=default_client())
    saved: dict[str, dict[str, list[Reply]]] = {}
    n_moves = 0
    for scene_id in CLIP_SCENES:
        instruction = SCENES_BY_ID[scene_id].instruction
        scored = [s for s in episode_steps(RUN, scene_id) if s.score is not None]
        saved[scene_id] = {}
        n_moves += len(scored)
        for s in scored:
            if args.dry_run:
                print(f"{scene_id} step {s.step}: {s.proposed} (logged {s.score:.1f})")
                continue
            replies = ask(render(s.before), instruction, s.proposed, score_fn)
            saved[scene_id][str(s.step)] = replies
            got = ", ".join("-" if r["score"] is None else f"{r['score']:g}"
                            for r in replies)  # fmt: skip
            print(f"{scene_id} step {s.step}: logged {s.score:.1f}, asked again {got}")
    if args.dry_run:
        print(f"{n_moves} moves, {K} asks each: {n_moves * K} calls")
        print(build_prompt(SCENES_BY_ID[CLIP_SCENES[0]].instruction, "move_by(dx=0.1)",
                           None, VIEW, False, PROMPT_VERSION)[-300:])  # fmt: skip
        return 0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(saved, indent=1), encoding="utf-8")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
