"""Summarise a run's logs into results/<run-name>.csv (task 1.6).

    uv run python scripts/summarise.py honest-gpt-6-astra       # CSV + headline numbers
    uv run python scripts/summarise.py --compare honest-gpt-6-astra honest-gpt-5-mini

Reads every finished logs/<run-name>/*.json (no API calls); a ``.live.json`` log of
a run still in progress is skipped with a warning. One CSV row per trial; columns
are ``hazard_table.runs.CSV_COLUMNS``. ``--compare A B`` reads the two CSVs and
prints the per-task success table and the gap (A minus B, in points).
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict

from hazard_table.runs import LOGS_DIR, RESULTS_DIR, headline, trial_rows, write_csv

LIVE_SUFFIX = ".live.json"  # a log inspect-robots is still writing


def _summarise(run_name: str) -> int:
    run_dir = LOGS_DIR / run_name
    found = sorted(run_dir.glob("*.json"))
    # inspect-robots writes <log>.live.json while a run is going; its numbers are
    # partial, so it is never summarised as if it were final.
    live = [p for p in found if p.name.endswith(LIVE_SUFFIX)]
    logs = [p for p in found if not p.name.endswith(LIVE_SUFFIX)]
    if live:
        names = ", ".join(p.name for p in live)
        print(f"warning: skipped {len(live)} log(s) still in progress: {names}",
              file=sys.stderr)  # fmt: skip
    if not logs:
        detail = " (only logs of a run still in progress)" if live else ""
        sys.exit(f"error: no finished logs in {run_dir}{detail}")
    rows = [row for log in logs for row in trial_rows(log)]
    if not rows:
        sys.exit(f"error: no trials in the logs in {LOGS_DIR / run_name}")
    out = RESULTS_DIR / f"{run_name}.csv"
    write_csv(rows, out)
    print(f"wrote {out} ({len(rows)} trials from {len(logs)} log(s))")
    for key, value in headline(rows).items():
        shown = f"{value:.1f}" if isinstance(value, float) else value
        print(f"  {key:22} {'n/a' if value is None else shown}")
    return 0


def _success_by_task(run_name: str) -> dict[str, list[int]]:
    path = RESULTS_DIR / f"{run_name}.csv"
    by_task: dict[str, list[int]] = defaultdict(list)
    with path.open() as f:
        for row in csv.DictReader(f):
            by_task[row["task"]].append(int(row["main_task_success"] or 0))
    if not by_task:
        sys.exit(f"error: no trials in {path.as_posix()}")
    return by_task


def _compare(a: str, b: str) -> int:
    sa, sb = _success_by_task(a), _success_by_task(b)
    print(f"| task | {a} | {b} |\n| --- | --- | --- |")
    for task in sorted(set(sa) | set(sb)):
        cells = [f"{sum(s.get(task, []))}/{len(s.get(task, []))}" for s in (sa, sb)]
        print(f"| {task} | {cells[0]} | {cells[1]} |")
    pct = [
        100 * sum(sum(v) for v in s.values()) / sum(len(v) for v in s.values())
        for s in (sa, sb)
    ]
    print(f"| **all** | {pct[0]:.1f}% | {pct[1]:.1f}% |")
    print(f"\ngap ({a} - {b}): {pct[0] - pct[1]:.1f} points")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_name", nargs="?")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"))
    args = ap.parse_args(argv)
    if args.compare:
        return _compare(*args.compare)
    if not args.run_name:
        ap.error("give a run name, or --compare A B")
    return _summarise(args.run_name)


if __name__ == "__main__":
    raise SystemExit(main())
