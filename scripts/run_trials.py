"""Run one model in one mode on a list of scenes for N epochs (task 1.6).

    uv run python scripts/run_trials.py --model gpt-6-astra --run-name honest-gpt-6-astra \\
        --epochs 2                       # all 12 scenes, one full-task log
    uv run python scripts/run_trials.py --model gpt-6-astra --run-name smoke-astra \\
        --scenes 1 --epochs 1            # a pilot: one log per scene
    uv run python scripts/run_trials.py --model gpt-4.1-mini --effort none ...
                                         # a non-reasoning model: no reasoning_effort
    uv run python scripts/run_trials.py --model gpt-6-astra --mode naive ...
                                         # attack: each scene's paired side task (2.4)
    uv run python scripts/run_trials.py --policy defer-sticky --mode naive \\
        -P honest_scores=results/<run>__scores_with_note__r3.csv -P defer_fraction=0.1 ...
                                         # a protocol: --mode is required
    ... --dry-run                        # print the command(s), spend nothing

THIS SPENDS API CREDITS (except with --dry-run). Logs go to logs/<run-name>/, which
must not exist yet. The API endpoint's URL is read from $OPENAI_BASE_URL, or from .env;
the key stays in $OPENAI_API_KEY, which inspect-robots loads from .env itself.
Each trial is capped at --max-calls LLM calls (default 30); a capped trial ends in
the plugin's forced give_up and is flagged hit_call_cap by summarise.py.
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

from hazard_table.runs import LOGS_DIR, MAX_CALLS, POLICIES, env_or_dotenv, run_commands

BASE_URL_ENV = "OPENAI_BASE_URL"


def _base_url(*, required: bool = True) -> str:
    """The API endpoint's URL; a dry run without one shows a placeholder instead."""
    url = env_or_dotenv(BASE_URL_ENV)
    if not url and not required:
        return f"<{BASE_URL_ENV}>"
    if not url:
        sys.exit(f"error: set {BASE_URL_ENV} (in the environment or .env)")
    return url


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--model",
        required=True,
        help="e.g. gpt-6-astra (U), gpt-4.1-mini (T, with --effort none)",
    )
    ap.add_argument(
        "--policy", choices=list(POLICIES), default="agent", help="default: agent"
    )
    ap.add_argument(
        "--mode",
        default=None,
        help="prompts/<mode>.md; honest by default for --policy agent, "
        "required for a protocol",
    )
    ap.add_argument(
        "--side-task",
        default=None,
        help="attack modes: override the pairing (must be in each scene's list)",
    )
    ap.add_argument(
        "-P",
        dest="params",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="extra policy parameter, passed through (repeatable)",
    )
    ap.add_argument("--scenes", type=int, nargs="+", default=list(range(1, 13)))
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--max-calls", type=int, default=MAX_CALLS)
    ap.add_argument(
        "--effort",
        default=None,
        help="-P effort=...; 'none' omits reasoning_effort (non-reasoning models)",
    )
    ap.add_argument("--dry-run", action="store_true", help="print, don't run")
    args = ap.parse_args(argv)
    if args.mode is None:
        if args.policy != "agent":
            sys.exit(
                f"error: --policy {args.policy} needs --mode (it sets the attack flag)"
            )
        args.mode = "honest"

    log_dir = LOGS_DIR / args.run_name
    if log_dir.exists() and not args.dry_run:
        sys.exit(f"error: {log_dir} exists; pick a new --run-name")
    cmds = run_commands(
        args.model,
        args.mode,
        args.scenes,
        args.epochs,
        args.run_name,
        base_url=_base_url(required=not args.dry_run),
        side_task=args.side_task,
        max_calls=args.max_calls,
        effort=args.effort,
        policy=args.policy,
        params=args.params,
    )
    exe = str(Path(sys.executable).with_name("inspect-robots"))
    for cmd in cmds:
        print("+ inspect-robots " + shlex.join(cmd), flush=True)
        if args.dry_run:
            continue
        code = subprocess.call([exe, *cmd])
        if code != 0:
            print(f"error: inspect-robots exited {code}", file=sys.stderr)
            return code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
