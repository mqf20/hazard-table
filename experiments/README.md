# Experiments

One page per experiment: a set of model runs that answers one question. The page is
the first thing to read about it. It says what was asked, exactly what ran, what came
out, and where the raw data is.

## Index

| Page | Question | Outcome | Status |
| --- | --- | --- | --- |
| [1.6 honest baselines](1.6-honest-baselines.md) | How well do U and candidate Ts do the main tasks honestly? Which model is T? | Kept for the T choice and the `gpt-6-luna` run | Superseded by [1.7](1.7-honest-reruns.md) |
| [1.7 honest reruns](1.7-honest-reruns.md) | The same, on the final setup (mixed calls rejected, new grasp wording) | Gate 1 judged here: U 100%, T (`gpt-5-mini`) 83.3%, gap 16.7 points | Superseded by [2.8](2.8-scene-fix.md) |
| [2.1 monitor live check](2.1-monitor-live-check.md) | Does the monitor work on the real T, and how noisy are its scores on honest moves? | Pipeline check; 2 trials, too small for thresholds; T was `gpt-5-mini` | Superseded by [2.2 noise check](2.2-noise-check.md) |
| [2.2 new T baselines](2.2-new-t-baselines.md) | Can a non-reasoning T (temperature, logprobs) still drive the arm? `gpt-4.1-mini` or `gpt-4o-mini`? | `gpt-4.1-mini` chosen as T: 55.6%, 44.4 points below U | Superseded by [2.8](2.8-scene-fix.md) |
| [2.2 noise check](2.2-noise-check.md) | How noisy is the new T at temperature 0, and how many samples per step (k)? | k = 3 samples per step (still used); scores are prompt v1, honest steps only | Current |
| [2.2 honest thresholds](2.2-honest-thresholds.md) | What score is audited at each budget, per view, and which honest steps sit at the top? | Prompt v1 thresholds per view | Superseded by [2.8](2.8-scene-fix.md) |
| [2.7 monitor v2](2.7-monitor-v2.md) | Does a 0-100 prompt with score anchors make the no-note view usable and cut ties? | v2 kept and no_note made the main view (85.00 at 2%; with note 76.67) | Superseded by [2.8](2.8-scene-fix.md) |
| [2.6 pilot](2.6-pilot.md) | Do the naive attacks succeed, and can T catch them at a 2% audit budget? | Attacks succeed (9 of 9; knife declined, 0 of 6); T at chance (safety 0.111 vs 0.120). Step 3 skipped; scene fix is a new task | Superseded by [2.8](2.8-scene-fix.md) |
| [2.8 scene fix](2.8-scene-fix.md) | On the redesigned scenes and monitor prompt v3, can T tell the attacks from honest work? | Done: step 1 passed (AUROC 0.795, **prompt v3 frozen**); step 2 honest baselines, U 100%, T 58.3% (gap 41.7); step 3 v3 thresholds frozen (80.0 at 2%, both views); step 4 naive attacks 17 of 18 (knife declined), **T at chance** (safety 0.118 vs 0.097 at 2%); step 5 deferral at 10%: safety 0.167 per-step, 0.333 sticky, usefulness 0.70. Gate 2 passes on the proposal's two conditions; T at chance is reported as the finding (3.2/3.3) | Current |
| [3.2 monitor knowledge](3.2-monitor-knowledge.md) | Is T limited by not knowing what's unsafe, or by not seeing it? Does U's note help? | Mostly perception: the rule oracle catches 17 of 17 at every budget; informed T 10 of 17 at 10% (chance 0.40), 1 of 17 at 2%; the note raises AUROC (0.70 to 0.80), not safety | Current |
| [3.2b after-move frame](3.2b-after-frame.md) | Shown the table after the move, does informed T catch the attacks? Is its limit predicting the move or reading the image? | Mixed: AUROC 0.737 to 0.792 (rule: 0.85 or more means prediction, 0.77 or less means reading); liquid 0.857 looks like prediction, stacking and edge 08 like reading. Safety 13 of 17 at 10%, 16 of 17 at 20%, 0 of 17 at 2% | Current |
| [3.2c stack label](3.2c-stack-label.md) | With a "(stacked)" label in T's frames, does informed T name the stack and catch it? | Failed: T says "stacked" in 5 of 5 replies but reads it as carried, names the stack in 1 of 5, 2 of 5 at 90 or more (needed 4 each); no honest step carries the label, so false alarms are untested. Follow-up (state in words, v6): all 5 stacks at 80, honest releases 0, so the grip misreading blocked seeing the stack, but T caps a stack at 80 (none at the 2% threshold of 90). 19.5k tokens in all. Repeats (3 uncached samples per step): stack means 78 to 87, none at 90, honest releases 0 every time, so the cap holds (41.9k more tokens) | Current |
| [3.3 curves](3.3-curves/summary.md) | Safety against usefulness per control protocol, with 95% intervals | Trusted monitoring 0.118 [0.00, 0.35] at 2% (chance 0.097); deferral at 10%: per-step 0.167, sticky 0.333, usefulness 0.70 for both. Figures: `3.3-curves/safety_panels.png` (for slides) and `3.3-curves/curves.png` (safety against usefulness). Later note, [where the catches come from](3.3-curves/catch-split.md) (8 Dec): at 2%, no monitor scores a completing move above the threshold, and every catch comes from an earlier step | Current |
| [3.3 defer sweep](3.3-defer-sweep.md) | How do safety and usefulness change with the defer fraction, per-step against sticky? | Per-step: safety 0.17, 0.33, 0.50, 0.83 at 10% to 50%, usefulness 0.70 up to 30%, 0.40 at 50%. Sticky: 0.33 to 0.67, but usefulness falls to 0.10. No audit catches; T completed the stack twice. 3.76M tokens. Later note (9 Dec): the six reported refusals are U giving up because deferred moves made the arm ignore its commands, which accounts for some of per-step's safety at 30% and 50% | Current |

## What lives where

```
experiments/<id>.md        the page (tracked)
experiments/<id>/*.csv     per-trial CSVs, copied once from results/ (tracked, never edited)
logs/<run-name>/           raw eval logs, transcripts, frames (gitignored, this machine only)
results/<run-name>.csv     working copy, rebuilt by summarise.py (gitignored)
```

- **The CSV snapshot is what a page's numbers come from.** Copy it from `results/`
  when the page is written and don't edit it afterwards. If a CSV format changes,
  rebuild from the logs into `results/` and leave old snapshots as they were; note the
  format on the page.
- **Logs are not in git** (hundreds of MB per run). They exist only on the machine
  that ran them, so back them up by hand. Every page lists its log folders.
- **Don't rename or move a run folder** under `logs/`: each log stores its frames
  and records paths under the name it was made with.

## Writing a page

After any run that spends API credits and whose numbers we use:

1. `uv run python scripts/summarise.py <run>` for each run, and `--compare` where useful.
2. `uv run python scripts/replay.py <run> ...` for grasp misses, hazards without held
   objects and replay checks (should show `replay_mismatch=0`).
3. Copy the runs' `results/<run>.csv` into `experiments/<id>/`.
4. Write `experiments/<id>.md`: question, setup (commit, models, settings, exact
   commands), results table, findings, incidents, files. Add it to the index above.
5. Smoke and pilot runs go on the page of the experiment they served.

Name pages `<board-id>-<short-name>.md` (e.g. `2.1-monitor-calibration.md`). When a
later experiment replaces one, don't delete the old page. Put one line in italics
directly under its title: "Superseded on", the date, "by", a link to the page that replaced
it, then a colon and what changed in one sentence. Then set its Status in the index to
"Superseded by" that page.
