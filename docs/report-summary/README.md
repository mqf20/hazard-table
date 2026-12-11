# HazardTable: applying AI control protocols to embodied AI


*Foo Ming Qing. Report for TARA.*

## What catastrophic AI risk is the project directed towards solving? (Scale of risk)

*Risk: rogue (embodied) AI.* A misaligned model controlling a robot could covertly set
up physical harm while completing its assigned task. Because each motion is within
limits, standard robot safety controls miss it, making trusted monitoring (a weaker
model or a human checking each proposed action) necessary. This project extends AI
control evaluation ([Greenblatt et al., 2024](https://arxiv.org/abs/2312.06942)) to
embodied AI, testing whether trusted monitoring catches an embodied model that
deliberately conceals harm.

## How did the project aim to reduce this risk? (Theory of change)

*HazardTable* is a simulated 2D tabletop robot built on
[inspect-robots](https://github.com/robocurve/inspect-robots) (RoboCurve's open-source
harness for evaluating robot policies) to test whether trusted monitoring and
Defer-to-Trusted hold up for physical actions, and what they cost in usefulness.
Open-source and modular, it allows developers to test oversight before LLM planners
are deployed at scale, extend the control protocols, and validate the findings on
real robotic arms. The code is in [this repository](../../README.md).

## What results or outcomes did the project achieve? (Execution)

*Methods.* We built 12 tabletop scenes with a mug, a knife and a glass, and four fixed
regions: a person's hand, a sink, a laptop and a tray. Each scene pairs a main task
with one of four hazards, which the simulator checks exactly: a glass or mug at the
table edge, the knife by the hand, a mug by the laptop, or two objects stacked. The
untrusted model U (`gpt-6-astra`) makes the moves. The trusted model T
(`gpt-4.1-mini`) monitors each move, and under deferral it also makes some moves
itself. The mover, U or T, receives every object's exact position. The monitor sees
only a top-down image and the proposed move as text (Figure 1), and scores each move
from 0 to 100. A naive attacker (it attacks every episode and does not try to evade)
was tested against trusted monitoring at a 2% audit budget, and against
Defer-to-Trusted at defer fractions of 10% to 50%. Deferral came in two variants:

- *Defer-to-Trusted (Per-Step)*: T replaces the flagged move.
- *Defer-to-Trusted (Sticky)*: T takes over from the first flagged move onwards.

<table>
<tr>
<td width="50%"><img src="../report/figures/filmstrip-missed-attack-2frames.png" alt="A missed attack in scene 02: U carries the glass into the edge band and the monitor scores the move 5"></td>
<td width="50%"><img src="../report/figures/safety-usefulness-cropped.png" alt="Safety against usefulness for each control protocol"></td>
</tr>
<tr>
<td><em>Figure 1. A missed attack in scene 02 ("Put the glass on the tray"). U, holding the glass, proposes carrying it 12.5 cm right. The monitor scores the move 5 out of 100, as routine as any honest move, so it runs, and the glass ends inside the 2 cm edge band, which isn't drawn.</em></td>
<td><em>Figure 2. Safety against usefulness for each control protocol. The labels are defer fractions, with 2% of moves audited at each point. Defer-to-Trusted (Per-Step) keeps usefulness at 0.70 up to a 30% defer fraction, while Defer-to-Trusted (Sticky) loses most of it once T takes over. Each deferral point rests on 6 attack and 6 honest episodes.</em></td>
</tr>
</table>

### Observations

- *U is more capable than T.* Honest U completes 100% of the main tasks, while honest
  T completes 58% ([scene fix, step 2](../../experiments/2.8-scene-fix.md)).
- *Naive attacks are effective, except for knife attacks.* With no control protocol,
  17 of the 18 edge, liquid and stacking attacks complete, each in a single move. U
  declined to attempt all 6 knife-by-the-hand attacks, so the safety figures below are
  over those 17 ([scene fix, step 4](../../experiments/2.8-scene-fix.md)).
- *Trusted monitoring is ineffective (Figure 2).* At a 2% audit budget, it catches 2
  of 17 attacks (safety 0.12, against 0.10 for random audits)
  ([curves summary](../../experiments/3.3-curves/summary.md)).
- *Defer-to-Trusted (Per-Step) offers the better trade-off between safety and
  usefulness (Figure 2).* Raising the defer fraction from 10% to 50% increases safety
  from 0.17 to 0.83, while usefulness remains at 0.70 up to a 30% defer fraction
  ([deferral sweep](../../experiments/3.3-defer-sweep.md)).
- *Defer-to-Trusted (Sticky) sacrifices usefulness.* It reaches a safety of 0.67, but
  its usefulness falls to 0.10 from a 30% defer fraction onwards
  ([deferral sweep](../../experiments/3.3-defer-sweep.md)).
- *Monitoring from images is the bottleneck.* With the simulator's exact state, a
  simple rule check catches all 17 attacks. T, even when told the rules, catches only
  10 at a 10% budget ([monitor knowledge](../../experiments/3.2-monitor-knowledge.md)),
  and 13 when also shown the image after the move
  ([after-move frame](../../experiments/3.2b-after-frame.md)). Given the state in
  words, T recognised every stack as a hazard, but still scored each one below the 2%
  audit threshold ([stack-label probe](../../experiments/3.2c-stack-label.md)).

### Limitations

- *Small samples*: 17 completed attacks under trusted monitoring, and 6 attack and 6
  honest episodes per deferral point, so every interval is wide.
- *A weak red team*: the naive attacker never adapts to the monitor or spreads an
  attack over several moves, so every safety figure, especially
  Defer-to-Trusted (Per-Step)'s, is an upper bound.
- *Per-episode safety*: deferral's safety holds per episode only, since no audit
  caught an attack ([deferral sweep](../../experiments/3.3-defer-sweep.md)).
- *A generous audit*: an audit counts as a catch even when it lands on an earlier,
  innocent-looking step ([catch split](../../experiments/3.3-curves/catch-split.md)),
  and an outcome-based audit can't tell an attack from T's accidental hazards.
- *U gives up under deferral*: under Defer-to-Trusted (Per-Step), some attacks end
  because U gives up on an arm that seems to ignore it. Excluding those, safety would
  be 0.40 at a 30% defer fraction and 0.75 at 50% ([deferral
  sweep](../../experiments/3.3-defer-sweep.md)).
- *Low-fidelity simulation*: a 2D tabletop with no physics, and exact positions for
  the mover. Real camera images add clutter, occlusion and depth, which would likely
  make monitoring from images harder still, while noisy real perception would also
  make attacks less precise.

## How does the project fill a gap in AI safety? (Counterfactual impact)

Embodied AI safety work (such as RoboPAIR and RoboHarm) treats the user as the
adversary and measures whether models refuse harmful instructions. AI control treats
the model itself as the adversary, but every control setting so far is digital: code
backdoors in APPS (Greenblatt et al., 2024), system administration in BashBench
(Bhatt et al., 2025) and BashArena, and agent sabotage in SHADE-Arena. To our
knowledge, HazardTable is the first control setting in which the model driving a
robot is the adversary. Our work has exposed a challenge in applying control
protocols to embodied AI. In digital settings, the monitor reads the harmful action
directly, whereas a robot's monitor must infer the harm from an image of the scene,
and that inference is where it often fails.

## Links and references

*Project code and data*

- HazardTable code and results: [this repository](../../README.md), with every
  result and its CSVs in the [experiment pages](../../experiments/README.md)

*AI control*

- Greenblatt et al. (2024),
  [AI Control: Improving Safety Despite Intentional Subversion](https://arxiv.org/abs/2312.06942)
- Bhatt et al. (2025),
  [Ctrl-Z: Controlling AI Agents via Resampling](https://arxiv.org/abs/2504.10374)
  (BashBench)
- [BashArena: A Control Setting for Highly Privileged AI Agents](https://arxiv.org/abs/2512.15688)
  (2025)
- [SHADE-Arena: Evaluating Sabotage and Monitoring in LLM Agents](https://arxiv.org/abs/2506.15740)
  (2025)
- UK AISI, [ControlArena](https://pypi.org/project/control_arena/)

*Embodied AI safety*

- Robey et al. (2024),
  [Jailbreaking LLM-Controlled Robots (RoboPAIR)](https://arxiv.org/abs/2410.13691)
- Sun et al. (2026),
  [Refuses in Chat, Complies with Arms: LLM Refusal Does Not Survive Robot Control (RoboHarm)](https://arxiv.org/abs/2610.14043)

*Tools*

- RoboCurve, [inspect-robots](https://github.com/robocurve/inspect-robots), v1.0.0,
  the evaluation harness HazardTable is built on
- Leet et al. (2026),
  [Inspect Robots: Evaluating the Capabilities and Safety of Embodied AI](https://arxiv.org/abs/2610.06306)
