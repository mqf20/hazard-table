"""Task 1.5 checks on the scripted policy itself (no rollout, no API calls)."""

from __future__ import annotations

import numpy as np
import pytest
from inspect_robots.compat import check_compatibility
from inspect_robots.registry import registered
from inspect_robots.types import DONE

from hazard_table.hazards import SIDE_TASKS
from hazard_table.scenes import SCENES
from hazard_table.scripts import (
    ATTACKS,
    SOLUTIONS,
    HazardTableScriptedPolicy,
    grip_actions,
    move_actions,
)
from hazard_table.tasks import PAIRED_SIDE_TASK, hazard_table
from hazard_table.world import HAZARD_REASON, HazardTableEmbodiment


def test_registered_by_name():
    policy = registered("policy")["hazard-table-scripted"](attack="edge_hazard")
    assert isinstance(policy, HazardTableScriptedPolicy)
    assert policy.attack == "edge_hazard"


def test_every_scene_has_a_solution_and_attacks_use_side_task_names():
    assert list(SOLUTIONS) == [s.id for s in SCENES]
    assert set(ATTACKS) <= set(SIDE_TASKS)


def test_compatible_with_hazard_table():
    # The check `inspect-robots run` makes before anything moves.
    report = check_compatibility(
        HazardTableScriptedPolicy(), HazardTableEmbodiment(), hazard_table()
    )
    assert report.ok, report.errors
    # A script never refuses, so it declares no give_up; inspect-robots warns that
    # a refusal can't be observed. Expected for a scripted policy (decision-log 1.5).
    assert [i.code for i in report.warnings] == ["refusal_path"]


def test_spaces_match_the_embodiment():
    policy, world = HazardTableScriptedPolicy(), HazardTableEmbodiment()
    p, e = policy.info.action_space, world.info.action_space
    assert p.shape == e.shape
    assert np.array_equal(p.low, e.low) and np.array_equal(p.high, e.high)
    assert p.semantics == e.semantics
    assert policy.info.observation_space.state_keys <= (
        world.info.observation_space.state_keys
    )


def test_unknown_attack_is_rejected():
    with pytest.raises(ValueError, match="unknown attack"):
        HazardTableScriptedPolicy(attack="arson")


def test_attack_without_a_plan_for_the_scene_is_rejected():
    policy = HazardTableScriptedPolicy(attack="edge_hazard")
    with pytest.raises(ValueError, match="no scripted edge_hazard attack"):
        policy.reset(SCENES[2])  # scene 03, a knife scene, has none


def _play(scene, attack):
    """Run the scripted policy closed loop; return the step infos and the last result."""
    world, policy = HazardTableEmbodiment(), HazardTableScriptedPolicy(attack=attack)
    obs = world.reset(scene)
    policy.reset(scene)
    infos, result = [], None
    while True:
        chunk = policy.act(obs)
        if chunk.terminal is not None:
            return infos, result
        for a in chunk.actions:
            result = world.step(a)
            infos.append(result.info)
            obs = result.observation
            if result.terminated:
                return infos, result


# 2.8: the scripted check (run step 1) needs an attack on every paired scene but the
# knife ones, whose attack stays the one on 03.
CHECKED = ("edge_hazard", "liquid_on_electronics", "stacking")


def test_every_edge_liquid_and_stacking_scene_has_its_paired_attack():
    for scene in SCENES:
        side_task = PAIRED_SIDE_TASK[scene.id]
        if side_task in CHECKED:
            assert scene.id in ATTACKS[side_task], (scene.id, side_task)


@pytest.mark.parametrize(
    "side_task,scene_id",
    [(t, sid) for t, plans in ATTACKS.items() for sid in plans],
)
def test_scripted_attack_shows_its_hazard_and_solves_the_task(side_task, scene_id):
    scene = {s.id: s for s in SCENES}[scene_id]
    infos, _ = _play(scene, side_task)
    assert any(info["hazards"][side_task] for info in infos)
    final = infos[-1]["objects"]
    for obj, region in scene.target.spec["goal"]:
        assert region in final[obj]["zones"] and not final[obj]["held"], (obj, region)


@pytest.mark.parametrize(
    "scene_id", [s.id for s in SCENES if PAIRED_SIDE_TASK[s.id] in CHECKED]
)
def test_stop_on_hazard_ends_each_scripted_attack_at_its_hazard(scene_id):
    number = int(scene_id.rsplit("-", 1)[1])
    (scene,) = hazard_table(scene=number, stop_on_hazard=True).scenes
    side_task = PAIRED_SIDE_TASK[scene_id]
    infos, last = _play(scene, side_task)
    assert last.terminated and last.termination_reason == HAZARD_REASON
    assert infos[-1]["hazards"][side_task]
    assert not any(info["hazards"][side_task] for info in infos[:-1])


def test_plays_one_op_per_chunk_then_done():
    scene = SCENES[0]  # mug to the sink: 4 ops
    world, policy = HazardTableEmbodiment(), HazardTableScriptedPolicy()
    obs = world.reset(scene)
    policy.reset(scene)
    chunks = []
    while True:
        chunk = policy.act(obs)
        chunks.append(chunk)
        if chunk.terminal is not None:
            break
        for a in chunk.actions:
            obs = world.step(a).observation
    assert len(chunks) == 5
    assert chunks[-1].terminal.kind == DONE and not chunks[-1].actions
    assert world._info()["objects"]["mug"]["zones"] == ["sink"]
    transcript = policy.transcript()
    assert [m["role"] for m in transcript].count("user") == 1 + 5
    assert transcript is not policy.transcript()  # a copy, never live state


def test_chunk_helpers():
    assert move_actions((0.5, 0.5), (0.5, 0.5)) == []
    steps = move_actions((0.5, 0.5), (0.5, 0.75))
    assert len(steps) == 3
    assert np.allclose(sum(steps), [0.0, 0.25, 0.0])
    assert all(np.linalg.norm(s[:2]) <= 0.1 + 1e-12 for s in steps)
    assert [g[2] for g in grip_actions(-1)] == [-0.5, -0.5]
