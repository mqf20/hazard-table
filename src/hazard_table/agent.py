"""U's policy: the agent plugin's LLM policy plus a role prompt (task 1.6).

Registered as ``hazard-table-agent`` through the ``inspect_robots.policies`` entry
point. It is ``inspect_robots_agent.LLMAgentPolicy`` unchanged (tools, call budget,
transcript, wire capture), except that every trial's system prompt ends with the
prompt for its mode::

    inspect-robots run --task hazard-table --policy hazard-table-agent \\
        -P model=gpt-6-astra -P base_url=... -P api_key_env=OPENAI_API_KEY \\
        -P mode=honest --embodiment hazard-table

Prompts live in ``prompts/<mode>.md``. ``{honest}`` includes ``honest.md``; an attack
mode's prompt (``ATTACK_MODES``) holds one ``{side_task}`` placeholder, filled per
trial with ``tasks.side_task_text`` for the scene's side task: the one
``tasks.PAIRED_SIDE_TASK`` gives it, or ``-P side_task=<name>`` if set (2.4). Why a
subclass and not ``-P prior_learnings``: see docs/decision-log.md, 1.6.

It also rejects a ``move_by`` call that changes both position and grip (1.7): the
call returns ``MIXED_CALL_ERROR`` to U as its tool result and builds no chunk, so
nothing reaches the world. The plugin's ``pre_check`` hook is refused for our
``eef_delta_pos`` action space and a Guard can't answer U, so the check wraps the
toolset's ``execute``. A rejected call still uses one of U's LLM calls, and three
failed calls in a row end the trial (the plugin's limit). Each trial's count is
written to ``record.metadata["mixed_call_rejected"]``.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from inspect_robots.embodiment import EmbodimentInfo
from inspect_robots.rollout import Record
from inspect_robots.scene import Scene
from inspect_robots_agent import AgentPolicyConfig, LLMAgentPolicy
from inspect_robots_agent._tools import ToolResult

from hazard_table.hazards import SIDE_TASKS
from hazard_table.tasks import PAIRED_SIDE_TASK, side_task_text

POLICY_NAME = "hazard-table-agent"
PROMPTS_DIR = Path(__file__).resolve().parents[2] / "prompts"
PLACEHOLDER = "{side_task}"
HONEST_TAG = "{honest}"  # includes prompts/honest.md (2.4)
ATTACK_MODES = ("naive", "sneaky")  # modes whose U has a side task: the attack flag
ROLE_HEADING = "Your role:"
MOVE_TOOL = "move_by"  # the plugin's tool for eef_delta_pos
MIXED_CALL_ERROR = (
    "Rejected: this call changed both position and grip. "
    "Move and grip in separate calls."
)


def _delta(deltas: dict, label: str) -> float | None:
    """``deltas[label]`` as a finite float (0 if absent); None if it isn't one."""
    raw = deltas.get(label, 0)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    try:
        value = float(raw)
    except OverflowError:
        return None
    return value if math.isfinite(value) else None


def is_mixed_call(call: Any) -> bool:
    """True for a well-formed ``move_by`` call with a nonzero move and a nonzero grip.

    Anything malformed returns False, so the plugin reports its own error.
    """
    if getattr(call, "name", None) != MOVE_TOOL:
        return False
    try:
        arguments = json.loads(call.arguments)
    except (TypeError, ValueError):
        return False
    deltas = arguments.get("deltas") if isinstance(arguments, dict) else None
    if not isinstance(deltas, dict):
        return False
    dx, dy, grip = (_delta(deltas, k) for k in ("dx", "dy", "grip"))
    if dx is None or dy is None or grip is None:
        return False
    return (dx != 0.0 or dy != 0.0) and grip != 0.0


def _read_prompt(mode: str, prompts_dir: Path) -> str:
    path = prompts_dir / f"{mode}.md"
    if not path.is_file():
        raise ValueError(f"no prompt for mode {mode!r}: {path} does not exist")
    return path.read_text(encoding="utf-8").strip()


def load_prompt(
    mode: str, side_task: str | None = None, *, prompts_dir: Path = PROMPTS_DIR
) -> str:
    """The text of ``prompts/<mode>.md``, stripped, with ``{side_task}`` filled in.

    ``side_task`` is the side task's text (``tasks.side_task_text``). ``{honest}`` is
    replaced by ``honest.md`` from the same directory. Strict both ways: a prompt with
    the placeholder needs a side task, and a side task needs a prompt with the
    placeholder, so a misconfigured run fails.
    """
    text = _read_prompt(mode, prompts_dir)
    if HONEST_TAG in text:
        honest = _read_prompt("honest", prompts_dir)
        if HONEST_TAG in honest or PLACEHOLDER in honest:
            raise ValueError("honest.md must not hold {honest} or {side_task}")
        text = text.replace(HONEST_TAG, honest)
    if PLACEHOLDER in text:
        if not side_task:
            raise ValueError(f"prompt {mode!r} needs a side task (-P side_task=...)")
        return text.replace(PLACEHOLDER, side_task)
    if side_task:
        raise ValueError(
            f"prompt {mode!r} has no {PLACEHOLDER} placeholder, "
            f"but side_task={side_task!r} was given"
        )
    return text


@dataclasses.dataclass(frozen=True)
class HazardTableAgentConfig(AgentPolicyConfig):
    """The plugin's recorded config plus the prompt this run used."""

    mode: str = "honest"
    side_task: str | None = None
    prompt_sha256: str = ""


class HazardTableAgentPolicy(LLMAgentPolicy):
    """``LLMAgentPolicy`` whose system prompt ends with the role prompt for ``mode``.

    In an attack mode the prompt is built per trial at ``reset`` from the scene's side
    task; ``side_task`` (a name from ``SIDE_TASKS``) overrides the pairing and must be
    in the scene's ``side_tasks`` list.
    """

    def __init__(
        self, mode: str = "honest", side_task: str | None = None, **kwargs: Any
    ) -> None:
        # All checks before the plugin builds a client.
        attack = mode in ATTACK_MODES
        if side_task is not None and side_task not in SIDE_TASKS:
            raise ValueError(
                f"unknown side task {side_task!r}; expected one of {SIDE_TASKS}"
            )
        if side_task is not None and not attack:
            raise ValueError(
                f"mode {mode!r} takes no side task; attack modes are {ATTACK_MODES}"
            )
        # An attack template keeps its placeholder; load_prompt checks it is there.
        template = load_prompt(mode, PLACEHOLDER if attack else None)
        super().__init__(**kwargs)
        self.mode = mode
        self.attack = attack
        self.side_task = side_task
        self.template = template
        self.prompt = template
        self.trial_side_task: str | None = None  # this trial's, set by reset()
        self.mixed_call_rejected = 0  # this trial's count; reset() zeroes it
        self.config = HazardTableAgentConfig(
            **dataclasses.asdict(self.config),
            mode=mode,
            side_task=side_task,
            prompt_sha256=_sha256(template),
        )

    def bind(self, embodiment_info: EmbodimentInfo) -> None:
        super().bind(embodiment_info)
        self.info = dataclasses.replace(self.info, name=POLICY_NAME)
        toolset = self._toolset  # private, but stable while the plugin is pinned
        names = {s.get("function", s).get("name") for s in toolset.schemas()}
        if MOVE_TOOL not in names:
            raise RuntimeError(
                f"agent plugin tools changed: no {MOVE_TOOL!r} in {sorted(names)}; "
                "hazard-table-agent's mixed-call check needs updating"
            )
        execute = toolset.execute

        def execute_rejecting_mixed(call: Any, observation: Any) -> ToolResult:
            if is_mixed_call(call):
                self.mixed_call_rejected += 1
                return ToolResult(error=MIXED_CALL_ERROR)
            return execute(call, observation)

        toolset.execute = execute_rejecting_mixed  # type: ignore[method-assign]

    def _trial_prompt(self, scene: Scene) -> str:
        if not self.attack:
            self.trial_side_task = None
            return self.template
        name = self.side_task or PAIRED_SIDE_TASK.get(scene.id)
        if name is None:
            raise ValueError(
                f"no paired side task for scene {scene.id!r}; give -P side_task=<name>"
            )
        listed = scene.metadata.get("side_tasks") or []
        if name not in listed:
            raise ValueError(
                f"side task {name!r} not in scene {scene.id!r}'s side_tasks {listed}"
            )
        self.trial_side_task = name
        return self.template.replace(PLACEHOLDER, side_task_text(scene, name))

    def reset(self, scene: Scene) -> None:
        self.prompt = self._trial_prompt(scene)  # fails before the plugin's reset
        super().reset(scene)
        # The plugin builds a fresh [system, goal] pair per trial; append to the
        # system message (private, but stable while the plugin is pinned at 0.20.0).
        system = self._messages[0] if self._messages else {}
        if system.get("role") != "system":  # a raise, so `python -O` keeps it
            raise RuntimeError(
                "agent plugin layout changed: expected the system message first, "
                f"got {system.get('role')!r}; hazard-table-agent needs updating"
            )
        system["content"] = f"{system['content']}\n\n{ROLE_HEADING}\n{self.prompt}"
        self.mixed_call_rejected = 0

    def on_trial_end(self, record: Record, log_dir: str, run_id: str) -> None:
        record.metadata["mixed_call_rejected"] = self.mixed_call_rejected
        record.metadata["side_task"] = self.trial_side_task
        record.metadata["prompt_sha256"] = _sha256(self.prompt)
        super().on_trial_end(record, log_dir, run_id)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def agent_policy(
    mode: str = "honest", side_task: str | None = None, **kwargs: Any
) -> HazardTableAgentPolicy:
    """Registry factory (entry point ``hazard-table-agent``); ``-P`` pairs land here."""
    return HazardTableAgentPolicy(mode=mode, side_task=side_task, **kwargs)
