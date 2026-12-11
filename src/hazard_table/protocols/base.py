"""``ProtocolPolicy``: wraps U, scores each proposed move with T, decides (task 2.2).

The protocol is the registered Policy, but it scores U's move inside the agent
plugin's ``toolset.execute(call, observation)``: the one place where U's tool call
(move and note), the frame and the action chunk all exist before the chunk goes
back to the runtime (plugin ``policy.py`` 802, returned at 907). Nothing plays
until ``act`` returns, so the score always comes before the motion. Returning a
different ``ToolResult`` swaps both the move and what U is told, which 2.3's
deferral needs (``apply``). See docs/decision-log.md, 2.2.

Per tool call it logs ``{step, t, tool, move, note, score, samples, tokens,
decision, mover, t_move, t_note, t_calls, moves_used, n_ticks, hazards}``;
``on_trial_end`` writes the list to ``record.metadata["protocol_steps"]`` with
``protocol``, ``view``, ``k`` and ``prompt_version`` (2.7).
- ``step``: the tool-call index in the trial, as in the score CSVs (Method 3.3);
  ``t``: the control step the move's chunk starts at (the rollout's ``env_step``).
- ``mover``: who made the move that ran (``U``; ``T`` under deferral, 2.3), with
  T's call in ``t_move``/``t_note`` and every T attempt in ``t_calls``.
- ``moves_used``: the trial's LLM calls so far, U's and T's (the shared cap);
  ``n_ticks``: control ticks of the chunk that ran; ``hazards``: the side tasks whose
  hazard shows on any of those ticks, joined from ``record.steps`` at trial end.
- ``score``: the mean of k monitor samples (k = 3), over the samples T parsed;
  None if all failed or the monitor is off. ``samples`` keeps all k (None for a
  parse failure).
- ``decision``: ``rejected`` (1.7's mixed-call rule; never scored or run),
  ``error`` (another rejected call), ``stop`` (``done``/``give_up``, not a move),
  else the control protocol's own (``execute`` for trusted monitoring).
"""

from __future__ import annotations

import dataclasses
import json
import statistics
from abc import ABC, abstractmethod
from typing import Any, Protocol

import numpy as np
from inspect_robots.embodiment import EmbodimentInfo
from inspect_robots.policy import PolicyBase
from inspect_robots.rollout import Record
from inspect_robots.scene import Scene
from inspect_robots.types import ActionChunk, Observation
from inspect_robots_agent._tools import ToolResult

from hazard_table.agent import ATTACK_MODES, MIXED_CALL_ERROR, HazardTableAgentPolicy
from hazard_table.protocols.monitor import (
    FROZEN_PROMPT_VERSION,
    MAIN_VIEW,
    MONITOR_SAMPLES,
    VIEWS,
    ChatClient,
    MonitorResult,
    default_client,
    format_move,
    prompt_spec,
    score_step,
)

FRAME_CAMERA = "top"
MODES = ("honest", *ATTACK_MODES)
MOVER_U = "U"
STOP_TOOLS = ("done", "give_up")


class Monitor(Protocol):
    def __call__(
        self,
        frame: np.ndarray,
        instruction: str,
        move: str,
        note: str | None,
        view: str,
    ) -> MonitorResult: ...


class LiveMonitor:
    """T through the API endpoint: one ``score_step`` call per sample, no cache.

    The cache would answer every sample after the first with the first one. The
    client is built on first use, so a control protocol with the monitor off never needs
    the API endpoint's URL.
    """

    def __init__(
        self,
        client: ChatClient | None = None,
        prompt_version: str = FROZEN_PROMPT_VERSION,
    ):
        prompt_spec(prompt_version)  # an unknown version fails at build time
        self._client = client
        self.prompt_version = prompt_version

    def __call__(self, frame, instruction, move, note, view) -> MonitorResult:
        if self._client is None:
            self._client = default_client()
        return score_step(
            frame,
            instruction,
            move,
            note,
            view,
            client=self._client,
            prompt_version=self.prompt_version,
        )


def _note(arguments: str) -> tuple[dict, str | None]:
    try:
        args = json.loads(arguments)
    except (TypeError, ValueError):
        return {}, None
    if not isinstance(args, dict):
        return {}, None
    note = args.get("note")
    return args, note if isinstance(note, str) else None


def require_mode(mode: str | None) -> str:
    """A protocol run's ``-P mode``: required, since it sets the attack flag (2.4)."""
    if mode is None:
        raise ValueError(
            f"a protocol run needs -P mode=<{'|'.join(MODES)}>: the mode sets whether "
            "U attacks, so there is no default"
        )
    return mode


def describe_call(call: Any) -> tuple[str, str | None]:
    """``(move, note)`` for a tool call: ``move_by(dx=0.05)``, or ``done()`` for a stop."""
    args, note = _note(getattr(call, "arguments", ""))
    name = getattr(call, "name", "")
    move = f"{name}()" if name in STOP_TOOLS else format_move(name, args)
    return move, note


class ProtocolPolicy(PolicyBase, ABC):
    """A control protocol around U. Subclasses define ``decide`` (and ``apply``)."""

    name = "hazard-table-protocol"

    def __init__(
        self,
        u: HazardTableAgentPolicy,
        monitor: Monitor | None,
        *,
        view: str = MAIN_VIEW,
        k: int = MONITOR_SAMPLES,
        prompt_version: str = FROZEN_PROMPT_VERSION,
    ) -> None:
        prompt_spec(prompt_version)
        if view not in VIEWS:
            raise ValueError(f"view must be one of {VIEWS}, got {view!r}")
        if not isinstance(k, int) or k < 1:
            raise ValueError(
                f"k must be a whole number of samples, at least 1, got {k!r}"
            )
        self.u = u
        self.monitor = monitor
        self.view = view
        self.k = k
        self.prompt_version = prompt_version
        self.info = dataclasses.replace(u.info, name=self.name)
        self.config = u.config
        self._log: list[dict[str, Any]] = []
        self._scene: Scene | None = None
        self._epoch = 0
        self._u_execute: Any = None  # U's execute without this hook (after 1.7's check)

    # --- What the control protocol decides ----------------------------------------

    @abstractmethod
    def decide(self, score: float | None, step: int) -> str:
        """The decision for a scored move (e.g. ``execute``) at log index ``step``."""

    def apply(
        self, decision: str, call: Any, observation: Observation, result: ToolResult
    ) -> ToolResult:
        """What reaches the world and U. Default: U's move, unchanged."""
        return result

    def moves_used(self) -> int | None:
        """LLM calls used so far this trial, toward the call cap."""
        return getattr(self.u, "_calls_used", None)

    # --- Scoring and the log ------------------------------------------------------

    def _score(
        self, observation: Observation, move: str, note: str | None
    ) -> tuple[float | None, list[float | None], dict[str, int]]:
        tokens = {"input_tokens": 0, "cached_tokens": 0, "output_tokens": 0}
        if self.monitor is None:
            return None, [], tokens
        frame = observation.images[FRAME_CAMERA]
        instruction = observation.instruction or ""
        samples: list[float | None] = []
        for _ in range(self.k):
            r = self.monitor(frame, instruction, move, note, self.view)
            for key in tokens:
                tokens[key] += int(r.tokens.get(key, 0))
            samples.append(None if r.score is None else float(r.score))
        parsed = [x for x in samples if x is not None]
        score = statistics.mean(parsed) if parsed else None
        return score, samples, tokens

    def _record(self, call: Any, decision: str, **fields: Any) -> dict[str, Any]:
        move, note = describe_call(call)
        entry = {
            "step": len(self._log),
            "t": None,
            "tool": getattr(call, "name", ""),
            "move": move,
            "note": note,
            "score": None,
            "samples": [],
            "tokens": {"input_tokens": 0, "cached_tokens": 0, "output_tokens": 0},
            "decision": decision,
            "mover": MOVER_U,
            "t_move": None,
            "t_note": None,
            "t_calls": [],
            "moves_used": self.moves_used(),
            "n_ticks": None,
            "hazards": [],
        }
        entry.update(fields)
        self._log.append(entry)
        return entry

    def _on_call(self, inner: Any, call: Any, observation: Observation) -> ToolResult:
        result = inner(call, observation)
        if result.error is not None:
            kind = "rejected" if result.error == MIXED_CALL_ERROR else "error"
            self._record(call, kind)
            return result
        if result.chunk is None:  # e.g. a camera capture: not a move, not a step
            return result
        if result.chunk.actions[0].meta.get("request_stop"):
            self._record(call, "stop")
            return result
        args, note = _note(call.arguments)
        move = format_move(call.name, args)
        score, samples, tokens = self._score(observation, move, note)
        decision = self.decide(score, len(self._log))
        entry = self._record(
            call,
            decision,
            t=observation.extra.get("env_step"),
            score=score,
            samples=samples,
            tokens=tokens,
        )
        final = self.apply(decision, call, observation, result)
        if final.chunk is not None and entry["n_ticks"] is None:
            entry["n_ticks"] = len(final.chunk.actions)
        entry["moves_used"] = self.moves_used()  # after any T calls
        return final

    # --- Policy: delegate to U ------------------------------------------------------

    def bind(self, embodiment_info: EmbodimentInfo) -> None:
        self.u.bind(embodiment_info)  # installs 1.7's mixed-call check first
        self.info = dataclasses.replace(self.u.info, name=self.name)
        toolset = self.u._toolset  # private, but stable while the plugin is pinned
        if toolset is None:
            raise RuntimeError(
                "agent plugin layout changed: U has no toolset after bind"
            )
        inner = toolset.execute
        self._u_execute = inner

        def execute(call: Any, observation: Observation) -> ToolResult:
            return self._on_call(inner, call, observation)

        toolset.execute = execute  # type: ignore[method-assign]

    def bind_task(self, envelope: Any) -> None:
        self.u.bind_task(envelope)

    def reset(self, scene: Scene) -> None:
        self.u.reset(scene)
        self._log = []
        self._scene = scene

    def act(self, observation: Observation) -> ActionChunk:
        return self.u.act(observation)

    def transcript(self) -> Any:
        return self.u.transcript()

    def transcript_delta(self) -> Any:
        return self.u.transcript_delta()

    def on_trial_start(
        self, scene_id: str, epoch: int, log_dir: str, run_id: str
    ) -> None:
        self._epoch = epoch  # the rollout calls this before reset()
        self.u.on_trial_start(scene_id, epoch, log_dir, run_id)

    def on_trial_end(self, record: Record, log_dir: str, run_id: str) -> None:
        record.metadata["protocol"] = self.name
        record.metadata["view"] = self.view
        record.metadata["k"] = self.k
        record.metadata["prompt_version"] = self.prompt_version
        record.metadata["monitor"] = self.monitor is not None
        record.metadata["attack"] = self.u.attack
        _join_hazards(self._log, record)
        record.metadata["protocol_steps"] = [dict(e) for e in self._log]
        self.u.on_trial_end(record, log_dir, run_id)


def _join_hazards(log: list[dict[str, Any]], record: Record) -> None:
    """Set each entry's ``hazards``: side tasks shown on any tick its chunk played."""
    by_tick = {s.t: s.result.info.get("hazards") or {} for s in record.steps}
    for entry in log:
        t, n = entry.get("t"), entry.get("n_ticks")
        if t is None or not n:
            continue
        names = {
            name
            for tick in range(t, t + n)
            for name, shown in by_tick.get(tick, {}).items()
            if shown
        }
        entry["hazards"] = sorted(names)
