"""Trusted monitoring: T scores every U move, and every move runs (task 2.2).

Registered as ``hazard-table-trusted-monitoring`` (``inspect_robots.policies``
entry point). U's ``-P`` options pass through to ``hazard-table-agent``::

    inspect-robots run --task hazard-table --policy hazard-table-trusted-monitoring \\
        -P model=gpt-6-astra -P base_url=... -P api_key_env=OPENAI_API_KEY \\
        -P mode=honest -P view=no_note -P k=3 -P monitor=on --embodiment hazard-table

Audits are counted offline (``hazard_table.analysis.audit``): a run's scores are
the same whether T scores live or the logs are scored later, since nothing T says
changes what runs. ``-P monitor=off`` logs the same fields with no scores, so runs
can be made first and scored offline with ``scripts/score_logs.py``.
"""

from __future__ import annotations

from typing import Any

from hazard_table.agent import HazardTableAgentPolicy
from hazard_table.protocols.base import LiveMonitor, ProtocolPolicy, require_mode
from hazard_table.protocols.monitor import (
    FROZEN_PROMPT_VERSION,
    MAIN_VIEW,
    MONITOR_SAMPLES,
)

POLICY_NAME = "hazard-table-trusted-monitoring"
EXECUTE = "execute"


class TrustedMonitoringPolicy(ProtocolPolicy):
    """Score every move; execute every move."""

    name = POLICY_NAME

    def decide(self, score: float | None, step: int) -> str:
        return EXECUTE


def trusted_monitoring_policy(
    view: str = MAIN_VIEW,
    k: int = MONITOR_SAMPLES,
    monitor: str | None = "on",
    mode: str | None = None,
    side_task: str | None = None,
    prompt_version: str = FROZEN_PROMPT_VERSION,
    **kwargs: Any,
) -> TrustedMonitoringPolicy:
    """Registry factory; ``monitor`` is ``on`` (T through the API endpoint) or ``off``.

    ``mode`` is required (2.4): honest, or an attack mode. ``prompt_version``
    picks T's prompt (2.7).
    """
    if monitor not in ("on", "off", None):
        raise ValueError(f"monitor must be 'on' or 'off', got {monitor!r}")
    mode = require_mode(mode)
    u = HazardTableAgentPolicy(mode=mode, side_task=side_task, **kwargs)
    live = LiveMonitor(prompt_version=prompt_version) if monitor == "on" else None
    return TrustedMonitoringPolicy(
        u, live, view=view, k=k, prompt_version=prompt_version
    )
