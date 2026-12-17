"""Run one CamshaftTending-v0 work session: a controller drives the env for a fixed line time.

The robot takes camshafts out of two racks and lays them on a slat conveyor that moves at its fixed
pace and never waits; there is no horizon and no implicit reset.
Latency mode is ``paused_world``: the world waits while the controller computes, and simulated
time, controller latency and wall time are recorded separately (wall time never enters a metric).
The run directory follows ``deploybench.core.results`` (``manifest.json``, ``events.jsonl``,
``summary.json``); the summary is computed from the event log on disk only, so ``deploybench
verify`` re-derives it exactly. Controllers are those of ``deploybench.tasks._runner``: ``"hold"``,
``"deploybench.tasks.camshaft.baselines:RandomController"`` or any ``module:callable``.
"""

from __future__ import annotations

from typing import Any

from deploybench.tasks._runner import (
    VIDEO_FPS,
    WALL_CLOCK_FIELDS,
    Controller,
    HoldController,
    controller_card,
    make_controller,
)
from deploybench.tasks._session import fmt, session_runner
from deploybench.tasks.camshaft import TASK_ID
from deploybench.tasks.camshaft.config import CamshaftTaskConfig
from deploybench.tasks.camshaft.metrics import summarize
from deploybench.tasks.camshaft.protocol import PROTOCOL

__all__ = [
    "VIDEO_FPS",
    "WALL_CLOCK_FIELDS",
    "Controller",
    "HoldController",
    "controller_card",
    "make_controller",
    "run_session",
    "summary_line",
]


def _trace_line(env: Any, obs: dict) -> str:
    c = env.process.counts
    return (
        f"t={obs['time']:7.2f} judged={env.process.judged:4d} loaded={c['loaded']:4d} missed={c['missed']:4d} "
        f"misseated={c['misseated']} picked={c['picked']:4d} refills={c['refills']} spilled={c['spilled']} "
        f"dropped={c['dropped']}"
    )


run_session = session_runner(
    task_id=TASK_ID,
    protocol=PROTOCOL,
    config_cls=CamshaftTaskConfig,
    env_module="deploybench.tasks.camshaft.env",
    summarize=summarize,
    trace_line=_trace_line,
)


def summary_line(summary: dict[str, Any]) -> str:
    """One line for the terminal: slats, fill rate with its interval, rates."""
    m, c = summary["metrics"], summary["counts"]
    fr = m["fill_rate"]
    return (
        f"slats {c['slots_judged']}  loaded {c['loaded']}  misseated {c['misseated']}  fill {fmt(fr['value'], '.3f')} "
        f"[{fr['ci95'][0]:.3f}, {fr['ci95'][1]:.3f}]  loaded/min {fmt(m['loaded_per_min'], '.2f')}  "
        f"vs line {fmt(m['throughput_vs_line'], '.3f')}  assists/h {fmt(m['assists_per_hour'], '.1f')}"
    )
