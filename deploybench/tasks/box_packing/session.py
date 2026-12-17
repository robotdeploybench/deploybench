"""Run one BoxPacking-v0 work session: a controller drives the env until the batch is packed.

The station never waits and never hurries the robot; the session ends when the task is done or at the time limit, with no implicit reset.
Latency mode is ``paused_world``: the world waits while the controller computes, and simulated
time, controller latency and wall time are recorded separately (wall time never enters a metric).
The run directory follows ``deploybench.core.results`` (``manifest.json``, ``events.jsonl``,
``summary.json``); the summary is computed from the event log on disk only, so ``deploybench
verify`` re-derives it exactly.

Controllers have ``reset(env, obs)``, ``act(obs) -> action`` (see ``env`` for the action layout;
``None`` holds the joint targets) and a ``state`` string whose changes are logged as ``controller``
events. Built-in: ``"hold"`` (keeps the rest pose), and ``controllers:make_random`` (seeded random
TCP targets) as a stress test of the runner. A ``"module:callable"`` string or any object with that
interface plugs in a policy.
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
from deploybench.tasks.box_packing import TASK_ID
from deploybench.tasks.box_packing.config import BoxPackingTaskConfig
from deploybench.tasks.box_packing.metrics import summarize
from deploybench.tasks.box_packing.protocol import PROTOCOL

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
        f"t={obs['time']:7.2f} packed={c['packed'] - c['unpacked']:4d} carton={obs['carton_count']:2d}/"
        f"{env.cfg.carton.capacity} cartons={c['cartons']} rework={c['rework']} spilled={c['spilled']} "
        f"dropped={c['dropped']}"
    )


run_session = session_runner(
    task_id=TASK_ID,
    protocol=PROTOCOL,
    config_cls=BoxPackingTaskConfig,
    env_module="deploybench.tasks.box_packing.env",
    summarize=summarize,
    trace_line=_trace_line,
)


def summary_line(summary: dict[str, Any]) -> str:
    """One line for the terminal: boxes packed, rate, yield and assists."""
    m, c = summary["metrics"], summary["counts"]
    y = m["packing_yield"]
    return (
        f"packed {c['packed']}  cartons {c['cartons_complete']}  boxes/min {fmt(m['boxes_per_min'], '.2f')}  "
        f"yield {fmt(y['value'], '.3f')} [{y['ci95'][0]:.3f}, {y['ci95'][1]:.3f}]  "
        f"vs human {fmt(m['throughput_vs_human']['value'], '.3f')}  assists/h {fmt(m['assists_per_hour'], '.1f')}"
    )
