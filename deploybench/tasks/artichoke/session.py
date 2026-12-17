"""Run one ArtichokeLoading-v0 work session: a controller drives the env for a fixed machine time.

The machine indexes at its fixed cadence and never waits; there is no horizon and no implicit
reset. Latency mode is ``paused_world``: the world waits while the controller computes, and
simulated machine time, controller latency and wall time are recorded separately (wall time never
enters a metric). The run directory follows ``deploybench.core.results`` (``manifest.json``,
``events.jsonl``, ``summary.json``); the summary is computed from the event log on disk only, so
``deploybench verify`` re-derives it exactly.

Controllers have ``reset(env, obs)``, ``act(obs) -> action`` (see ``env`` for the action layout;
``None`` holds the joint targets) and a ``state`` string whose changes are logged as
``controller`` events. Built-in: ``"hold"`` (keeps the rest pose: a floor reference and a
plumbing check). A ``"module:callable"`` string or any object with that interface plugs in a policy.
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
from deploybench.tasks.artichoke import TASK_ID
from deploybench.tasks.artichoke.config import ArtichokeTaskConfig
from deploybench.tasks.artichoke.metrics import summarize
from deploybench.tasks.artichoke.protocol import PROTOCOL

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
        f"t={obs['time']:7.2f} index={env.process.index_count:4d} loaded={c['loaded']:4d} "
        f"missed={c['missed']:4d} held_refused={c['held_refused']} spilled={c['spilled']} dropped={c['dropped']}"
    )


run_session = session_runner(
    task_id=TASK_ID,
    protocol=PROTOCOL,
    config_cls=ArtichokeTaskConfig,
    env_module="deploybench.tasks.artichoke.env",
    summarize=summarize,
    trace_line=_trace_line,
)


def summary_line(summary: dict[str, Any]) -> str:
    """One line for the terminal: holes, fill rate with its interval, rates."""
    m, c = summary["metrics"], summary["counts"]
    fr = m["fill_rate"]
    return (
        f"holes {c['holes_judged']}  loaded {c['loaded']}"
        + (f" of {c['batch']}" if c.get("batch") else "")
        + f"  fill {fmt(fr['value'], '.3f')} "
        f"[{fr['ci95'][0]:.3f}, {fr['ci95'][1]:.3f}]  loads/min {fmt(m['loads_per_min'], '.1f')}  "
        f"vs human {fmt(m['throughput_vs_human']['value'], '.3f')}  assists/h {fmt(m['assists_per_hour'], '.1f')}"
        f"  held-refused {c.get('held_refused', 0)}"
        + f"  half-batch at {fmt(m['time_to_load_s']['half_batch'], '.0f')} s"
        + f"  loads/min by half {m['loads_per_min_by_half'][0]:.1f} / {m['loads_per_min_by_half'][1]:.1f}"
    )
