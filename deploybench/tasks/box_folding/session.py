"""Run one BoxFolding-v0 work session: a controller drives the env for a fixed time.

The station never waits and never hurries the robot; there is no horizon and no implicit reset. Latency mode is
``paused_world``: the world waits while the controller computes, and simulated time, controller latency and wall
time are recorded separately (wall time never enters a metric). The run directory follows
``deploybench.core.results`` (``manifest.json``, ``events.jsonl``, ``summary.json``); the summary is computed from
the event log on disk only, so ``deploybench verify`` re-derives it exactly.

Controllers have ``reset(env, obs)``, ``act(obs) -> action`` (see ``env`` for the action layout; ``None`` holds the
joint targets) and a ``state`` string whose changes are logged as ``controller`` events. Built-in: ``"hold"`` and
``"random"``; a ``"module:callable"`` string or any object with that interface plugs in a policy.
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
from deploybench.tasks.box_folding import TASK_ID
from deploybench.tasks.box_folding.config import BoxFoldingConfig
from deploybench.tasks.box_folding.metrics import summarize
from deploybench.tasks.box_folding.protocol import PROTOCOL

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
        f"t={obs['time']:7.2f} folded={c['folded']:3d} blanks={c['blanks']:3d} touches={c['touches']:3d} "
        f"progress={float(obs['box_progress']):.2f} dropped={c['dropped']} strayed={c['strayed']} timeout={c['timeout']}"
    )


run_session = session_runner(
    task_id=TASK_ID,
    protocol=PROTOCOL,
    config_cls=BoxFoldingConfig,
    env_module="deploybench.tasks.box_folding.env",
    summarize=summarize,
    trace_line=_trace_line,
)


def summary_line(summary: dict[str, Any]) -> str:
    """One line for the terminal: boxes folded, rate, fold rate and time to fold."""
    m, c = summary["metrics"], summary["counts"]
    r, t = m["fold_rate"], m["time_to_fold_s"]
    return (
        f"folded {c['folded']}  boxes/min {fmt(m['folded_per_min'], '.2f')}  "
        f"fold rate {fmt(r['value'], '.3f')} [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}] of {r['ended']}  "
        f"median time {fmt(t['median'], '.1f')} s  vs human {fmt(m['throughput_vs_human']['value'], '.3f')}"
    )
