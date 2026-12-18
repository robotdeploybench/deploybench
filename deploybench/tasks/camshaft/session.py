"""Session trace and terminal summary for camshaft."""

from __future__ import annotations

from typing import Any

from deploybench.tasks.camshaft import SPEC
from deploybench.tasks.common.runner import (
    VIDEO_FPS,
    WALL_CLOCK_FIELDS,
    Controller,
    HoldController,
    controller_card,
    fmt,
    make_controller,
    session_runner,
)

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


run_session = session_runner(SPEC, _trace_line)


def summary_line(summary: dict[str, Any]) -> str:
    """One line for the terminal: slats, fill rate with its interval, rates."""
    m, c = summary["metrics"], summary["counts"]
    fr = m["fill_rate"]
    return (
        f"slats {c['slots_judged']}  loaded {c['loaded']}  misseated {c['misseated']}  fill {fmt(fr['value'], '.3f')} "
        f"[{fr['ci95'][0]:.3f}, {fr['ci95'][1]:.3f}]  loaded/min {fmt(m['loaded_per_min'], '.2f')}  "
        f"vs line {fmt(m['throughput_vs_line'], '.3f')}  assists/h {fmt(m['assists_per_hour'], '.1f')}"
    )
