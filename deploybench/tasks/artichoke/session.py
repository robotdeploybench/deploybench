"""Session trace and terminal summary for artichoke."""

from __future__ import annotations

from typing import Any

from deploybench.tasks.artichoke import SPEC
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
        f"t={obs['time']:7.2f} index={env.process.index_count:4d} loaded={c['loaded']:4d} "
        f"missed={c['missed']:4d} held_refused={c['held_refused']} spilled={c['spilled']} dropped={c['dropped']}"
    )


run_session = session_runner(SPEC, _trace_line)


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
