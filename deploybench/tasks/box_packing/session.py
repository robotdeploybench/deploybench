"""Session trace and terminal summary for box_packing."""

from __future__ import annotations

from typing import Any

from deploybench.tasks.box_packing import SPEC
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
        f"t={obs['time']:7.2f} packed={c['packed'] - c['unpacked']:4d} carton={obs['carton_count']:2d}/"
        f"{env.cfg.carton.capacity} cartons={c['cartons']} rework={c['rework']} spilled={c['spilled']} "
        f"dropped={c['dropped']}"
    )


run_session = session_runner(SPEC, _trace_line)


def summary_line(summary: dict[str, Any]) -> str:
    """One line for the terminal: boxes packed, rate, yield and assists."""
    m, c = summary["metrics"], summary["counts"]
    y = m["packing_yield"]
    return (
        f"packed {c['packed']}  cartons {c['cartons_complete']}  boxes/min {fmt(m['boxes_per_min'], '.2f')}  "
        f"yield {fmt(y['value'], '.3f')} [{y['ci95'][0]:.3f}, {y['ci95'][1]:.3f}]  "
        f"vs human {fmt(m['throughput_vs_human']['value'], '.3f')}  assists/h {fmt(m['assists_per_hour'], '.1f')}"
    )
