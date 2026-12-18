"""Session trace and terminal summary for screw_sorting."""

from __future__ import annotations

from typing import Any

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
from deploybench.tasks.screw_sorting import SPEC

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
        f"t={obs['time']:7.2f} correct={c['correct']:3d} wrong={c['wrong']:3d} picked={c['picked']:3d} "
        f"dropped={c['dropped']:3d} removed={c['removed']:3d}"
    )


run_session = session_runner(SPEC, _trace_line)


def summary_line(summary: dict[str, Any]) -> str:
    """One line for the terminal: judged parts, accuracy with its interval, rates."""
    m, c = summary["metrics"], summary["counts"]
    acc = m["accuracy"]
    done = "-" if m["completion_s"] is None else f"{m['completion_s']:.0f} s"
    charged = fmt(m["completion_with_latency_s"], ".0f")
    return (
        f"placed {c['correct']}/{c['batch']}  done {done}  with latency {charged} s  "
        f"compute {fmt(m['controller_latency_ms_mean'], '.1f')} ms/step  dropped {c['dropped']}  left {c['left_over']}  "
        f"sorted {c['sorted_judged']}  correct {c['correct']}  accuracy {fmt(acc['value'], '.3f')} "
        f"[{acc['ci95'][0]:.3f}, {acc['ci95'][1]:.3f}]  sorted/min {fmt(m['sorted_per_min'], '.1f')}  "
        f"vs human {fmt(m['throughput_vs_human']['value'], '.3f')}  assists/h {fmt(m['assists_per_hour'], '.1f')}"
    )
