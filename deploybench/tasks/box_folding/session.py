"""Session trace and terminal summary for box_folding."""

from __future__ import annotations

from typing import Any

from deploybench.tasks.box_folding import SPEC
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
        f"t={obs['time']:7.2f} folded={c['folded']:3d} blanks={c['blanks']:3d} touches={c['touches']:3d} "
        f"progress={float(obs['box_progress']):.2f} dropped={c['dropped']} strayed={c['strayed']} timeout={c['timeout']}"
    )


run_session = session_runner(SPEC, _trace_line)


def summary_line(summary: dict[str, Any]) -> str:
    """One line for the terminal: boxes folded, rate, fold rate and time to fold."""
    m, c = summary["metrics"], summary["counts"]
    r, t = m["fold_rate"], m["time_to_fold_s"]
    return (
        f"folded {c['folded']}  boxes/min {fmt(m['folded_per_min'], '.2f')}  "
        f"fold rate {fmt(r['value'], '.3f')} [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}] of {r['ended']}  "
        f"median time {fmt(t['median'], '.1f')} s  vs human {fmt(m['throughput_vs_human']['value'], '.3f')}"
    )
