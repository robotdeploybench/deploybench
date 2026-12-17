"""Session metrics of CamshaftTending-v0, computed only from the event log (pure, no simulator).

Unit of analysis: the slat that crosses the judging line (one per line period). The line sets the
pace and never waits, so the headline numbers are rates against line time, not episode success:

- fill rate = slats judged ``loaded`` / slats judged, with a 95 % Wilson interval: the share of the
  line's pockets that left the robot's reach with a camshaft seated in them;
- loaded per minute of line time (useful camshafts put on the line), and the same rate relative to
  the line's rate (a ratio: 1.0 keeps up; it equals the fill rate over a whole session);
Pockets crossing the judging line before ``config.WARMUP_S`` are not scored: no controller can have laid a part
on them. Each line pace (``config.PACE_LEVELS``) is aggregated on its own.

- assists per hour: what a person would have to put right: camshafts spilled (lying where they should
  not, on the conveyor frame or in a rack bay), dropped on the floor, and mis-seated on a slat (a
  camshaft that reaches the judging line skewed, off its pockets, collar the wrong way or two in one
  pocket must be set right by hand before the next station).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from deploybench.metrics import rate_per_min, wilson_interval
from deploybench.metrics.aggregate import pooled_rate, session_rate, single_task
from deploybench.tasks._metrics_common import SessionLog
from deploybench.tasks.camshaft.config import WARMUP_S

METRICS_VERSION = "camshaft_tending.metrics/3"


def summarize(events: list[dict[str, Any]], steady_from_s: float = WARMUP_S) -> dict[str, Any]:
    log = SessionLog(events, steady_from_s)
    window = log.window
    count = log.count
    slots = log.of_type("slot")
    periods = {e["period_s"] for e in events if e.get("type") == "slot" and "period_s" in e}
    loaded = sum(e["result"] == "loaded" for e in slots)
    misseated = sum(e["result"] == "misseated" for e in slots)
    counts = {
        "slots_judged": len(slots),
        "loaded": loaded,
        "missed": sum(e["result"] == "missed" for e in slots),
        "misseated": misseated,
        "picked": count("picked"),
        "rack_refills": count("refill"),
        "refilled_parts": log.total("refill"),
        "spilled": count("spilled"),
        "dropped": count("dropped"),
    }
    lo, hi = wilson_interval(loaded, len(slots))
    lpm = rate_per_min(loaded, window)
    line = rate_per_min(len(slots), window)
    return {
        **log.header(METRICS_VERSION),
        "line_period_s": periods.pop() if len(periods) == 1 else None,
        "counts": counts,
        "metrics": {
            "fill_rate": {"value": loaded / len(slots) if slots else None, "ci95": [lo, hi], "method": "wilson"},
            "loaded_per_min": lpm,
            "line_slats_per_min": line,
            "throughput_vs_line": (lpm / line) if line else None,
            "assists_per_hour": log.per_hour(counts["spilled"] + counts["dropped"] + misseated),
        },
    }


def aggregate_sessions(summaries: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Pool the sessions of this task: fill rate pooled over judged slats, rates bootstrapped over sessions."""
    task_id = single_task(summaries)
    periods = {s.get("line_period_s") for s in summaries} - {None}
    if len(periods) > 1:
        raise ValueError(f"sessions of different line paces are reported separately, not pooled: {sorted(periods)} s")
    loaded = sum(s["counts"]["loaded"] for s in summaries)
    judged = sum(s["counts"]["slots_judged"] for s in summaries)
    return {
        "task_id": task_id,
        "line_period_s": periods.pop() if periods else None,
        "n_sessions": len(summaries),
        "slots_judged": judged,
        "loaded": loaded,
        "fill_rate": pooled_rate(loaded, judged, "pooled slats, Wilson"),
        "loaded_per_min": session_rate([s["metrics"]["loaded_per_min"] for s in summaries]),
        "assists_per_hour": session_rate([s["metrics"]["assists_per_hour"] for s in summaries]),
    }
