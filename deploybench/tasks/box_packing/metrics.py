"""Session metrics of BoxPacking-v0, computed only from the event log (pure, no simulator).

The station is pull-driven, so the headline numbers are rates against session time:

- packed boxes = ``packed`` events minus ``unpacked`` events (a box knocked out of the carton again);
- boxes per minute, and the same rate relative to the human reference (a rate ratio; the reference
  range is reported with it, and its evidence is low);
- cartons completed (full: the batch of the episode is packed);
- packing yield = packed / (packed + reworked), with a 95 % Wilson interval: the share of boxes that
  went in right and stayed there, without a human having to take them out;
- assists per hour: reworked boxes (invalid at rest in the carton), spilled boxes (loose on the bench)
  and dropped boxes (on the floor), each cleared by a human.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from deploybench.metrics import rate_per_min, wilson_interval
from deploybench.metrics.aggregate import session_rate
from deploybench.tasks._metrics_common import SessionLog
from deploybench.tasks.box_packing.params import HUMAN_REFERENCE

METRICS_VERSION = "box_packing.metrics/1"


def summarize(events: list[dict[str, Any]], steady_from_s: float = 0.0) -> dict[str, Any]:
    log = SessionLog(events, steady_from_s)
    window = log.window

    count = log.count
    counts = {
        "packed_events": count("packed"),
        "unpacked": count("unpacked"),
        "cartons_complete": count("carton_complete"),
        "rework": count("rework"),
        "spilled": count("spilled"),
        "dropped": count("dropped"),
        "picked": count("picked"),
        "supplied": log.total("supplied"),
    }
    packed = counts["packed_events"] - counts["unpacked"]
    counts["packed"] = packed
    lo, hi = wilson_interval(max(packed, 0), max(packed, 0) + counts["rework"])
    bpm = rate_per_min(packed, window)
    ref = HUMAN_REFERENCE["boxes_per_min"]
    assists = counts["rework"] + counts["spilled"] + counts["dropped"]
    return {
        **log.header(METRICS_VERSION),
        "counts": counts,
        "metrics": {
            "boxes_per_min": bpm,
            "seconds_per_box": window / packed if packed > 0 else None,
            "packing_yield": {
                "value": packed / (packed + counts["rework"]) if packed + counts["rework"] > 0 else None,
                "ci95": [lo, hi],
                "method": "wilson",
            },
            "cartons_per_hour": log.per_hour(counts["cartons_complete"]),
            "throughput_vs_human": {
                "value": bpm / ref,
                "reference_boxes_per_min": ref,
                "reference_range": list(HUMAN_REFERENCE["range"]),
                "reference_method": HUMAN_REFERENCE["method"],
            },
            "assists_per_hour": log.per_hour(assists),
        },
    }


def aggregate_sessions(summaries: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Pool the sessions of this task: yield pooled over boxes, rates bootstrapped over sessions."""
    if not summaries:
        raise ValueError("no sessions")
    packed = sum(s["counts"]["packed"] for s in summaries)
    rework = sum(s["counts"]["rework"] for s in summaries)
    lo, hi = wilson_interval(max(packed, 0), max(packed, 0) + rework)
    return {
        "task_id": summaries[0].get("task_id"),
        "n_sessions": len(summaries),
        "packed": packed,
        "cartons_complete": sum(s["counts"]["cartons_complete"] for s in summaries),
        "packing_yield": {
            "value": packed / (packed + rework) if packed + rework else None,
            "ci95": [lo, hi],
            "method": "pooled boxes, Wilson",
        },
        "boxes_per_min": session_rate([s["metrics"]["boxes_per_min"] for s in summaries]),
        "assists_per_hour": session_rate([s["metrics"]["assists_per_hour"] for s in summaries]),
    }
