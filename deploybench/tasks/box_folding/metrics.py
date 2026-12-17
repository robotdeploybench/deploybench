"""Session metrics of BoxFolding-v0, computed only from the event log (pure, no simulator).

Unit of analysis: the blank. A blank ends when it is folded (and taken away), or when it fails: it fell on the floor,
strayed out of the work area, or was not folded within the timeout. Nothing paces the robot, and the three metrics are:

- fold rate = folded / blanks that ended, with a 95 % Wilson interval (a failed blank counts against it; a blank still
  on the bench when the session ends is not counted);
- boxes folded per minute of session time, also relative to the human reference rate at the same operator turnover;
- time to fold: seconds from the blank being put down to the ``folded`` event (mean, median, every value), and the
  median relative to the human reference.
"""

from __future__ import annotations

import statistics
from collections import Counter
from collections.abc import Sequence
from typing import Any

from deploybench.metrics import rate_per_min, wilson_interval
from deploybench.metrics.aggregate import pooled_rate, session_rate, single_task
from deploybench.tasks._metrics_common import SessionLog
from deploybench.tasks.box_folding.params import HUMAN_REFERENCE

METRICS_VERSION = "box_folding.metrics/3"
SUCCESS = ("folded", "closed")  # results of a blank_removed that count as a folded box


def summarize(events: list[dict[str, Any]], steady_from_s: float = 0.0) -> dict[str, Any]:
    log = SessionLog(events, steady_from_s)
    removed = Counter(e.get("result") for e in log.of_type("blank_removed"))
    # Only the latest unrevoked fold of each blank counts, including its time.
    retained: dict[int, dict] = {}
    for event in events:
        if event["type"] == "folded":
            retained[event["n"]] = event
        elif event["type"] == "fold_lost":
            retained.pop(event["n"], None)
    times = [float(e["after_s"]) for e in retained.values() if e["t"] >= steady_from_s]
    counts = {
        "blanks": log.count("blank_new"),
        "folded": len(times),
        "fold_lost": log.count("fold_lost"),
        "closed": sum(e["n"] in retained and retained[e["n"]]["t"] == e["t"] for e in log.of_type("closed")),
        "dropped": log.count("dropped"),
        "strayed": log.count("strayed"),
        "timeout": log.count("timeout"),
        "touches": log.count("touch"),
        "side_up": log.count("side_up"),
        "locked": log.count("locked"),
        "fold_started": log.count("fold_started"),
    }
    ended = sum(removed.values())
    ok = sum(v for k, v in removed.items() if k in SUCCESS)
    lo, hi = wilson_interval(ok, ended)
    fpm = rate_per_min(counts["folded"], log.window)
    ref = HUMAN_REFERENCE
    human_rate = 60.0 / (ref["fold_s"] + ref["turnover_s"])
    return {
        **log.header(METRICS_VERSION),
        "counts": counts,
        "metrics": {
            "folded_per_min": fpm,
            "fold_rate": {
                "value": ok / ended if ended else None,
                "ci95": [lo, hi],
                "method": "wilson",
                "successes": ok,
                "ended": ended,
            },
            "time_to_fold_s": {
                "mean": statistics.fmean(times) if times else None,
                "median": statistics.median(times) if times else None,
                "values": times,
                "vs_human": statistics.median(times) / ref["fold_s"] if times else None,
            },
            "throughput_vs_human": {
                "value": fpm / human_rate,
                "reference_folded_per_min": human_rate,
                "reference_fold_s": ref["fold_s"],
                "reference_range_s": list(ref["range_s"]),
                "reference_method": ref["method"],
            },
        },
    }


def aggregate_sessions(summaries: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Pool the sessions of this task: fold rate pooled over blanks, rates bootstrapped over sessions."""
    task_id = single_task(summaries)
    ok = sum(s["metrics"]["fold_rate"]["successes"] for s in summaries)
    ended = sum(s["metrics"]["fold_rate"]["ended"] for s in summaries)
    times = [t for s in summaries for t in s["metrics"]["time_to_fold_s"]["values"]]
    return {
        "task_id": task_id,
        "n_sessions": len(summaries),
        "folded": ok,
        "ended": ended,
        "fold_rate": pooled_rate(ok, ended, "pooled blanks, Wilson"),
        "time_to_fold_median_s": statistics.median(times) if times else None,
        "folded_per_min": session_rate([s["metrics"]["folded_per_min"] for s in summaries]),
    }
