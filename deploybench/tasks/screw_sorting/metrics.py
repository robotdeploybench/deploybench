"""Session metrics of ScrewSorting-v0, computed only from the event log (pure, no simulator).

One session is one closed batch. Parts are judged by where they end up: a ``sorted`` part that is
later ``removed`` does not count. Events after ``batch_done`` are ignored (the episode is over).

- placed fraction = parts finally in their own compartment / parts in the batch (the headline);
- success = the whole batch finally in the right compartments;
- completion time = time of ``batch_done`` (None: the time limit came first), with the world paused
  while the controller computes;
- completion time with latency = completion time + the outstanding charge at ``batch_done``
  (measured compute in paused runs, the configured charge in charged runs, zero in coupled runs);
- compute time per control step: the mean until ``batch_done``, or over the session without one;
- accuracy = correct / (correct + wrong), with a 95 % Wilson interval;
- sorted per minute = correct parts per minute until ``batch_done`` or the end of the session, and the
  same rate relative to the measured human reference;
- assists per hour: parts a human would have to fix: dropped or left in the wrong compartment;
- the median time between consecutive correct sorts, when there are at least two.
"""

from __future__ import annotations

import statistics
from collections.abc import Sequence
from typing import Any

from deploybench.metrics import rate_per_min, wilson_interval
from deploybench.metrics.aggregate import pooled_rate, session_rate, single_task
from deploybench.tasks._metrics_common import SessionLog
from deploybench.tasks.screw_sorting.params import HUMAN_REFERENCE

METRICS_VERSION = "screw_sorting.metrics/3"
CONTROL_HZ = 20  # control steps per second of session time (``env.CONTROL_DT``)


def summarize(events: list[dict[str, Any]]) -> dict[str, Any]:
    log = SessionLog(events, 0.0)  # a batch has no warm-up to discard
    batch = next((e["n"] for e in events if e["type"] == "batch"), None)
    if batch is None:
        raise ValueError("the event log has no batch event")
    done = next((e for e in events if e["type"] == "batch_done"), None)
    done_t = None if done is None else done["t"]
    compute_s = None if done is None else done.get("controller_s")  # absent: not run by the session runner
    end = next((e for e in events if e["type"] == "session_end"), {})
    until = float("inf") if done_t is None else done_t
    final: dict[int, dict[str, Any]] = {}  # screw -> its standing judgement
    picked = dropped = 0
    for e in events:
        if e["type"] in ("session_end", "controller") or e.get("t", 0.0) > until:
            continue
        if e["type"] == "sorted":
            final[e["screw"]] = e
        elif e["type"] == "removed":
            final.pop(e["screw"], None)
        elif e["type"] == "picked":
            picked += 1
        elif e["type"] == "dropped":
            dropped += 1
    correct = sorted((e for e in final.values() if e["result"] == "correct"), key=lambda e: e["t"])
    counts = {
        "batch": batch,
        "sorted_judged": len(final),
        "correct": len(correct),
        "wrong": len(final) - len(correct),
        "picked": picked,
        "dropped": dropped,
        "left_over": batch - len(final) - dropped,
        "correct_by_type": [sum(e["kind"] == k for e in correct) for k in range(3)],
    }
    window = log.window if done_t is None else done_t
    latency_ms = end.get("controller_latency_ms_mean")
    if compute_s is not None:  # idle steps after the batch would dilute the session's mean
        latency_ms = 1000.0 * compute_s / max(1, round(done_t * CONTROL_HZ))
    lo, hi = wilson_interval(counts["correct"], counts["sorted_judged"])
    spm = rate_per_min(counts["correct"], window)
    ref = HUMAN_REFERENCE["sorted_per_min"]
    gaps = [b["t"] - a["t"] for a, b in zip(correct, correct[1:], strict=False)]
    return {
        **log.header(METRICS_VERSION),
        "counts": counts,
        "metrics": {
            "placed_fraction": counts["correct"] / batch,
            "success": counts["correct"] == batch,
            "completion_s": done_t,
            "completion_with_latency_s": None if compute_s is None else done_t + done.get("additional_s", compute_s),
            "controller_latency_ms_mean": latency_ms,
            "accuracy": {
                "value": counts["correct"] / counts["sorted_judged"] if counts["sorted_judged"] else None,
                "ci95": [lo, hi],
                "method": "wilson",
            },
            "sorted_per_min": spm,
            "throughput_vs_human": {
                "value": spm / ref,
                "reference_sorted_per_min": ref,
                "reference_range": list(HUMAN_REFERENCE["range"]),
                "reference_method": HUMAN_REFERENCE["method"],
            },
            "assists_per_hour": 3600.0 * (counts["dropped"] + counts["wrong"]) / window,
            "median_cycle_s": statistics.median(gaps) if gaps else None,
        },
    }


def aggregate_sessions(summaries: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Pool the sessions of this task: parts pooled over batches, rates bootstrapped over sessions."""
    task_id = single_task(summaries)
    correct = sum(s["counts"]["correct"] for s in summaries)
    judged = sum(s["counts"]["sorted_judged"] for s in summaries)
    parts = sum(s["counts"]["batch"] for s in summaries)
    done = [s["metrics"]["completion_s"] for s in summaries if s["metrics"]["completion_s"] is not None]
    charged = [s["metrics"]["completion_with_latency_s"] for s in summaries]
    charged = [x for x in charged if x is not None]
    latency = [s["metrics"]["controller_latency_ms_mean"] for s in summaries]
    latency = [x for x in latency if x is not None]
    return {
        "task_id": task_id,
        "n_sessions": len(summaries),
        "placed_fraction": pooled_rate(correct, parts, "pooled parts, Wilson"),
        "success_rate": pooled_rate(
            sum(s["metrics"]["success"] for s in summaries), len(summaries), "sessions, Wilson"
        ),
        "completed_sessions": len(done),
        "completion_s_median": statistics.median(done) if done else None,
        "completion_with_latency_s_median": statistics.median(charged) if charged else None,
        "controller_latency_ms_mean": statistics.fmean(latency) if latency else None,
        "sorted_judged": judged,
        "correct": correct,
        "wrong": sum(s["counts"]["wrong"] for s in summaries),
        "accuracy": pooled_rate(correct, judged, "pooled parts, Wilson"),
        "sorted_per_min": session_rate([s["metrics"]["sorted_per_min"] for s in summaries]),
        "assists_per_hour": session_rate([s["metrics"]["assists_per_hour"] for s in summaries]),
    }
