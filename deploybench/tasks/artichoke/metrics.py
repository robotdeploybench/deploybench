"""Session metrics of ArtichokeLoading-v0, computed only from the event log (pure, no simulator).

Unit of analysis: the hole that leaves the loading station (one per machine index). The machine
sets the pace, so the headline numbers are rates against machine time, not episode success:

Each plate speed (``config.PACE_LEVELS``) is aggregated on its own.

- time to load (closed batch): machine time of the first load, of the load that completes half the batch and of the
  one that completes it (None if never reached), and the mean time per load up to the last one;
- loads per minute in each half of the session (does the rate hold up?);
- batch yield = loaded holes / heads of the closed batch (event ``batch``; None when the chute resupplies);
- fill rate = loaded holes / holes judged, with a 95 % Wilson interval;
- loads per minute of machine time, and the same rate relative to the measured human reference
  (a rate ratio; the reference range is reported with it);
- assists per hour: artichokes a human would have to clear (spilled on the plate/deck or dropped
  on the floor);
- held-refused holes: holes the release gate refused because a head seated in them was still being touched (event key
  ``held``). They are counted as ``missed`` like any hole without an accepted head; ``held_refused`` and ``held_heads``
  only report how many of the misses were a held head, and change none of the other numbers.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from deploybench.metrics import rate_per_min, wilson_interval
from deploybench.metrics.aggregate import pooled_rate, session_rate, single_task
from deploybench.tasks._metrics_common import SessionLog
from deploybench.tasks.artichoke.params import HUMAN_REFERENCE

METRICS_VERSION = "artichoke_loading.metrics/4"


def _nth(times: list[float], n: int) -> float | None:
    return times[n - 1] if 0 < n <= len(times) else None


def _times(summaries: Sequence[dict[str, Any]], key: str) -> dict[str, Any]:
    """Mean over the sessions that got there, with how many did (a session that never did is not a time)."""
    got = [t for s in summaries if (t := s["metrics"]["time_to_load_s"][key]) is not None]
    return {"mean": sum(got) / len(got) if got else None, "sessions_reached": len(got)}


def summarize(events: list[dict[str, Any]], steady_from_s: float = 0.0) -> dict[str, Any]:
    log = SessionLog(events, steady_from_s)
    window = log.window
    holes = log.of_type("hole")
    loaded = sum(e["result"] == "loaded" for e in holes)
    batch = next((e["n"] for e in log.events if e.get("type") == "batch"), None)
    periods = {e["period_s"] for e in holes if "period_s" in e}
    counts = {
        "batch": batch,
        "holes_judged": len(holes),
        "loaded": loaded,
        "missed": sum(e["result"] == "missed" for e in holes),
        "wrong_orientation": sum(e["result"] == "wrong_orientation" for e in holes),
        "held_refused": sum(e["result"] == "missed" and bool(e.get("held")) for e in holes),
        "held_heads": sum(e.get("held", 0) for e in holes),
        "double": sum(e.get("n", 0) > 1 for e in holes),
        "loaded_upright": sum(e["result"] == "loaded" and bool(e.get("upright")) for e in holes),
        "spilled": log.count("spilled"),
        "dropped": log.count("dropped"),
        "supplied": log.count("supplied"),
    }
    lo, hi = wilson_interval(loaded, len(holes))
    times = [e["t"] for e in holes if e["result"] == "loaded"]
    half = window / 2.0
    split = steady_from_s + half
    by_half = [rate_per_min(sum(t < split for t in times), half), rate_per_min(sum(t >= split for t in times), half)]
    lpm = rate_per_min(loaded, window)
    ref = HUMAN_REFERENCE["loads_per_min"]
    return {
        **log.header(METRICS_VERSION),
        "index_period_s": periods.pop() if len(periods) == 1 else None,
        "setup": "batch" if batch else "sustained",
        "counts": counts,
        "metrics": {
            "batch_yield": loaded / batch if batch else None,
            "time_to_load_s": {
                "first": times[0] if times else None,
                "half_batch": _nth(times, (batch + 1) // 2) if batch else None,
                "full_batch": _nth(times, batch) if batch else None,
                "mean_per_load": times[-1] / len(times) if times else None,
            },
            "loads_per_min_by_half": by_half,
            "fill_rate": {"value": loaded / len(holes) if holes else None, "ci95": [lo, hi], "method": "wilson"},
            "loads_per_min": lpm,
            "machine_holes_per_min": rate_per_min(len(holes), window),
            "throughput_vs_human": {
                "value": lpm / ref,
                "reference_loads_per_min": ref,
                "reference_range": list(HUMAN_REFERENCE["range"]),
                "reference_method": HUMAN_REFERENCE["method"],
            },
            "assists_per_hour": log.per_hour(counts["spilled"] + counts["dropped"]),
            "upright_share": counts["loaded_upright"] / loaded if loaded else None,
        },
    }


def aggregate_sessions(summaries: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Pool the sessions of this task: fill rate pooled over holes, rates bootstrapped over sessions."""
    task_id = single_task(summaries)
    periods = {s.get("index_period_s") for s in summaries} - {None}
    if len(periods) > 1:
        raise ValueError(f"sessions of different plate speeds are reported separately, not pooled: {sorted(periods)} s")
    setups = {s.get("setup") for s in summaries} - {None}
    if len(setups) > 1:
        raise ValueError(f"closed-batch and sustained sessions are reported separately, not pooled: {sorted(setups)}")
    holes = sum(s["counts"]["holes_judged"] for s in summaries)
    loaded = sum(s["counts"]["loaded"] for s in summaries)
    batch = sum(s["counts"].get("batch") or 0 for s in summaries)
    return {
        "task_id": task_id,
        "index_period_s": periods.pop() if periods else None,
        "setup": setups.pop() if setups else None,
        "n_sessions": len(summaries),
        "time_to_load_s": {k: _times(summaries, k) for k in ("first", "half_batch", "full_batch", "mean_per_load")},
        "loads_per_min_by_half": [
            session_rate([s["metrics"]["loads_per_min_by_half"][i] for s in summaries]) for i in (0, 1)
        ],
        "holes_judged": holes,
        "loaded": loaded,
        "held_refused": sum(s["counts"].get("held_refused", 0) for s in summaries),
        "batch_yield": pooled_rate(loaded, batch, "pooled batch heads, Wilson") if batch else None,
        "fill_rate": pooled_rate(loaded, holes, "pooled holes, Wilson"),
        "loads_per_min": session_rate([s["metrics"]["loads_per_min"] for s in summaries]),
        "assists_per_hour": session_rate([s["metrics"]["assists_per_hour"] for s in summaries]),
    }
