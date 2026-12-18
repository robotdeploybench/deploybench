"""Aggregate session summaries: the session is the unit of analysis (no best-of-N).

``aggregate_sessions`` dispatches on the task: every ``TaskSpec`` names an ``aggregator`` (``"module:callable"``,
usually ``aggregate_sessions`` of the task's ``metrics`` module) that knows which counts to pool and which rates to
bootstrap. The helpers here (:func:`pooled_rate`, :func:`session_rate`, :func:`single_task`) are what those
aggregators are built from.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from deploybench.metrics.rates import wilson_interval


def bootstrap_mean_ci(values: Sequence[float], n_boot: int = 10_000, alpha: float = 0.05, seed: int = 0) -> list[float]:
    """Percentile bootstrap interval of the mean, resampling whole sessions."""
    x = np.asarray([v for v in values if v is not None], dtype=float)
    if len(x) == 0:
        return [float("nan"), float("nan")]
    if len(x) == 1:
        return [float(x[0]), float(x[0])]
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    return [float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))]


def single_task(summaries: Sequence[dict[str, Any]]) -> str | None:
    """The task id shared by all ``summaries``; raises for no sessions or sessions of different tasks."""
    if not summaries:
        raise ValueError("no sessions")
    task_ids = {s.get("task_id") for s in summaries}
    if len(task_ids) != 1:
        raise ValueError(f"sessions from different tasks: {sorted(map(str, task_ids))}")
    if len({s.get("backend") for s in summaries}) != 1:
        raise ValueError("sessions from different physics backends")
    run_ids = [s["run_id"] for s in summaries if s.get("run_id")]
    if len(set(run_ids)) != len(run_ids):
        raise ValueError("duplicate run_id in sessions")
    return task_ids.pop()


def pooled_rate(successes: int, trials: int, method: str) -> dict[str, Any]:
    """A rate pooled over every session's trials, with a Wilson interval."""
    return {
        "value": successes / trials if trials else None,
        "ci95": list(wilson_interval(successes, trials)),
        "method": method,
    }


def session_rate(values: Sequence[float | None], *, mean_key: str = "mean") -> dict[str, Any]:
    """Mean of a per-session rate with a bootstrap interval that resamples sessions."""
    # Short sessions may end before the scored window opens (e.g. camshaft warm-up).
    present = [v for v in values if v is not None and np.isfinite(v)]
    return {
        mean_key: float(np.mean(present)) if present else None,
        "ci95": bootstrap_mean_ci(present) if present else [None, None],
        "method": "session bootstrap",
    }


def aggregate_sessions(summaries: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Combine verified sessions of one task with the aggregator its ``TaskSpec`` names."""
    from deploybench.core.registry import _resolve, spec

    task_id = single_task(summaries)
    try:
        task = spec(task_id) if task_id is not None else None
    except KeyError:
        task = None
    if task is None or not task.aggregator:
        raise ValueError(f"{task_id}: no aggregator registered (TaskSpec.aggregator)")
    return _resolve(task.aggregator)(summaries)
