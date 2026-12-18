"""The frozen evaluation protocol every task shares, with the few fields that differ as arguments.

A task's ``config.py`` calls :func:`standard_protocol`; the dict it returns is part of the task version and its
fingerprint (``deploybench.core.fingerprint``), so changing a default here changes every task's fingerprint.
"""

from __future__ import annotations

from typing import Any

PUBLIC_SEEDS = list(range(10))
HIDDEN_SEEDS = "held by the maintainers (verified entries only)"
DEVIATIONS = "none for leaderboard entries; research runs must declare them in the manifest"
MEAN_BOOTSTRAP = "mean over sessions, 95 % bootstrap interval resampling sessions"


def standard_protocol(task_id: str, session_s: float, aggregation: dict[str, str]) -> dict[str, Any]:
    """The ``<task_id>/standard`` protocol: ``session_s`` of simulated time per session, public seeds 0-9,
    paused-world latency, every session counted, ``assists_per_hour`` added to the task's ``aggregation``."""
    return {
        "id": f"{task_id}/standard",
        "session_s": session_s,
        "public_seeds": list(PUBLIC_SEEDS),
        "hidden_seeds": HIDDEN_SEEDS,
        "latency_mode": "paused_world",
        "unit_of_analysis": "session",  # every session counts; no best-of-N
        "aggregation": {**aggregation, "assists_per_hour": MEAN_BOOTSTRAP},
        "deviations_allowed": DEVIATIONS,
    }
