"""Frozen evaluation protocol of BoxPacking-v0 (part of the task version and its fingerprint).

Fixed before any result is produced (frozen instances): which seeds, how long each session runs,
how latency is charged, and how sessions are aggregated. The public seeds live here; a hidden seed
set for verified leaderboard entries is held by the maintainers and is never committed.
"""

from __future__ import annotations

from deploybench.tasks._protocol import MEAN_BOOTSTRAP, standard_protocol

PROTOCOL = standard_protocol(
    "BoxPacking-v0",
    session_s=600.0,  # simulated time per session (10 min)
    aggregation={
        "boxes_per_min": MEAN_BOOTSTRAP,
        "packing_yield": "pooled packed boxes over packed plus reworked, Wilson 95 % interval",
    },
)

PROTOCOL["validation_revision"] = "released-carton-retention-v2"
