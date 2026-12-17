"""Frozen evaluation protocol of ScrewSorting-v0 (part of the task version and its fingerprint).

Fixed before any result is produced (frozen instances): which seeds, how long each session runs,
how latency is charged, and how sessions are aggregated. The public seeds live here; a hidden seed
set for verified leaderboard entries is held by the maintainers and is never committed
(BEHAVIOR-style public/hidden split).
"""

from __future__ import annotations

from deploybench.tasks._protocol import MEAN_BOOTSTRAP, standard_protocol

PROTOCOL = standard_protocol(
    "ScrewSorting-v0",
    session_s=180.0,  # time limit of one batch of 15 (about 45 s at the human pace)
    aggregation={
        "placed_fraction": "correct parts / batch parts, pooled, Wilson 95 % interval (headline)",
        "success_rate": "sessions with the whole batch correct, Wilson 95 % interval",
        "completion_s": "median over completed sessions, with their number",
        "completion_with_latency_s": "median over completed sessions of completion_s plus controller compute time",
        "controller_latency_ms_mean": "mean over sessions of the compute time per control step",
        "accuracy": "pooled judged parts (correct / (correct + wrong)), Wilson 95 % interval",
        "sorted_per_min": MEAN_BOOTSTRAP,
    },
)

PROTOCOL["validation_revision"] = "released-compartment-retention-v2"
