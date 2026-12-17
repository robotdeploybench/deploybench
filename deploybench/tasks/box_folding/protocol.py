"""Frozen evaluation protocol of BoxFolding-v0 (part of the task version and its fingerprint).

Fixed before any result is produced (frozen instances): which seeds, how long each session runs, how latency is
charged, and how sessions are aggregated. The public seeds live here; a hidden seed set for verified leaderboard
entries is held by the maintainers and is never committed.
"""

from __future__ import annotations

PROTOCOL = {
    "id": "BoxFolding-v0/standard",
    "session_s": 300.0,  # simulated time per session: room for about four blanks at the clip's 20 s plus turnover and retries
    "public_seeds": list(range(10)),
    "hidden_seeds": "held by the maintainers (verified entries only)",
    "latency_mode": "paused_world",
    "validation_revision": "solid-flaps-retained-folds-v2",
    "unit_of_analysis": "session",  # every session counts; no best-of-N
    "aggregation": {
        "folded_per_min": "mean over sessions, 95 % bootstrap interval resampling sessions",
        "fold_rate": "pooled folded blanks over blanks that ended (folded or failed), Wilson 95 % interval",
        "time_to_fold_s": "median over the folded blanks of all sessions",
    },
    "deviations_allowed": "none for leaderboard entries; research runs must declare them in the manifest",
}

# Tool-assisted setup: a folding jig and a blank feeder on the bench. Same seeds, session length and judge; its
# results are reported on their own and never pooled with the bare bench (the default, without a level).
PROTOCOL["levels"] = {"jig": {"jig.enabled": True}}
