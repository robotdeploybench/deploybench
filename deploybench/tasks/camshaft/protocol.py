"""Frozen evaluation protocol of CamshaftTending-v0 (part of the task version and its fingerprint).

Fixed before any result is produced (frozen instances): which seeds, how long each session runs,
how latency is charged, and how sessions are aggregated. The public seeds live here; a hidden
seed set for verified leaderboard entries is held by the maintainers and is never committed.
"""

from __future__ import annotations

from deploybench.tasks._protocol import MEAN_BOOTSTRAP, standard_protocol
from deploybench.tasks.camshaft.config import OFFICIAL_LEVEL, PACE_LEVELS, WARMUP_S

PROTOCOL = standard_protocol(
    "CamshaftTending-v0",
    session_s=600.0,  # simulated line time per session (10 min; 60, 75 or 100 slats)
    aggregation={
        "fill_rate": "pooled slats, Wilson 95 % interval",
        "loaded_per_min": MEAN_BOOTSTRAP,
    },
)

# Every level is run with the same seeds and session length and reported on its own (never pooled or averaged).
PROTOCOL["levels"] = {name: {"line.period_s": period} for name, period in PACE_LEVELS.items()}
PROTOCOL["official_level"] = OFFICIAL_LEVEL
PROTOCOL["warmup_s"] = WARMUP_S

# Development revision. Earlier evidence belongs to the archived, pre-release definition.
PROTOCOL["process_revision"] = "shaft-clear-spawn-contacts-supported-single-credit-2"
