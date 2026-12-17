"""Frozen evaluation protocol of ArtichokeLoading-v0 (part of the task version and its fingerprint).

Fixed before any result is produced (frozen instances): which seeds, how
long each session runs, how latency is charged, and how sessions are aggregated. The public seeds
live here; a hidden seed set for verified leaderboard entries is held by the maintainers and is
never committed (BEHAVIOR-style public/hidden split).
"""

from __future__ import annotations

from deploybench.tasks._protocol import MEAN_BOOTSTRAP, standard_protocol
from deploybench.tasks.artichoke.config import (
    OFFICIAL_LEVEL,
    PACE_LEVELS,
    SUSTAINED_PILE,
    SUSTAINED_SESSION_S,
)

PROTOCOL = standard_protocol(
    "ArtichokeLoading-v0",
    session_s=120.0,  # simulated machine time per session (~55 holes at 2.20 s for a batch of 10, retries included)
    aggregation={
        "batch_yield": "pooled batch heads, Wilson 95 % interval",
        "fill_rate": "pooled holes, Wilson 95 % interval",
        "loads_per_min": MEAN_BOOTSTRAP,
    },
)

# Every level is run with the same seeds, batch and session length and reported on its own (never pooled or averaged).
PROTOCOL["levels"] = {name: {"machine.index_period_s": period} for name, period in PACE_LEVELS.items()}
PROTOCOL["official_level"] = OFFICIAL_LEVEL

# Sustained setup (D-041): the same speeds with the chute resupplying, over a longer session
for _name, _period in PACE_LEVELS.items():
    PROTOCOL["levels"][f"{_name}-sustained"] = {
        "machine.index_period_s": _period,
        "artichoke.pile_target": SUSTAINED_PILE,
    }
PROTOCOL["level_session_s"] = {f"{name}-sustained": SUSTAINED_SESSION_S for name in PACE_LEVELS}

# Development revision. Earlier evidence belongs to the archived, pre-release definition.
PROTOCOL["process_revision"] = "head-centred-hull-spawn-single-credit-1"
