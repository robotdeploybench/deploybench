"""Proportions and rates with honest uncertainty."""

from __future__ import annotations

import math


def wilson_interval(successes: int, trials: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (default 95 %). (0, 1) when trials == 0."""
    if trials <= 0:
        return (0.0, 1.0)
    if not 0 <= successes <= trials:
        raise ValueError("need 0 <= successes <= trials")
    p = successes / trials
    den = 1.0 + z * z / trials
    centre = (p + z * z / (2 * trials)) / den
    half = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / den
    lo = 0.0 if successes == 0 else max(0.0, centre - half)  # exact endpoints (avoid 0.9999999)
    hi = 1.0 if successes == trials else min(1.0, centre + half)
    return (lo, hi)


def rate_per_min(count: int, seconds: float) -> float:
    return 60.0 * count / seconds if seconds > 0 else float("nan")
