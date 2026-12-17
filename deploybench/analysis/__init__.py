"""Whole-session inference shared by reports and forecasting."""

from statistics import fmean

from deploybench.metrics.aggregate import bootstrap_mean_ci


def estimate(values, *, resamples, seed):
    """Retain the denominator and suppress intervals from a single session."""
    if resamples < 1 or seed < 0:
        raise ValueError("positive resample count and nonnegative RNG seed required")
    if not values or None in values:
        return {"mean": None, "ci95": None}
    ci = bootstrap_mean_ci(values, n_boot=resamples, seed=seed) if len(values) > 1 else None
    return {"mean": fmean(values), "ci95": ci}
