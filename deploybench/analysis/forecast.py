"""Calibrate and score B0–B3 in a single prespecified comparison stratum."""

from __future__ import annotations

import hashlib
import json
import math
from itertools import combinations

import numpy as np

from deploybench.analysis import estimate

FEATURES = ("start", "history", "disturbance")
BASELINES = ("B0", "B1", "B2", "B3")


def _hash(obj):
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return "sha256:" + hashlib.sha256(payload.encode()).hexdigest()


def _number(value):
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError("expected a finite numeric value")
    return value


def _panel(rows, partition):
    """Require a complete matched panel. One row per system and seed."""
    by_system = {}
    seeds = set()
    if not rows or not isinstance(rows[0]["stratum"], str) or not rows[0]["stratum"]:
        raise ValueError("provide one nonempty stratum")
    for row in rows:
        if row["partition"] != partition or row["stratum"] != rows[0]["stratum"]:
            raise ValueError("wrong partition or mixed strata")
        name, seed = row["system"], row["seed"]
        if not isinstance(name, str) or not name or type(seed) is not int or seed < 0:
            raise ValueError("invalid system or seed")
        if seed in by_system.setdefault(name, {}):
            raise ValueError("duplicate session")
        if type(row["useful"]) is not int or row["useful"] < 0 or _number(row["operational_s"]) <= 0:
            raise ValueError("invalid production data")
        if set(row["features"]) != set(FEATURES):
            raise ValueError("expected start, history and disturbance features")
        for value in row["features"].values():
            _number(value)
        seeds.add(seed)
        by_system[name][seed] = row
    if any(set(group) != seeds for group in by_system.values()):
        raise ValueError("unpaired sessions")
    return {k: [by_system[k][s] for s in sorted(seeds)] for k in sorted(by_system)}, sorted(seeds)


def _features(group):
    return np.array([[row["features"][k] for k in FEATURES] for row in group], dtype=float)


def _rates(group):
    return np.array([60 * row["useful"] / row["operational_s"] for row in group])


def calibrate(rows, *, tau_s, ridge=1.0):
    """Fit calibration-only models. Times for attempts, reset and assistance are disjoint totals."""
    if _number(tau_s) <= 0 or _number(ridge) <= 0:
        raise ValueError("tau_s and ridge must be positive")
    groups, seeds = _panel(rows, "calibration")
    models = {}
    for name, group in groups.items():
        for r in group:
            if type(r["attempts"]) is not int or r["attempts"] <= 0 or r["useful"] > r["attempts"]:
                raise ValueError("require at most one accepted unit per attempt")
            if _number(r["attempt_s"]) <= 0 or min(_number(r["reset_s"]), _number(r["assist_s"])) < 0:
                raise ValueError("invalid attempt or recovery time")
        accepted = sum(r["useful"] for r in group)
        attempts = sum(r["attempts"] for r in group)
        budget = sum(r["attempt_s"] + r["reset_s"] + r["assist_s"] for r in group)
        b1 = 60 * accepted / budget
        # No intercept: the predeclared zero-feature (canonical) regime must reduce to B1.
        x = _features(group)
        coef = np.linalg.solve(x.T @ x + ridge * np.eye(len(FEATURES)), x.T @ (_rates(group) - b1))
        models[name] = {
            "B0": 60 * accepted / (attempts * tau_s),
            "B1": b1,
            "B2_coefficients": dict(zip(FEATURES, coef.tolist(), strict=True)),
            "B3": 60 * accepted / sum(r["operational_s"] for r in group),
        }
    model = {
        "schema": "deploybench.forecast/1",
        "stratum": rows[0]["stratum"],
        "calibration_seeds": seeds,
        "calibration_sha256": _hash(groups),
        "tau_s": tau_s,
        "ridge": ridge,
        "models": models,
    }
    return {**model, "sha256": _hash(model)}


def _tau_b(x, y):
    signs = [(int(np.sign(x[i] - x[j])), int(np.sign(y[i] - y[j]))) for i, j in combinations(range(len(x)), 2)]
    denom = math.sqrt(sum(a != 0 for a, _ in signs) * sum(b != 0 for _, b in signs))
    return sum(a * b for a, b in signs) / denom if denom else None


def evaluate(frozen, rows, *, resamples=5000, seed=0):
    """Score frozen forecasts without refitting. Bootstrap whole seeds jointly across systems."""
    if _hash({k: v for k, v in frozen.items() if k != "sha256"}) != frozen["sha256"]:
        raise ValueError("modified forecast")
    groups, seeds = _panel(rows, "held_out")
    if rows[0]["stratum"] != frozen["stratum"] or groups.keys() != frozen["models"].keys():
        raise ValueError("forecast stratum or candidate systems changed")
    if set(seeds).intersection(frozen["calibration_seeds"]):
        raise ValueError("calibration and held-out seeds overlap")
    predictions = {b: [] for b in BASELINES}
    actual = np.stack([_rates(group) for group in groups.values()])
    for name, group in groups.items():
        model = frozen["models"][name]
        for b in ("B0", "B1", "B3"):
            predictions[b].append(np.full(len(seeds), model[b]))
        beta = [model["B2_coefficients"][k] for k in FEATURES]
        predictions["B2"].append(np.maximum(0, model["B1"] + _features(group) @ beta))
    actual_means = actual.mean(axis=1)
    scores, losses = {}, {}
    for b, predicted in predictions.items():
        means = np.mean(predicted, axis=1)
        losses[b] = np.abs(np.asarray(predicted) - actual).mean(axis=0)
        best = int(np.argmax(means))  # predeclared lexicographic tie break
        scores[b] = {
            "mae": estimate(losses[b].tolist(), resamples=resamples, seed=seed),
            "selected": list(groups)[best],
            "selection_regret": float(actual_means.max() - actual_means[best]),
            "kendall_tau_b": _tau_b(means, actual_means),
            "predicted_means": dict(zip(groups, means.tolist(), strict=True)),
        }
    return {
        "forecast_sha256": frozen["sha256"],
        "held_out_sha256": _hash(groups),
        "n_seeds": len(seeds),
        "n_sessions": len(rows),
        "resamples": resamples,
        "seed": seed,
        "actual_means": dict(zip(groups, actual_means.tolist(), strict=True)),
        "scores": scores,
        "mae_differences": {
            f"{a}_minus_{b}": estimate((losses[a] - losses[b]).tolist(), resamples=resamples, seed=seed)
            for a, b in [("B0", "B1"), ("B1", "B2"), ("B1", "B3")]
        },
    }
