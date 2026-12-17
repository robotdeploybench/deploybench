"""Synthetic arithmetic and data hygiene checks only."""

import json

import pytest

from deploybench.analysis.forecast import calibrate, evaluate


def _rows(calibration=True):
    # A succeeds more often but each attempt costs twice as much.
    rows = []
    for system, useful, elapsed in [("a", 8, 120), ("b", 6, 60)]:
        for seed in (0, 1):
            row = {
                "stratum": "synthetic/one",
                "partition": "calibration" if calibration else "held_out",
                "seed": seed if calibration else seed + 2,
                "system": system,
                "useful": useful,
                "operational_s": elapsed,
                "features": {"start": 0, "history": 0, "disturbance": 0},
            }
            if calibration:
                row.update(attempts=10, attempt_s=elapsed - 20, reset_s=15, assist_s=5)
            rows.append(row)
    return rows


def test_canonical_resets_and_selection_regret():
    frozen = calibrate(_rows(), tau_s=6)
    assert frozen == calibrate(_rows()[::-1], tau_s=6)
    assert frozen["models"]["a"]["B0"] == 8
    assert frozen["models"]["a"]["B1"] == 4
    assert frozen["models"]["b"]["B1"] == 6
    result = evaluate(json.loads(json.dumps(frozen)), _rows(False))
    assert result["n_sessions"] == 4 and result["n_seeds"] == 2
    assert result == evaluate(frozen, _rows(False)[::-1])
    b0 = result["scores"]["B0"]
    assert b0["mae"] == {"mean": 2, "ci95": [2, 2]}
    assert b0["selected"] == "a"
    assert b0["selection_regret"] == 2
    assert b0["kendall_tau_b"] == -1
    assert result["mae_differences"]["B0_minus_B1"] == b0["mae"]
    for b in ("B1", "B2", "B3"):
        assert result["scores"][b]["mae"]["mean"] == 0
        assert result["scores"][b]["selection_regret"] == 0
        assert result["scores"][b]["kendall_tau_b"] == 1


def test_b2_ridge_residual_and_no_outcome_leakage():
    calibration = _rows()
    calibration[1]["features"]["disturbance"] = 1
    calibration[1]["operational_s"] = 240
    frozen = calibrate(calibration, tau_s=6)
    assert frozen["models"]["a"]["B2_coefficients"]["disturbance"] == -1
    assert frozen["models"]["a"]["B3"] == pytest.approx(60 * 16 / 360)
    rows = _rows(False)
    rows[1]["features"]["disturbance"] = 1
    result = evaluate(frozen, rows)
    assert result["scores"]["B2"]["predicted_means"]["a"] == 3.5
    rows[0]["useful"] = 0
    assert evaluate(frozen, rows)["scores"]["B2"]["predicted_means"]["a"] == 3.5


def test_cluster_bootstrap_resamples_sessions_of_all_systems_together():
    rows = _rows(False)
    rows[0]["useful"] = 4  # 2 units/min error for A on seed 2
    rows[3]["useful"] = 4  # 2 units/min error for B on seed 3
    scores = evaluate(calibrate(_rows(), tau_s=6), rows)["scores"]
    assert scores["B1"]["mae"] == {"mean": 1, "ci95": [1, 1]}


def test_ties_and_one_session_do_not_manufacture_rank_or_precision():
    calibration = [r for r in _rows() if r["seed"] == 0]
    for r in calibration:
        r["useful"] = 0
    frozen = calibrate(calibration, tau_s=6)
    scores = evaluate(frozen, [r for r in _rows(False) if r["seed"] == 2])["scores"]
    assert scores["B0"]["kendall_tau_b"] is None
    assert scores["B0"]["selected"] == "a"
    assert scores["B0"]["mae"]["ci95"] is None


@pytest.mark.parametrize(
    "change",
    [{"attempts": 7}, {"reset_s": -1}, {"assist_s": float("nan")}, {"partition": "development"}, {"operational_s": 0}],
)
def test_invalid_calibration_rejected(change):
    rows = _rows()
    rows[0].update(change)
    with pytest.raises(ValueError):
        calibrate(rows, tau_s=6)


def test_reject_tampered_forecast_unpaired_or_reused_sessions():
    frozen = calibrate(_rows(), tau_s=6)
    rows = _rows(False)
    with pytest.raises(ValueError, match="duplicate"):
        evaluate(frozen, rows + rows[:1])
    with pytest.raises(ValueError, match="unpaired"):
        evaluate(frozen, rows[:-1])
    with pytest.raises(ValueError, match="systems"):
        evaluate(frozen, rows[:2])
    with pytest.raises(ValueError, match="overlap"):
        evaluate(frozen, [{**r, "seed": r["seed"] - 2} for r in rows])
    with pytest.raises(ValueError, match="stratum"):
        evaluate(frozen, [{**r, "stratum": "other"} for r in rows])
    frozen["models"]["b"]["B0"] = 0
    with pytest.raises(ValueError, match="modified"):
        evaluate(frozen, rows)
