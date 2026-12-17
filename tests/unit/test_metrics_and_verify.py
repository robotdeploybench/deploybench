"""Metric primitives, ArtichokeLoading-v0 summary from events, and run verification (no simulator)."""

import json

import pytest

from deploybench.cli import verify_run
from deploybench.core.results import ControllerCard, Protocol, RunManifest, RunWriter
from deploybench.fingerprint import fingerprint
from deploybench.metrics import rate_per_min, wilson_interval
from deploybench.tasks.artichoke.config import ArtichokeTaskConfig
from deploybench.tasks.artichoke.metrics import summarize


def test_wilson_interval():
    lo, hi = wilson_interval(0, 10)
    assert lo == 0.0 and 0.25 < hi < 0.35
    lo, hi = wilson_interval(10, 10)
    assert hi == 1.0 and 0.65 < lo < 0.75
    lo, hi = wilson_interval(49, 55)
    assert lo < 49 / 55 < hi
    assert wilson_interval(0, 0) == (0.0, 1.0)
    with pytest.raises(ValueError):
        wilson_interval(3, 2)


def test_rate_per_min():
    assert rate_per_min(49, 60.0) == 49.0
    assert rate_per_min(1, 0.0) != rate_per_min(1, 0.0)  # nan


def _events(n_loaded=3, n_missed=7, sim_s=11.0):
    ev = []
    t = 0.65
    for i in range(n_loaded + n_missed):
        ev.append(
            {
                "type": "hole",
                "t": t,
                "hole": i % 16,
                "n": 1 if i < n_loaded else 0,
                "result": "loaded" if i < n_loaded else "missed",
                "upright": i == 0,
            }
        )
        t += 1.1
    ev += [{"type": "spilled", "t": 5.0, "art": 3}, {"type": "dropped", "t": 6.0, "art": 4}]
    ev.append(
        {
            "type": "session_end",
            "t": sim_s,
            "sim_s": sim_s,
            "wall_s": 20.0,
            "rtf": sim_s / 20.0,
            "controller_latency_ms_mean": 0.4,
            "controller_latency_ms_p95": 0.9,
        }
    )
    return ev


def test_summary_counts_and_rates():
    s = summarize(_events())
    c, m = s["counts"], s["metrics"]
    assert (c["holes_judged"], c["loaded"], c["missed"], c["spilled"], c["dropped"]) == (10, 3, 7, 1, 1)
    assert m["fill_rate"]["value"] == pytest.approx(0.3)
    assert m["fill_rate"]["ci95"][0] < 0.3 < m["fill_rate"]["ci95"][1]
    assert m["loads_per_min"] == pytest.approx(3 / 11.0 * 60)
    assert m["throughput_vs_human"]["value"] == pytest.approx(m["loads_per_min"] / 49.0)
    assert m["assists_per_hour"] == pytest.approx(2 / 11.0 * 3600)
    assert m["upright_share"] == pytest.approx(1 / 3)


def test_summary_requires_session_end():
    with pytest.raises(ValueError):
        summarize([e for e in _events() if e["type"] != "session_end"])


def _write_run(tmp_path, events):
    man = RunManifest(
        task_id="ArtichokeLoading-v0",
        task_fingerprint=fingerprint("ArtichokeLoading-v0"),
        controller=ControllerCard(name="synthetic", kind="scripted"),
        protocol=Protocol(seconds=11, seed=0),
        config=ArtichokeTaskConfig().to_dict(),
    )
    w = RunWriter(tmp_path / "run", man)
    for e in events:
        w.event(e)
    return w.close(summarize(events))


def test_verify_accepts_an_honest_run_and_rejects_an_edited_summary(tmp_path):
    run = _write_run(tmp_path, _events())
    assert verify_run(run) == (True, [])
    s = json.loads((run / "summary.json").read_text())
    s["counts"]["loaded"] = 9  # tampered
    (run / "summary.json").write_text(json.dumps(s))
    ok, problems = verify_run(run)
    assert not ok and any("counts" in p for p in problems)


def test_manifest_records_provenance(tmp_path):
    run = _write_run(tmp_path, _events())
    man = json.loads((run / "manifest.json").read_text())
    assert man["schema"] == "deploybench.run/1"
    assert set(man["software"]) >= {"python", "platform", "packages", "git"}
    assert "deploybench" in man["software"]["packages"]


def test_aggregate_pools_holes_and_bootstraps_sessions():
    from deploybench.metrics import aggregate_sessions, bootstrap_mean_ci

    a = summarize(_events(n_loaded=3, n_missed=7))
    b = summarize(_events(n_loaded=5, n_missed=5))
    for s in (a, b):
        s["task_id"] = "ArtichokeLoading-v0"
    agg = aggregate_sessions([a, b])
    assert agg["n_sessions"] == 2 and agg["holes_judged"] == 20 and agg["loaded"] == 8
    assert agg["fill_rate"]["value"] == pytest.approx(0.4)
    lo, hi = agg["loads_per_min"]["ci95"]
    assert lo <= agg["loads_per_min"]["mean"] <= hi
    assert bootstrap_mean_ci([2.0]) == [2.0, 2.0]
    with pytest.raises(ValueError):
        aggregate_sessions([a, {**b, "task_id": "Other-v0"}])


def test_artichoke_speed_levels_are_never_pooled():
    from deploybench.metrics import aggregate_sessions
    from deploybench.tasks._runner import level_config, protocol_deviations
    from deploybench.tasks.artichoke.config import ArtichokeTaskConfig
    from deploybench.tasks.artichoke.protocol import PROTOCOL

    for level, period in (("L1", 4.40), ("L2", 2.20), ("L3", 1.47)):
        cfg = level_config("ArtichokeLoading-v0", level)
        assert cfg.machine.index_period_s == period
        assert not protocol_deviations(ArtichokeTaskConfig(), cfg, PROTOCOL, PROTOCOL["session_s"], False)
    a, b = summarize(_events()), summarize(_events())
    for s, period in ((a, 1.47), (b, 1.10)):
        s["task_id"], s["index_period_s"] = "ArtichokeLoading-v0", period
    with pytest.raises(ValueError, match="plate speeds"):
        aggregate_sessions([a, b])


def test_artichoke_time_metrics_and_sustained_levels():
    from deploybench.metrics import aggregate_sessions
    from deploybench.tasks._runner import level_config, protocol_deviations
    from deploybench.tasks.artichoke.config import ArtichokeTaskConfig
    from deploybench.tasks.artichoke.protocol import PROTOCOL

    holes = [{"type": "hole", "t": float(t), "result": "loaded", "n": 1} for t in (5, 9, 30)]
    events = [{"type": "batch", "t": 0.0, "n": 3}, *holes, {"type": "session_end", "sim_s": 40.0}]
    batch = summarize(events)
    assert batch["setup"] == "batch"
    assert batch["metrics"]["time_to_load_s"] == {"first": 5, "half_batch": 9, "full_batch": 30, "mean_per_load": 10}
    assert batch["metrics"]["loads_per_min_by_half"] == [6.0, 3.0]
    sustained = summarize(events[1:])
    assert sustained["setup"] == "sustained" and sustained["metrics"]["time_to_load_s"]["full_batch"] is None
    for s in (batch, sustained):
        s["task_id"] = "ArtichokeLoading-v0"
    with pytest.raises(ValueError, match="sustained"):
        aggregate_sessions([batch, sustained])

    cfg = level_config("ArtichokeLoading-v0", "L3-sustained")
    assert (cfg.machine.index_period_s, cfg.artichoke.pile_target) == (1.47, 10)
    default = ArtichokeTaskConfig()
    assert not protocol_deviations(default, cfg, PROTOCOL, 600.0, False)
    assert "session length" in protocol_deviations(default, cfg, PROTOCOL, 120.0, False)[0]
    assert "session length" in protocol_deviations(default, default, PROTOCOL, 600.0, False)[0]


def test_protocol_is_frozen_and_part_of_the_fingerprint():
    from deploybench.fingerprint import task_payload
    from deploybench.tasks.artichoke.protocol import PROTOCOL

    assert PROTOCOL["public_seeds"] == list(range(10)) and PROTOCOL["session_s"] == 120.0
    assert task_payload("ArtichokeLoading-v0")["protocol"] == PROTOCOL


@pytest.mark.parametrize("key", ["schema", "task_id", "run_id", "metrics_version", "window_s", "clocks"])
def test_verify_rejects_mismatched_run_metadata(tmp_path, key):
    run = _write_run(tmp_path, _events())
    path = run / "summary.json"
    summary = json.loads(path.read_text())
    summary[key] = "wrong"
    path.write_text(json.dumps(summary))
    ok, problems = verify_run(run)
    assert not ok and any(key in p for p in problems)


@pytest.mark.parametrize("field", ["embodiment", "config"])
def test_aggregate_rejects_mixed_conditions_and_duplicates(tmp_path, field):
    from deploybench.cli import main

    a, b = (_write_run(tmp_path / name, _events()) for name in ("a", "b"))
    with pytest.raises(SystemExit, match="duplicate run_id"):
        main(["aggregate", str(a), str(a)])
    path = b / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest[field] = "other" if field == "embodiment" else {"jig": {"enabled": True}}
    path.write_text(json.dumps(manifest))
    with pytest.raises(SystemExit, match=field):
        main(["aggregate", str(a), str(b)])


def test_missing_solver_measurements_are_json_null():
    from deploybench.metrics.aggregate import session_rate

    rate = session_rate([None, None])
    assert rate["mean"] is None and rate["ci95"] == [None, None]
    json.dumps(rate, allow_nan=False)
