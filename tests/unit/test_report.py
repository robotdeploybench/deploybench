"""Build synthetic on-disk batches through the public run writer. No simulator required."""

import csv
import json
from xml.etree import ElementTree

import pytest

from deploybench.core.registry import _resolve, spec
from deploybench.core.results import ControllerCard, Protocol, RunManifest, RunWriter
from deploybench.evaluation.cohort import TASKS, production, report
from deploybench.evaluation.experiments import checksums, prepare
from deploybench.reporting.experiments import export, main
from deploybench.tasks.box_packing.metrics import summarize


def _save(path, data):
    path.write_text(json.dumps(data))


def _batch(root, *, fail=False, mixed=False, early=False, tamper=None):
    conditions = {}
    for name, delay in [("a_1", 0), ("b", 50)]:
        conditions[name] = {
            "task": "BoxPacking-v0",
            "seconds": 60,
            "timing": {"mode": "latency_charged", "delay_ms": delay},
        }
    if mixed:
        conditions["b"]["robot"] = "franka_fr3_duo_robotiq2f85"
    config = {"conditions": conditions, "seeds": {"development": [1, 0]}}
    plan = prepare(config, "development")
    _save(root / "design.json", plan)
    index = []
    for name, condition in plan["conditions"].items():
        for seed in plan["seeds"]:
            trial = root / name / f"seed{seed:05d}" / "attempt-0000"
            row = {"condition": name, "seed": seed}
            if fail and name == "a_1" and seed == 0:
                trial.mkdir(parents=True)
                _save(trial / "failure.json", {"error": "TimeoutExpired"})
                index.append({**row, "failed": trial.name})
                continue
            timing = condition["timing"]
            manifest = RunManifest(
                task_id="BoxPacking-v0",
                task_fingerprint=condition["fingerprint"],
                controller=ControllerCard("hold", "scripted"),
                protocol=Protocol(seconds=60, seed=seed, latency_mode=timing["mode"], timing=timing),
                config=_resolve(spec("BoxPacking-v0").config)().to_dict(),
                embodiment=condition["robot"] or "i2rt_yam_bimanual",
                backend="mujoco",
                software=plan["software"],
                hardware={},
            )
            writer = RunWriter(trial, manifest)
            count = 48 if early else (seed + 1) * 3 + (name == "b") * 2
            duration = 40 if early else 60
            events = [{"type": "packed", "t": 1} for _ in range(count)]
            if early:
                events.append({"type": "carton_complete", "t": duration})
            else:
                events.extend([{"type": "unpacked", "t": 2}, {"type": "rework", "t": 3}])
            charge = timing["delay_ms"] * (duration * 20) / 1000
            events.append(
                {
                    "type": "session_end",
                    "sim_s": duration,
                    "t": duration,
                    "wall_s": 1,
                    "requested_s": 60,
                    "steps": duration * 20,
                    "timing": {
                        "mode": timing["mode"],
                        "applied": duration * 20,
                        "waiting_ticks": 0,
                        "queries": duration * 20,
                        "inference_s": 0.1,
                        "stale_actions": 0,
                        "unapplied": 0,
                        "charged_s": charge,
                        "operational_s": duration + charge,
                    },
                }
            )
            if callable(tamper):
                tamper(events[-1])
            for event in events:
                writer.event(event)
            summary = summarize(events)
            if tamper == "packed":
                summary["counts"]["packed"] += 1
            writer.close(summary)
            row.update(attempt=trial.name, run_id=manifest.run_id, hashes=checksums(trial))
            _save(trial.parent / "result.json", row)
            index.append(row)
    _save(root / "index.json", index[::-1])
    return config


def test_cli_reports_retain_provenance_and_match_seeds(tmp_path):
    config = _batch(tmp_path)
    _save(tmp_path / "input.json", config)
    out = tmp_path / "out"
    assert main([str(tmp_path), "--design", str(tmp_path / "input.json"), "--pair", "a_1", "b", "--out", str(out)]) == 0
    data = json.loads((out / "report.json").read_text())
    assert data["design_checked"]
    a, b = data["conditions"]
    assert a["useful"] == {"mean": 3.5, "ci95": [2, 5]}
    assert b["session_units_per_min"]["mean"] == 2.75
    assert b["task_units_per_min"]["mean"] == 5.5
    assert b["session_assists_per_hour"]["mean"] == 30
    delta = data["candidate_minus_reference"][0]
    assert delta["useful"] == {"mean": 2, "ci95": [2, 2]}
    assert delta["session_units_per_min"] == {"mean": -0.75, "ci95": [-1.5, 0]}
    with (out / "sessions.csv").open() as stream:
        assert [r["events_sha256"] for r in csv.DictReader(stream)] == [r["events_sha256"] for r in data["sessions"]]
    assert r"a\_1" in (out / "throughput.tex").read_text()
    ElementTree.parse(out / "throughput.svg")
    with pytest.raises(FileExistsError):
        export(data, out)


def test_full_carton_may_end_early(tmp_path):
    _batch(tmp_path, early=True)
    assert report(tmp_path)["sessions"][0]["session_units_per_min"] == 72


def test_failed_sessions_preserve_denominator_and_block_aggregate(tmp_path):
    _batch(tmp_path, fail=True)
    out = tmp_path / "out"
    assert main([str(tmp_path), "--pair", "a_1", "b", "--out", str(out)]) == 1
    data = json.loads((out / "report.json").read_text())
    assert data["sessions"][0]["failure"] == "TimeoutExpired"
    assert data["conditions"][0]["failed"] == 1
    assert data["conditions"][0]["useful"]["mean"] is None
    assert data["candidate_minus_reference"][0]["useful"]["mean"] is None
    assert data["conditions"][1]["useful"]["mean"] == 5.5


def test_parquet_preserves_failed_first_session(tmp_path):
    pq = pytest.importorskip("pyarrow.parquet")
    _batch(tmp_path, fail=True)
    export(report(tmp_path), tmp_path / "out", parquet=True)
    table = pq.read_table(tmp_path / "out" / "sessions.parquet")
    assert table.column("useful").to_pylist() == [None, 5, 4, 7]


def test_mixing_robot_cards_fails(tmp_path):
    _batch(tmp_path, mixed=True)
    with pytest.raises(ValueError, match="incompatible"):
        report(tmp_path, pairs=[("a_1", "b")])


def test_even_rehashed_fabricated_score_fails(tmp_path):
    _batch(tmp_path, tamper="packed")
    with pytest.raises(ValueError, match="counts"):
        report(tmp_path)


def test_reject_changes_to_design_receipts_or_logs(tmp_path):
    cfg = _batch(tmp_path)
    cfg["conditions"]["b"]["seconds"] = 120
    with pytest.raises(ValueError, match="supplied design"):
        report(tmp_path, design=cfg)
    path = tmp_path / "a_1" / "seed00000" / "attempt-0000" / "events.jsonl"
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="checksum"):
        report(tmp_path)


@pytest.mark.parametrize("duplicate", [True, False])
def test_index_must_be_complete(tmp_path, duplicate):
    _batch(tmp_path)
    index = tmp_path / "index.json"
    rows = json.loads(index.read_text())
    _save(index, rows + [rows[0]] if duplicate else rows[:-1])
    with pytest.raises(ValueError, match="exactly once"):
        report(tmp_path)


@pytest.mark.parametrize("task", TASKS)
def test_registered_summaries_support_production(task):
    events = [
        {"type": "batch", "n": 15, "t": 0},
        {"type": "session_end", "sim_s": 180, "timing": {"operational_s": 190}},
    ]
    summary = _resolve(spec(task).summarizer)(events)
    result = production({"task_id": task, **summary})
    assert result["useful"] == 0
    assert result["assists"] == 0
    if task == "CamshaftTending-v0":
        assert result["score_start_s"] > 0


def test_folding_assist_proxy_keeps_each_reason():
    task = "BoxFolding-v0"
    events = [{"type": k, "t": t} for t, k in enumerate(["timeout", "strayed", "dropped", "timeout"], start=1)]
    events.append({"type": "session_end", "sim_s": 60, "timing": {"operational_s": 120}})
    summary = _resolve(spec(task).summarizer)(events)
    r = production({"task_id": task, **summary})
    assert [r["assist_timeout"], r["assist_strayed"], r["assist_dropped"]] == [2, 1, 1]
    assert r["assists"] == 4
    assert r["session_assists_per_hour"] == 120


def test_short_camshaft_run_has_no_scored_throughput_or_nan():
    task = "CamshaftTending-v0"
    summary = _resolve(spec(task).summarizer)([{"type": "session_end", "sim_s": 1, "timing": {"operational_s": 1}}])
    r = production({"task_id": task, **summary})
    assert not r["scored_window"]
    assert r["score_start_s"] == r["score_end_s"]
    assert r["task_units_per_min"] is None and r["session_units_per_min"] is None
    assert r["session_assists_per_hour"] is None
    json.dumps(r, allow_nan=False)


def _resume(root, cfg, monkeypatch):
    from deploybench.evaluation.experiments import run

    plan = json.loads((root / "design.json").read_text())
    monkeypatch.setattr("deploybench.evaluation.experiments.software", lambda: plan["software"])

    def no_launch(*args, **kwargs):
        pytest.fail("resume launched a child before checking all existing sessions")

    monkeypatch.setattr("deploybench.evaluation.experiments.subprocess.run", no_launch)
    return run(cfg, "development", root, resume=True)


@pytest.mark.parametrize("key", ["seed", "condition", "index", "receipt_missing", "newer_attempt", "failure_flag"])
def test_resume_checks_existing_receipts_against_batch_index(tmp_path, monkeypatch, key):
    cfg = _batch(tmp_path)
    parent = tmp_path / "a_1" / "seed00000"
    receipt = parent / "result.json"
    if key == "index":
        path = tmp_path / "index.json"
        rows = json.loads(path.read_text())
        rows[0]["run_id"] = "wrong"
        _save(path, rows)
    elif key == "receipt_missing":
        receipt.unlink()
    elif key == "newer_attempt":
        (parent / "attempt-0001").mkdir()
    elif key == "failure_flag":
        _save(parent / "attempt-0000" / "failure.json", {"error": "TimeoutExpired"})
    else:
        data = json.loads(receipt.read_text())
        data[key] = 1 if key == "seed" else "b"
        _save(receipt, data)
    before = (tmp_path / "index.json").read_bytes()
    with pytest.raises(ValueError):
        _resume(tmp_path, cfg, monkeypatch)
    assert (tmp_path / "index.json").read_bytes() == before


def test_resume_preflights_full_batch_before_retrying_failure(tmp_path, monkeypatch):
    cfg = _batch(tmp_path, fail=True)
    parent = tmp_path / "b" / "seed00000"
    (parent / "attempt-0000" / "manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="modified"):
        _resume(tmp_path, cfg, monkeypatch)


@pytest.mark.parametrize(
    "tamper",
    [
        lambda e: e.update(t=e["t"] - 1),
        lambda e: e.update(requested_s=120),
        lambda e: e["timing"].update(seed=444),
        lambda e: e.update(wall_s=-1),
        lambda e: e.update(steps=e["steps"] - 1, timing={**e["timing"], "applied": e["steps"] - 1}),
        lambda e: e["timing"].update(queries=0),
        lambda e: e["timing"].update(waiting_ticks=-1, applied=e["steps"] + 1),
        lambda e: e["timing"].update(charged_s=2, operational_s=e["sim_s"] + 2),
        lambda e: e["timing"].update(inference_s=-0.2),
    ],
)
def test_rehashed_clock_errors_block_report_and_resume(tmp_path, monkeypatch, tamper):
    cfg = _batch(tmp_path, tamper=tamper)
    with pytest.raises(ValueError):
        report(tmp_path)
    with pytest.raises(ValueError):
        _resume(tmp_path, cfg, monkeypatch)


def test_synced_resume_without_child_launch(tmp_path, monkeypatch):
    cfg = _batch(tmp_path)
    assert _resume(tmp_path, cfg, monkeypatch)


def test_policy_identity_includes_observation_options(tmp_path):
    from deploybench.evaluation.experiments import checked

    cfg = _batch(tmp_path)
    cfg["conditions"]["a_1"].update(policy="control:Factory", state=True)
    condition = prepare(cfg, "development")["conditions"]["a_1"]
    folder = tmp_path / "a_1" / "seed00000" / "attempt-0000"
    path = folder / "manifest.json"
    m = json.loads(path.read_text())
    m["controller"].update(
        name="control:Factory",
        config={"inputs": {"cameras": [], "state": False, "width": 320, "height": 240, "normalized": False}},
    )
    _save(path, m)
    with pytest.raises(ValueError, match="input mismatch"):
        checked(folder, condition, 0)
    m["controller"]["config"]["inputs"]["state"] = True
    _save(path, m)
    assert checked(folder, condition, 0) == m["run_id"]


def test_coupled_delay_requires_waiting_ticks(tmp_path):
    from deploybench.evaluation.experiments import checked

    cfg = _batch(tmp_path)
    cfg["conditions"]["a_1"].update(timing={"mode": "latency_coupled", "delay_ms": 100})
    condition = prepare(cfg, "development")["conditions"]["a_1"]
    folder = tmp_path / "a_1" / "seed00000" / "attempt-0000"
    path = folder / "manifest.json"
    m = json.loads(path.read_text())
    m["protocol"].update(latency_mode="latency_coupled", timing=condition["timing"])
    _save(path, m)
    path = folder / "events.jsonl"
    events = [json.loads(line) for line in path.read_text().splitlines()]
    events[-1]["timing"]["mode"] = "latency_coupled"
    path.write_text("".join(json.dumps(e) + "\n" for e in events))
    path = folder / "summary.json"
    _save(path, {**json.loads(path.read_text()), **summarize(events)})
    with pytest.raises(ValueError, match="waiting ticks"):
        checked(folder, condition, 0)


def test_cannot_relabel_development_sessions_as_held_out(tmp_path):
    _batch(tmp_path)
    path = tmp_path / "design.json"
    _save(path, {**json.loads(path.read_text()), "partition": "held_out"})
    with pytest.raises(ValueError, match="development only"):
        report(tmp_path)


def test_verified_counts_cannot_include_events_after_horizon(tmp_path):
    _batch(tmp_path)
    trial = tmp_path / "b" / "seed00000" / "attempt-0000"
    log = trial / "events.jsonl"
    records = [json.loads(line) for line in log.read_text().splitlines()]
    records[0]["t"] = 65
    log.write_text("".join(json.dumps(e) + "\n" for e in records))
    from deploybench.evaluation.experiments import checked

    condition = json.loads((tmp_path / "design.json").read_text())["conditions"]["b"]
    with pytest.raises(ValueError, match="timestamp"):
        checked(trial, condition, 0)


def test_report_decodes_each_event_log_once_and_rechecks_new_calls(tmp_path, monkeypatch):
    from collections import Counter
    from pathlib import Path

    _batch(tmp_path)
    reads = Counter()
    original = Path.read_text

    def counted(path, *args, **kwargs):
        if path.name == "events.jsonl":
            reads[path] += 1
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", counted)
    report(tmp_path)
    assert reads == Counter(tmp_path.rglob("events.jsonl"))
    assert len(reads) == 4
    path = next(iter(reads))
    path.write_text("")
    with pytest.raises(ValueError, match="checksum mismatch"):
        report(tmp_path)
