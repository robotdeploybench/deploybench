"""All tasks and candidates, synthetic data only."""

import csv
import json
from copy import deepcopy

import numpy as np
import pytest

from deploybench.cli import main
from deploybench.evaluation.adapters import at_20hz
from deploybench.evaluation.batch import run
from deploybench.evaluation.design import CHAT, design, registry
from deploybench.evaluation.export import metrics, score, write
from deploybench.evaluation.meter import Budget, BudgetExceeded, charges


@pytest.fixture
def plan():
    return design(list(registry()), {})


def fixtures(plan):
    return [
        dict(
            **job,
            run_id=str(i),
            session_units_per_min=(job["seed"] + 1) * (1 if job["model"] == "expert" else 1.25),
            useful=1,
            calls=[],
            telemetry={},
            session_assists_per_hour=0,
            assists=0,
            wall_s=3,
            evidence=str(i),
        )
        for i, job in enumerate(plan["jobs"])
    ]


def test_matrix(capsys, monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "secret-sentinel")
    settings = tmp_path / "native.json"
    settings.write_text('{"profile": "native"}')
    assert main(["evaluate", "--all", "--dry-run", "--settings", str(settings)]) == 0
    output = capsys.readouterr().out
    assert "secret-sentinel" not in output
    plan = json.loads(output)
    assert set(plan["models"]) == set(registry())
    assert len(plan["jobs"]) == len({tuple(j.values()) for j in plan["jobs"]}) == 15 * (len(registry()) + 1)
    for model in plan["models"].values():
        assert model["blockers"]
        assert model["estimate"]["total"]["ticks"] == 108000
    assert plan["models"]["gpt-6.3-astra"]["estimate"]["total"]["calls"] == 10800
    assert plan["models"]["dream-1"]["estimate"]["total"]["estimated_usd"] is None
    with pytest.raises(ValueError, match="prerequisites"):
        run(plan, tmp_path / "unused")
    assert not (tmp_path / "unused").exists()
    with pytest.raises(SystemExit):
        main(["evaluate", "--all"])
    with pytest.raises(ValueError):
        design(["dream-1", "dream-1"], {})


def test_score(plan):
    rows = fixtures(plan)
    seeds = plan["seeds"]
    board, tasks = score(plan["models"], rows, seeds)
    assert len(board) == len(plan["models"])
    assert len(tasks) == 5 * (len(board) + 1)
    assert all(r["rank"] == 1 and r["score"] == 125 for r in board)
    rows[-1]["session_units_per_min"] = 0
    board, _ = score(plan["models"], rows, seeds)
    assert board[-1]["rank"] == len(board) and board[-1]["score"] == pytest.approx((4 * 125 + 62.5) / 5)
    rows[-1]["session_units_per_min"] = None
    assert score(plan["models"], rows, seeds)[0][-1]["rank"] is None
    assert score(plan["models"], rows[:-1], seeds)[0][-1]["score"] is None
    assert all(r["rank"] is None for r in score(plan["models"], rows[1:], seeds)[0])
    with pytest.raises(ValueError, match="duplicate"):
        score(plan["models"], rows + rows[:1], seeds)
    for row in rows[:3]:
        row["session_units_per_min"] = 0
    with pytest.raises(ValueError, match="zero expert"):
        score(plan["models"], rows, seeds)


def test_all_exports(plan, tmp_path):
    rows = fixtures(plan)
    for name in ("a", "b"):
        write(plan, rows, tmp_path / name, origin="synthetic-test")
    out = tmp_path / "a"
    assert {p.name for p in out.iterdir()} == set(
        "leaderboard.json leaderboard.csv per_task.csv per_seed.csv efficiency.csv failures.csv costs.json evaluation_manifest.json".split()
    )
    for f in out.iterdir():
        assert f.read_bytes() == (tmp_path / "b" / f.name).read_bytes()
    assert len(list(csv.DictReader((out / "per_seed.csv").read_text().splitlines()))) == len(plan["jobs"])
    assert json.loads((out / "leaderboard.json").read_text())["origin"] == "synthetic-test"


def test_cost_limits_and_interruption(plan, tmp_path):
    plan["settings"].update(max_calls=3, max_usd=2)
    for m in plan["models"].values():
        m["options"].update(max_calls=2, max_usd=1, reserve_usd=0.5)
    first = "gpt-6.3-astra"
    ledger = tmp_path / "calls.jsonl"
    invoke = Budget(plan).meter(first, ledger)
    invoke(lambda: {"usage": {"prompt_tokens": 100, "completion_tokens": 20}})
    with pytest.raises(TimeoutError):
        invoke(lambda: (_ for _ in ()).throw(TimeoutError()))
    history = charges(ledger)
    budget = Budget(plan)
    budget.add(first, history)
    assert budget.usd[first] == pytest.approx(0.5016)
    with pytest.raises(BudgetExceeded):
        budget.meter(first, tmp_path / "new")(lambda: None)
    with pytest.raises(KeyboardInterrupt):
        budget.meter("claude-fable-5.2", tmp_path / "crash")(lambda: (_ for _ in ()).throw(KeyboardInterrupt()))
    assert charges(tmp_path / "crash") == [{"id": 0, "reserved_usd": 0.5}]
    with pytest.raises(BudgetExceeded):
        budget.meter("grok-4.7", tmp_path / "new")(lambda: None)
    assert not (tmp_path / "new").exists()
    plan["settings"]["max_calls"] = 10
    plan["settings"]["max_usd"] = 1.49
    with pytest.raises(BudgetExceeded):
        budget.meter("grok-4.7", tmp_path / "new")(lambda: None)
    assert metrics({}, history, 0)["usd_per_unit"] is None


def test_actions():
    a = np.zeros((30, 14))
    a[:, 0] = np.arange(30)
    a[:, 6] = 1
    b = at_20hz(a, 30)
    assert b.shape == (20, 14) and b[-1, 0] == 29
    assert (b[:, 6] == -1).all() and (b[:, 13] == 1).all()
    for bad in (np.zeros((1, 13)), a * np.nan, a + 3):
        with pytest.raises(ValueError):
            at_20hz(bad, 30)


def test_settings(plan, tmp_path):
    for bad in (
        {"max_usd": float("nan")},
        {"max_calls": True},
        {"models": {"molmoact2": {"server": "https://secret@test"}}},
    ):
        with pytest.raises(ValueError):
            design(["molmoact2"], bad)
    changed = deepcopy(plan)
    changed["seeds"] = [1]
    (tmp_path / "design.json").write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="identical"):
        run(changed, tmp_path, resume=True, controls_only=True)


def test_resource_estimates_and_blockers(monkeypatch):
    monkeypatch.setattr("deploybench.evaluation.design.package_versions", lambda names: dict.fromkeys(names, "fixture"))
    opt = dict(
        hz=30,
        chunk_ticks=20,
        server="http://localhost:8202",
        gpu_usd_hour=2,
        latency_s=0.4,
        sim_ticks_per_s=100,
        validated=True,
        revision="pinned",
        license="verified",
        max_calls=6000,
        max_usd=2,
        reserve_usd=0.01,
    )
    settings = dict(max_calls=6000, max_usd=2, models={"molmoact2": opt})
    p = design(["molmoact2"], settings)
    assert p["ready_models"] == ["molmoact2"]
    assert p["estimated_calls"] == 5400 and p["estimated_usd"] == pytest.approx(1.2)
    assert p["models"]["molmoact2"]["estimate"]["total"]["wall_s"] == 3240
    assert p["models"]["molmoact2"]["estimate"]["total"]["gpu_hours"] == pytest.approx(0.6)
    settings["models"]["pi0.5"] = opt
    with pytest.raises(ValueError, match="distinct"):
        design(list(settings["models"]), settings)


def test_reject_unaudited_conditions(plan, tmp_path):
    from deploybench.core.fingerprint import digest
    from deploybench.evaluation.batch import controls, scan
    from deploybench.evaluation.experiments import _atomic

    path = tmp_path / "controls" / "ArtichokeLoading-v0-0-idle.json"
    path.parent.mkdir()
    probe = dict(task="ArtichokeLoading-v0", seed=0, probe="idle", seconds=60, bad=False, held_fires=0, fires=1)
    _atomic(path, dict(design=digest(plan), checksum=digest(probe), result=probe))
    with pytest.raises(ValueError, match="review control"):
        controls(plan, tmp_path, verify_only=True)
    (tmp_path / "attempt-0000").mkdir()
    with pytest.raises(ValueError, match="unscheduled"):
        scan(plan, tmp_path)


def test_request_debit_exceeds_reservation(plan, tmp_path):
    plan["settings"].update(max_calls=9, max_usd=2)
    name = "gpt-6.3-astra"
    plan["models"][name]["options"].update(max_calls=9, max_usd=1, reserve_usd=0.2)
    path = tmp_path / "charges"
    budget = Budget(plan)
    with pytest.raises(BudgetExceeded, match="recalibrate"):
        budget.meter(name, path)(lambda: {"usage": {"cost": 0.95}})
    assert charges(path)[0]["usd"] == 0.95
    with pytest.raises(BudgetExceeded, match="before dispatch"):
        budget.meter(name, tmp_path / "second")(lambda: None)


@pytest.mark.parametrize("profile,n", [("launch", 1), ("full", 3)])
@pytest.mark.parametrize("steps", [20, 40])
def test_short_profiles(profile, n, steps, tmp_path):
    name = "gpt-6.3-astra"
    p = design([name], {"profile": profile, "llm_chunk_steps": steps})
    assert p["estimated_calls"] == 16800 * n // steps
    assert p["estimated_usd"] == pytest.approx(0.03584 * p["estimated_calls"])
    assert sorted(t["seconds"] for t in p["tasks"].values()) == [120, 180, 180, 180, 180]
    assert len(p["jobs"]) == 10 * n and p["agent"]["chunk_steps"] == steps
    assert p["models"][name]["cache_task"]
    rows = fixtures(p)
    write(p, rows, tmp_path / "out", origin="fixture")
    board = json.loads((tmp_path / "out/leaderboard.json").read_text())
    assert board["rows"][0]["status"] == ("preliminary" if n == 1 else "complete")
    assert board["rows"][0]["score"] == 125
    assert score(p["models"], rows[:-1], p["seeds"])[0][0]["rank"] is None
    if n == 1:
        assert all(t["stddev"] is None for t in score(p["models"], rows, p["seeds"])[1])


def test_short_profile_contract():
    p = design(list(registry()), {"profile": "launch"})
    assert len(p["jobs"]) == 5 * (len(registry()) + 1)
    assert p["models"]["dream-1"]["chunk_ticks"] == 48
    assert p["models"]["molmoact2"]["chunk_ticks"] == 20
    for settings in (
        {"profile": "bad"},
        {"profile": "full", "llm_chunk_steps": 1},
        {"profile": "launch", "models": {"gpt-6.3-astra": {"chunk_ticks": 20}}},
    ):
        with pytest.raises(ValueError):
            design(["gpt-6.3-astra"], settings)


def test_cache_debit(tmp_path):
    name = "gpt-6.3-astra"
    limits = dict(max_calls=2, max_usd=1)
    p = design([name], dict(**limits, profile="launch", models={name: dict(**limits, reserve_usd=0.1)}))
    path = tmp_path / "calls.jsonl"
    invoke = Budget(p).meter(name, path)
    info = dict(cached_tokens=1000, cache_write_tokens=500, cache_write_tokens_details=dict(ttl_12h_tokens=100))
    invoke(lambda: dict(usage=dict(input_tokens=2000, input_tokens_details=info, output_tokens=100)))
    row = charges(path)[0]
    assert row["usd"] == pytest.approx((500 * 8 + 1000 * 0.4 + 400 * 10 + 100 * 20 + 100 * 40) / 1e6)
    assert row["cached_tokens"] == 1000 and row["cache_write_tokens"] == 500


def test_pacing_and_accounting(monkeypatch, tmp_path):
    import time

    from deploybench.evaluation.cli import DEFAULT_SETTINGS, read_settings

    settings = read_settings(DEFAULT_SETTINGS)
    name = "gpt-6.3-astra"
    p = design([name], settings)
    delays = []
    monkeypatch.setattr(time, "monotonic", lambda: 100)
    monkeypatch.setattr(time, "sleep", delays.append)
    budget = Budget(p)
    for step in range(2):
        budget.meter(name, tmp_path / str(step))(lambda: {"usage": {"cost": 0.01}})
    assert delays == [19]
    assert budget.usd[name] == pytest.approx(0.02)


@pytest.mark.parametrize("name", list(CHAT))
def test_pilot_isolated(monkeypatch, tmp_path, name):
    from deploybench.evaluation import pilot
    from deploybench.evaluation.cli import DEFAULT_SETTINGS, read_settings
    from deploybench.evaluation.experiments import _atomic, load

    settings = read_settings(DEFAULT_SETTINGS)
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setattr("deploybench.evaluation.design.package_versions", lambda names: dict.fromkeys(names, "test"))
    settings["models"][name].pop("min_interval_s", None)

    def fake(sample, job, folder, budget):
        assert sample["version"] == "deploybench.calibration/1" and job["model"] == name
        invoke = budget.meter(name, folder / "calls.jsonl")
        for _ in range(80 // sample["agent"]["chunk_steps"]):
            invoke(lambda: {"usage": {"cost": 0.02}})
        _atomic(folder / "telemetry.json", dict(fallback_holds=0))

    monkeypatch.setattr(pilot, "episode", fake)
    root = tmp_path / "pilot"
    pilot.pilot(root, name, settings)
    report = load(root / "pilot.json")
    assert len(report["rows"]) == 10 and report["budget_debit_usd"] == pytest.approx(0.60)
    assert not (root / "design.json").exists()
    with pytest.raises(FileExistsError):
        pilot.pilot(root, name, settings)
