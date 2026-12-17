"""Deterministic clocks, scoring and retry invariants for the YAM work orders."""

import json
from unittest.mock import Mock

import numpy as np
import pytest

from deploybench.cli import main
from deploybench.evaluation.design import CALIBRATION_MODELS, RULES, TASKS, design
from deploybench.evaluation.export import score, write
from deploybench.evaluation.meter import Budget, BudgetExceeded, charges
from deploybench.evaluation.orders import Progress
from deploybench.evaluation.protocol import OrderMonitor, outcome


def test_separate_calibration(tmp_path, capsys):
    pytest.importorskip("yaml")
    assert main(["evaluate", "--calibration", "--dry-run"]) == 0
    p = json.loads(capsys.readouterr().out)
    assert p["profile"] == "calibration" and p["reference"] is None
    assert p["nominal_sessions"] == len(p["jobs"]) == 30
    assert {(r["task"], r["seed"], r["model"]) for r in p["jobs"]} == {
        (t, s, m) for t in TASKS for s in (8, 9) for m in CALIBRATION_MODELS
    }
    assert p["estimated_calls"] == 3450 and p["estimated_usd"] is None
    assert p["budget_warnings"]
    write(p, [], tmp_path / "report", origin="calibration")
    assert not list((tmp_path / "report").glob("leaderboard*"))
    with pytest.raises(ValueError, match="calibration"):
        design(["grok-4.7"], {"profile": "calibration"})


def test_order_clocks():
    obs = dict(tcp_pos=np.zeros((2, 3)), tcp_quat=np.array([[1.0, 0, 0, 0]] * 2))
    monitor = OrderMonitor("BoxPacking-v0", RULES, 180)
    for _ in range(601):
        assert not monitor.advance(Progress(0, False, True), obs)
    for _ in range(599):
        assert not monitor.advance(Progress(0, False), obs)
    obs["tcp_pos"][0, 0] += 0.006
    assert not monitor.advance(Progress(0, False), obs)
    assert not monitor.advance(Progress(9, False), obs)
    for _ in range(599):
        assert not monitor.advance(Progress(8, False), obs)
    assert monitor.advance(Progress(8, False), obs)
    assert monitor.result()["changes"] == [[1202, 9], [1203, 8]]
    r = outcome(
        dict(seconds=180, target=12),
        dict(steps=monitor.steps, sim_s=monitor.steps / 20, controller_stats={"order": monitor.result()}),
    )
    assert r["charged_s"] == 180 and r["actual_s"] < 180 and r["machine_wait_s"] == 601 / 20
    assert r["stop_reason"] == "stall" and not r["success"]
    assert r["completion_rate"] == pytest.approx(100 * 8 / 12)
    assert r["session_units_per_min"] == pytest.approx(8 / 3)


@pytest.mark.parametrize(
    "reason,steps,units,expected", [("complete", 2400, 12, 6), ("irreversible", 500, 6, 2), ("deadline", 3600, 0, 0)]
)
def test_charged(reason, steps, units, expected):
    end = dict(steps=steps, sim_s=steps / 20, controller_stats={"order": dict(units=units, stop=reason, wait_s=0)})
    assert outcome(dict(seconds=180, target=12), end)["session_units_per_min"] == expected
    with pytest.raises(ValueError):
        outcome(dict(seconds=180, target=1), {**end, "steps": 1})


def test_weighted_order_score():
    name = "dream-1"
    p = design([name], {"profile": "preview"})
    rows = []
    for i, job in enumerate(p["jobs"]):
        ref = job["model"] == "expert"
        ok = ref or job["seed"] == 1
        index = p["seeds"].index(job["seed"])
        rate = (1, 2, 3)[index] if ref else (0, 6, 3)[index]
        rows.append(
            dict(**job, run_id=str(i), session_units_per_min=rate, success=ok, completion_rate=100 if ok else 25)
        )
    board, tasks = score(p["models"], rows)
    assert board[0]["nt"] == board[0]["score"] == 150
    assert board[0]["cr"] == 50 and board[0]["tsr"] == pytest.approx(100 / 3)
    assert tasks[-1]["cr"] == 50
    partial = score(p["models"], rows[:-1])[0][0]
    assert all(partial[x] is None for x in ("score", "tsr", "cr", "rank"))


class HTTPError(RuntimeError):
    def __init__(self, status, wait=None):
        self.status_code = status
        self.headers = {"Retry-After": wait}


def metered(path, limit=10):
    name = CALIBRATION_MODELS[0]
    settings = dict(
        max_calls=limit,
        max_usd=10,
        profile="calibration",
        models={name: dict(max_calls=limit, max_usd=10, reserve_usd=1)},
    )
    return Budget(design([name], settings)).meter(name, path)


def test_retry_same_observation_and_budget(monkeypatch, tmp_path):
    waits = []
    monkeypatch.setattr("deploybench.evaluation.meter.time.sleep", waits.append)
    path = tmp_path / "calls"
    fn = Mock(side_effect=[HTTPError(429, "12"), TimeoutError(), HTTPError(503), {"usage": {"cost": 0.2}}])
    sentinel = object()
    assert metered(path)(fn, sentinel)["usage"]["cost"] == 0.2
    assert all(c.args == (sentinel,) for c in fn.call_args_list)
    assert waits == [12, 2, 4] and [r.get("retry", 0) for r in charges(path)] == [0, 1, 2, 3]
    with pytest.raises(BudgetExceeded):
        metered(tmp_path / "limit", 1)(Mock(side_effect=TimeoutError()))
    for i, (error, attempts) in enumerate(((HTTPError(400), 1), (HTTPError(429, "121"), 1), (ConnectionError(), 4))):
        client = Mock(side_effect=error)
        with pytest.raises(type(error)):
            metered(tmp_path / str(i))(client)
        assert client.call_count == attempts


def test_invalid_command_costs_the_full_chunk():
    from deploybench.evaluation.session import Tracked
    from deploybench.policies import InvalidCommand

    name = "molmoact2"
    p = design([name], {"profile": "calibration"})
    ctrl = Mock()
    ctrl.act.side_effect = InvalidCommand()
    tracked = Tracked(ctrl, p, p["jobs"][0])
    for _ in range(40):
        assert tracked.act({}) is None
    assert ctrl.act.call_count == 2 and tracked.holds == 2


def test_resume_keeps_excess_debits_and_interrupted_evidence(tmp_path):
    from deploybench.evaluation.batch import scan

    name = "dream-1"
    plan = design(
        [name],
        dict(
            profile="calibration",
            max_usd=100,
            max_calls=200,
            models={name: dict(max_usd=100, max_calls=200, reserve_usd=1, usd_per_call=0.25)},
        ),
    )
    _, pending, _ = scan(plan, tmp_path)
    folder = pending[0][1] / "attempt-0000"
    folder.mkdir(parents=True)
    (folder / "summary.json").write_text("{}")
    (folder / "calls.jsonl").write_text('{"id":0,"reserved_usd":1}\n{"id":0,"latency_s":1,"usd":2}\n')
    budget, pending, rows = scan(plan, tmp_path, recover=True)
    assert not rows and len(pending) == 10 and (folder / "invalid-summary.json").exists()
    assert budget.usd[name] == 2
    with pytest.raises(BudgetExceeded, match="recalibrate"):
        budget.meter(name, tmp_path / "dispatch")(lambda: None)
    assert not (tmp_path / "dispatch").exists()


def test_expert_summary_uses_all_fifteen(tmp_path):
    p = design(["dream-1"], {"profile": "preview"})
    rows = [
        dict(
            **job,
            run_id=str(i),
            session_units_per_min=2,
            success=i > 0,
            completion_rate=50 if not i else 100,
            calls=[],
            telemetry={},
            attempt_errors=[],
            evidence=str(i),
            wall_s=1,
            useful=1,
            assists=0,
            session_assists_per_hour=0,
        )
        for i, job in enumerate(p["jobs"])
        if job["model"] == "expert"
    ]
    for n in (14, 15):
        out = tmp_path / str(n)
        write(p, rows[:n], out, origin="synthetic")
        assert (out / "expert.json").exists() == (n == 15)
    r = json.loads((out / "expert.json").read_text())
    assert r["nt"] == 100 and r["tsr"] == pytest.approx(100 * 14 / 15) and r["cr"] == pytest.approx(100 * 14.5 / 15)


@pytest.mark.parametrize("folding", [False, True])
def test_extended_calibration_ignores_motion_and_repeated_credit(folding):
    task = "BoxFolding-v0" if folding else "BoxPacking-v0"
    monitor = OrderMonitor(task, dict(RULES, no_progress_s=120), 600)
    obs = dict(tcp_pos=np.zeros((2, 3)), tcp_quat=np.array([[1.0, 0, 0, 0]] * 2))

    def tick(n, waiting=False):
        obs["tcp_pos"][0, 0] = 0.01 * (monitor.steps % 2)
        return monitor.advance(Progress(0 if folding else n, False, waiting, locks=n if folding else 0), obs)

    # First valid unit in the Astra diagnostic arrived after 86.8 simulated seconds.
    for _ in range(1735):
        assert not tick(0)
    assert not tick(1)
    for _ in range(40):
        assert not tick(1, waiting=True)
    for i in range(2399):
        assert not tick(i % 2)
    assert tick(1)
    assert monitor.steps == 1736 + 40 + 2400
    result = outcome(
        dict(seconds=600, target=1 if folding else 12),
        dict(steps=monitor.steps, sim_s=monitor.steps / 20, controller_stats={"order": monitor.result()}),
    )
    assert result["stop_reason"] == "no_progress" and not result["success"]
    assert result["charged_s"] == 600 and result["actual_s"] == 208.8
    assert result["useful"] == (0 if folding else 1)


def test_progress_on_boundary_and_waiting_cannot_extend_deadline():
    obs = dict(tcp_pos=np.zeros((2, 3)), tcp_quat=np.array([[1.0, 0, 0, 0]] * 2))
    monitor = OrderMonitor("BoxPacking-v0", dict(RULES, no_progress_s=1), 2)
    for _ in range(19):
        assert not monitor.advance(Progress(0, False), obs)
    assert not monitor.advance(Progress(1, False), obs)
    for _ in range(19):
        assert not monitor.advance(Progress(1, False, waiting=True), obs)
    assert monitor.advance(Progress(1, False, waiting=True), obs)
    assert monitor.reason == "deadline"


@pytest.mark.parametrize(
    "task,median,window",
    [
        ("ArtichokeLoading-v0", 95.75, 287.25),
        ("BoxPacking-v0", 46.30, 138.90),
        ("ScrewSorting-v0", 69.15, 207.45),
        ("CamshaftTending-v0", 101.10, 303.30),
        ("BoxFolding-v0", 32.55, 97.65),
    ],
)
def test_preview_progress_limit_in_prompt_and_replay(task, median, window):
    from deploybench.evaluation.session import identity

    plan = design(["gpt-6.3-astra"], dict(profile="preview"))
    condition = plan["tasks"][task]
    rules = plan["rules"]
    assert condition["seconds"] == round(median * 20) * 10 / 20
    assert rules["deadline_multiplier"] == 10
    assert rules["progress_multiplier"] == 3 and rules["expert_median_s"][task] == median
    assert rules["no_progress_s_by_task"][task] == window
    assert f"{window:g} active seconds" in plan["agent"]["goals"][task]
    job = next(j for j in plan["jobs"] if j["task"] == task and j["model"] != "expert")
    saved = json.loads(json.dumps(identity(plan, job)))["order_rules"]
    assert saved == rules
    monitor = OrderMonitor(task, saved, condition["seconds"])
    obs = dict(tcp_pos=np.zeros((2, 3)), tcp_quat=np.array([[1.0, 0, 0, 0]] * 2))
    for i in range(round(window * 20)):
        obs["tcp_pos"][0, 0] = 0.01 * (i % 2)
        assert monitor.advance(Progress(0, False), obs) == (i == round(window * 20) - 1)
    assert monitor.reason == "no_progress" and monitor.steps / 20 == window
