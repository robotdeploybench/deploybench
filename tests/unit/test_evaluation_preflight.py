"""The public YAM adapter preflight needs no access to credentials or inference services."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from deploybench.evaluation import preflight
from deploybench.evaluation.design import TASKS, registry


def test_preflight_covers_both_seeds_without_credentials(monkeypatch, capsys, tmp_path):
    for key in ("OPENAI_API_KEY", "OPENROUTER_API_KEY", "ANTHROPIC_API_KEY", "DREAM_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("DREAM_CREDENTIALS", str(tmp_path / "missing"))
    monkeypatch.setattr(sys, "argv", ["preflight"])
    checked = []

    def check(plan, task, seed):
        checked.extend((name, task, seed) for name in plan["models"])
        return f"{task}/{seed}"

    monkeypatch.setattr(preflight, "check_task", check)
    preflight.main()
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(rows) == 10 and all(row["synthetic_replies"] for row in rows)
    assert all(row["scene_hash"] == f"{row['task']}/{row['seed']}" for row in rows)
    assert [(name, row["task"], row["seed"]) for row in rows for name in row["checked"]] == checked
    assert len(checked) == len(set(checked)) == 10 * len(registry())
    assert set(checked) == {(name, task, seed) for name in registry() for task in TASKS for seed in (8, 9)}


def test_preflight_rejects_changed_scene_before_second_decision(monkeypatch):
    task = "BoxPacking-v0"
    row = dict(registry()["molmoact2"], options={"server": "https://example.invalid"})
    plan = dict(
        tasks={task: {"seconds": 180}},
        agent={"goals": {task: "Pack"}},
        robot=row["robot"],
        control_hz=20,
        models={"a": row, "b": row},
    )
    env = Mock(control_mode="joint_pos")
    env.ik.dt = 0.05
    env.reset.return_value = ({"robot_qpos": np.zeros(12)}, {})
    monkeypatch.setattr(preflight.registry, "build", Mock(return_value=env))
    monkeypatch.setattr(preflight, "scene_hash", Mock(side_effect=["initial", "changed"]))

    def build(task, row, meter, stack, client, *, instruction):
        assert row["options"]["server"] == "http://offline.invalid"
        assert isinstance(client, preflight.OfflineClient)
        client.calls += 1
        policy = Mock(queue=np.zeros((19, 14)))
        policy.act.return_value = np.zeros(14)
        return policy

    monkeypatch.setattr(preflight.adapters, "build", build)
    with pytest.raises(ValueError, match="initial scene differs"):
        preflight.check_task(plan, task, 9)
    env.step.assert_called_once()
    env.close.assert_called_once()


def test_joint_echo_and_rate_conversion():
    row = dict(registry()["molmoact2"], options={"hz": 30})
    client = preflight.OfflineClient(row, "Pack")
    payload = {
        "instruction": "Pack",
        "state": np.tile(np.r_[np.arange(6), 1.0], 2),
        **{f"{name}_cam": np.full((224, 224, 3), i, np.uint8) for i, name in enumerate(("top", "left", "right"))},
    }
    reply = client("http://offline.invalid/act", payload, 120)
    assert reply["control_hz"] == 30 and reply["actions"].shape == (30, 14)
    actions = preflight.adapters.at_20hz(reply["actions"], 30)
    obs = {"robot_qpos": np.tile(np.arange(6), 2)}
    policy = SimpleNamespace(queue=actions[1:])
    preflight._check_chunk(row, policy, obs, actions[0])
    with pytest.raises(ValueError, match="horizon"):
        preflight._check_chunk({**row, "chunk_ticks": 19}, policy, obs, actions[0])
    with pytest.raises(ValueError, match="instruction"):
        client("", {**payload, "instruction": "Sort"}, 120)
    with pytest.raises(ValueError, match="duplicated"):
        client("", {**payload, "left_cam": payload["right_cam"]}, 120)
    with pytest.raises(ValueError, match="RGB"):
        client("", {**payload, "left_cam": payload["left_cam"][:, :-1]}, 120)
