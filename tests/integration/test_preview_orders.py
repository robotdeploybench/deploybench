"""Offline work-order checks with real physics, no provider or learned policies."""

import json

import pytest

from deploybench.core.observations import YAM_CAMERAS
from deploybench.core.registry import make
from deploybench.evaluation.design import (
    CALIBRATION_SECONDS,
    CALIBRATION_SEEDS,
    ROBOT,
    SEEDS,
    TASKS,
    design,
    preview_rules,
    preview_seconds,
)
from deploybench.evaluation.export import score
from deploybench.evaluation.orders import check_stock, preview_config, preview_expert, progress, target
from deploybench.evaluation.protocol import OrderMonitor, outcome
from deploybench.evaluation.scene import scene_hash
from deploybench.tasks.common.runner import HoldController

pytest.importorskip("mujoco")
pytest.importorskip("mink")
pytestmark = [pytest.mark.mujoco, pytest.mark.slow]


def _check_views(env):
    frames = [env.render(name, 160, 120) for name in YAM_CAMERAS.values()]
    assert all(f.shape == (120, 160, 3) and f.std() > 1 for f in frames)
    assert len({f.tobytes() for f in frames}) == 3


@pytest.mark.parametrize("seed", [*SEEDS, *CALIBRATION_SEEDS], ids=lambda seed: f"seed_{seed}")
@pytest.mark.parametrize("task", TASKS)
def test_held_and_completed_orders(task, seed):
    """A static robot earns zero. The reference must do the whole order on each scene."""
    seconds = preview_seconds(task) if seed in SEEDS else CALIBRATION_SECONDS
    rules = preview_rules() if seed in SEEDS else design(["gpt-6.3-astra"], dict(profile="calibration"))["rules"]
    condition = {"seconds": seconds, "target": target(task)}
    initial = None
    env = make(task, allow_development=True, robot=ROBOT, task_cfg=preview_config(task, seconds))
    try:
        for hold in (True, False):
            ctrl = HoldController() if hold else preview_expert(task)
            monitor = OrderMonitor(task, rules, seconds)
            obs, _ = env.reset(seed=seed)
            check_stock(task, env)
            if hold:
                initial = scene_hash(env)
            else:
                assert scene_hash(env) == initial
            ctrl.reset(env, obs)
            assert progress(task, env).units == 0
            for step in range(monitor.limit):
                if not hold and step % 200 == 0:
                    _check_views(env)
                obs, _, _, _, _ = env.step(ctrl.act(obs))
                if monitor(env, obs):
                    break
            end = dict(steps=step + 1, sim_s=env.process.time, controller_stats={"order": monitor.result()})
            result = outcome(condition, end)
            if task == "BoxFolding-v0":
                assert result["task_progress"] == (0 if hold else 100)
                if not hold:
                    assert len(monitor.result()["fold_milestones"]) == 13
            if hold:
                assert (monitor.reason, monitor.units) == ("stall", 0), seed
                assert result["charged_s"] == seconds and result["session_units_per_min"] == 0
            else:
                _check_views(env)
                assert (monitor.reason, monitor.units) == ("complete", target(task)), seed
                row = dict(model="expert", task=task, seed=seed, run_id=f"{task}-{seed}", scene_hash=initial, **result)
                if task == "CamshaftTending-v0":
                    assert env.process.loaded_by_rack == [5, 5]
                    assert env.process.counts["supplied"] == 10
                if task == "BoxPacking-v0":
                    snap = env.process.snapshot()
                    assert snap.active.sum() == 12 and (snap.layer[snap.active] == 0).all()
    finally:
        env.close()

    assert row["success"] and row["completion_rate"] == 100
    if seed in SEEDS:
        _, scores = score({}, [row], seeds=[seed])
        reference = next(r for r in scores if r["task"] == task)
        assert reference["tsr"] == reference["cr"] == reference["nt"] == 100
    label = "YAM5_REFERENCE" if seed in SEEDS else "YAM5_CALIBRATION"
    print(label, json.dumps([row], allow_nan=False), flush=True)
