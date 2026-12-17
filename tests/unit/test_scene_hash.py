"""A matched pose alone does not establish equal workcell conditions."""

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from deploybench.evaluation import scene
from deploybench.evaluation.design import RULES
from deploybench.evaluation.orders import preview_config
from deploybench.evaluation.session import Tracked, scene_hash


@pytest.fixture
def line(monkeypatch):
    # Only the native MuJoCo state vector needs a simulator.
    monkeypatch.setattr(scene, "_integration_state", lambda sim: sim.data.state)
    task = "CamshaftTending-v0"
    options = SimpleNamespace(timestep=0.005, gravity=np.array([0, 0, -9.81]), integrator=0, solver=1, iterations=10)
    model = SimpleNamespace(opt=options, **{key: np.ones(2) for key in scene._PHYSICS})
    process = SimpleNamespace(
        time=0.0,
        active=np.ones(10, bool),
        counts={"loaded": 0},
        rng=np.random.default_rng(8),
        rack_stock=np.arange(10).reshape(2, 5),
        _source_rack=np.repeat([0, 1], 5),
        _v=0.025,
        _cross_seen=np.zeros(3),
        _wrap_seen=np.zeros(3),
        loaded_by_rack=[0, 0],
    )
    return SimpleNamespace(
        task_id=task,
        control_mode="eef_abs_pose",
        sim=SimpleNamespace(model=model, data=SimpleNamespace(state=np.zeros(10), tree_asleep=np.zeros(2))),
        process=process,
        cfg=preview_config(task),
        _q_cmd=np.zeros(12),
        _gripper_cmd=-np.ones(2),
    )


def test_equivalent_resets_match_across_action_modes(line):
    other = deepcopy(line)
    other.control_mode = "joint_pos"
    assert scene_hash(line) == scene_hash(other)
    other.process.rng.random()
    assert scene_hash(line) != scene_hash(other)


def test_same_pose_does_not_mask_changed_physics_or_schedule(line):
    expected = scene_hash(line)
    for field in ("geom_friction", "body_mass", "actuator_gainprm"):
        other = deepcopy(line)
        getattr(other.sim.model, field)[0] = np.nextafter(1.0, 2.0)
        assert scene_hash(other) != expected
    line.cfg.line.period_s += 0.01
    assert scene_hash(line) != expected


def test_nonfinite_simulator_state_has_no_valid_hash(line):
    line.sim.data.state[0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        scene_hash(line)


def test_mismatched_carrier_phase_fails_before_policy_reset(line):
    job = dict(task=line.task_id, model="molmoact2", seed=8)
    plan = dict(
        profile="calibration",
        rules=RULES,
        tasks={line.task_id: {"seconds": 180}},
        models={job["model"]: {"control_mode": "joint_pos"}},
    )
    policy = Mock()
    controller = Tracked(policy, plan, job, expected_scene=scene_hash(line))
    line.process._cross_seen[0] += 1
    with pytest.raises(ValueError, match="initial scene differs"):
        controller.reset(line, {})
    policy.reset.assert_not_called()
