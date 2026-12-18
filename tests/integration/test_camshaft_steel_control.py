"""Deterministic controller checks at a blocked shaft, without requiring CUDA."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("mink")

from deploybench.tasks.camshaft.env import CONTROL_DT  # noqa: E402
from deploybench.tasks.camshaft.expert import ScriptedExpert, _Arm  # noqa: E402

pytestmark = pytest.mark.mujoco


def _lift_at_timeout(backend, clearance=0.011):
    """A vertical collar-down shaft with its lower end just above the socket floor."""
    tcp = np.array([0.452, -0.720, 0.190])
    quat = np.array([1.0, 0.0, 0.0, 0.0])
    axis_down = np.array([1.0, 0.0, 1.0, 0.0]) / np.sqrt(2.0)
    snap = SimpleNamespace(pos=[tcp.copy()], quat=[axis_down])
    process = SimpleNamespace(
        rack_down_sign=lambda _: 1,
        foot_dist=lambda *_: 0.24,
        socket_foot=lambda *_: tcp - np.array([0, 0, 0.24 + clearance]),
    )
    ctrl = ScriptedExpert()
    ctrl.env = SimpleNamespace(
        process=process, backend_name=backend, control_dt=CONTROL_DT, _grippers=[("jaw", (0.04, 0.0))]
    )
    ctrl.t = 4.05
    ctrl.cooldown = {}
    arm = _Arm(0, "right", -1, 1, False)
    arm.state = "lift"
    arm.target = arm.socket = 0
    arm.pos = arm.waypoint = np.array([0.450, -0.717, 0.238])
    arm.sag[2] = 0.078
    arm.quat = arm.goal_quat = quat.copy()
    obs = {"tcp_pos": [tcp], "tcp_quat": [quat]}
    ctrl._step_arm(arm, obs, snap)
    return ctrl, arm, obs, snap


def test_steel_lift_abort_removes_stored_tracking_error_before_withdrawal():
    ctrl, arm, obs, snap = _lift_at_timeout("steel")
    assert ctrl.stats()["abort_lift"] == 1
    assert arm.state == "backout" and arm.target == -1
    np.testing.assert_array_equal(arm.pos, obs["tcp_pos"][0])
    assert np.all(arm.sag == 0) and np.all(arm.vel == 0)
    assert arm.grip < 0
    # Hold measured TCP back to simulate lag even after the command reaches the opening.
    for _ in range(15):
        ctrl._step_arm(arm, obs, snap)
        assert arm.state == "backout"
        assert arm.pos[2] == obs["tcp_pos"][0][2]
    assert arm.pos[1] > -ctrl.config.front_y
    obs["tcp_pos"][0] = arm.pos.copy()
    ctrl._step_arm(arm, obs, snap)
    assert arm.state == "idle"


def test_mujoco_lift_abort_retains_original_retreat():
    _, arm, _, _ = _lift_at_timeout("mujoco")
    assert arm.state == "retreat"
    assert arm.sag[2] == 0.078


def test_steel_clear_lift_keeps_normal_pull_even_at_timeout():
    ctrl, arm, _, _ = _lift_at_timeout("steel", clearance=0.036)
    assert arm.state == "pull" and arm.target == 0
    assert "abort_lift" not in ctrl.stats()


def test_parked_panda_waits_for_opposing_shaft_to_clear():
    from deploybench.embodiments.catalog import PANDA_PAIR
    from deploybench.tasks.camshaft.env import make_env

    env = make_env(robot=PANDA_PAIR.id)
    try:
        obs, _ = env.reset(seed=0)
        ctrl = ScriptedExpert()
        ctrl.reset(env, obs)
        arm, carrying = ctrl.arms
        snap = env.process.snapshot()
        ctrl._owner = carrying
        carrying.state = "turn"
        start = arm.pos.copy()
        ctrl._step_arm(arm, obs, snap)
        assert arm.state == "idle" and arm.target == -1
        np.testing.assert_array_equal(arm.pos, start)

        carrying.state = "carry"
        ctrl._step_arm(arm, obs, snap)
        assert arm.state == "approach" and arm.target >= 0
    finally:
        env.close()


def test_refill_before_withdrawal_still_yields_the_line():
    """A full rack can appear before idle, bypassing the empty-rack parking path."""
    from deploybench.embodiments.catalog import PANDA_PAIR
    from deploybench.tasks.camshaft.env import make_env

    env = make_env(robot=PANDA_PAIR.id)
    try:
        obs, _ = env.reset(seed=0)
        ctrl = ScriptedExpert()
        ctrl.reset(env, obs)
        arm, other = ctrl.arms
        ctrl._owner = arm
        other.state = "turn"
        ctrl._step_arm(arm, obs, env.process.snapshot())
        assert arm.state == "park" and arm.target == -1
        assert [step[0] for step in arm.route] == ["joint", "free"]
    finally:
        env.close()
