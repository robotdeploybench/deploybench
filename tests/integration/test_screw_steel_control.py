"""Check the scripted Steel planner on a measured drift, without a CUDA simulation."""

import math

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("mink")

from deploybench.tasks.common.control import tool_quat  # noqa: E402
from deploybench.tasks.screw_sorting.env import CONTROL_DT, make_env  # noqa: E402
from deploybench.tasks.screw_sorting.expert import gap_to_command, make_expert  # noqa: E402

pytestmark = pytest.mark.mujoco


@pytest.mark.parametrize(
    "backend,shifted,allowed",
    [
        ("steel", (0.444, -0.031), False),  # wrist camera would touch the side wall
        ("steel", (0.460, -0.069), True),  # still reachable beyond the servo trim range
        ("steel", (0.440, -0.069), True),  # a smaller move in a clear direction
        ("mujoco", (0.440, -0.069), True),
    ],
)
def test_guard_rolling_screw_descent(backend, shifted, allowed):
    # Steel development seed 0 at 65.5 s. Only the observation changes here.
    # Both backends plan with the same MuJoCo IK and collision model.
    env = make_env()
    try:
        obs, _ = env.reset(0)
        expert = make_expert()
        expert.reset(env, obs)
        env.backend_name = backend
        arm = expert.arms[0]
        arm.target = 2
        initial = (0.432, -0.069)
        obs["screw_pos"][arm.target, :2] = initial
        plan = (-math.pi / 2, math.radians(88), False)
        arm.quat = tool_quat(*plan)
        arm.pos = np.array([*initial, 0.115])
        cfg = expert.config

        def fits(point):
            way = [((*point, z), arm.quat) for z in (cfg.above_z, 0.04, cfg.grasp_z, cfg.lift_z)]
            return expert._reach(arm, way, cfg.open_gap)

        assert fits(initial)
        assert fits(shifted) == allowed
        pick = expert._pick(arm, arm.target, plan)
        next(pick)
        assert arm.state == "above"
        obs["screw_pos"][arm.target, :2] = shifted
        if allowed:
            next(pick)
            assert arm.state == "descend"
        else:
            with pytest.raises(StopIteration) as stopped:
                next(pick)
            assert stopped.value.value is False
            assert arm.state == "above" and arm.pos[2] >= cfg.above_z
        assert arm.grip == pytest.approx(gap_to_command(cfg.open_gap))
    finally:
        env.close()


@pytest.mark.parametrize(
    "backend,crossing,wait", [("steel", True, True), ("steel", False, False), ("mujoco", True, False)]
)
def test_cross_body_descent_yields_to_returning_wrist(backend, crossing, wait):
    """A clear tool path can still bring link 4 into the other arm's link 6."""
    env = make_env()
    try:
        obs, _ = env.reset(0)
        expert = make_expert()
        expert.reset(env, obs)
        env.backend_name = backend
        expert.bin_owner = 0
        arm = expert.arms[1]
        plan = (math.pi / 2, math.radians(88), False)
        arm.quat = tool_quat(*plan)
        arm.pos = np.array([0.436, 0.001 if crossing else -0.001, expert.config.above_z])
        obs["screw_pos"][0, :2] = arm.pos[:2]
        obs["tcp_pos"][arm.index] = arm.pos
        expert._cmd_tcp[arm.name] = (arm.pos, arm.quat)
        pick = expert._pick(arm, 0, plan)
        next(pick)
        if wait:
            assert arm.state == "above" and arm.pos[2] == expert.config.above_z
            expert.bin_owner = None
            next(pick)
        assert arm.state == "descend"
        assert expert.stats()["wait_steps"] == int(wait)
    finally:
        env.close()


@pytest.mark.parametrize("backend,allowed", [("steel", False), ("mujoco", True)])
def test_tilted_pick_checks_housing_clearance_at_far_wall(backend, allowed):
    env = make_env()
    try:
        obs, _ = env.reset(0)
        env.backend_name = backend
        expert = make_expert()
        expert.reset(env, obs)
        cfg = expert.config
        quat = tool_quat(math.pi / 2, math.radians(65))

        def fits(x):
            way = [((x, 0.0627, z), quat) for z in (cfg.above_z, 0.04, cfg.grasp_z, cfg.lift_z)]
            return expert._reach(expert.arms[1], way, cfg.open_gap)

        # The nominal IK pose clears the carton by only 0.3 mm. Moving the
        # pick 4 mm inward gives both solvers enough room for tracking error.
        assert fits(0.5087) == allowed
        assert fits(0.5047)
    finally:
        env.close()


@pytest.mark.parametrize("backend", ["steel", "mujoco"])
def test_cross_body_corner_push_clears_the_opposite_rim(backend):
    env = make_env()
    try:
        obs, _ = env.reset(8)
        env.backend_name = backend
        expert = make_expert()
        expert.reset(env, obs)
        p = np.array([0.515575, 0.091667, 0.00649])
        direction = np.array([expert.bx, expert.by]) - p[:2]
        direction /= np.linalg.norm(direction)
        arm = expert.arms[1]
        pose, (start, end) = expert._plan_short_nudge(arm, p, direction)
        assert end[0] < p[0] < start[0] and end[1] < p[1]
        if backend == "steel":
            assert start[1] == p[1]
        else:
            assert start[1] > p[1]
        assert expert._can_push(arm, start, end, pose)
    finally:
        env.close()


def test_steel_push_cannot_start_outside_carton():
    # Both IK endpoints clear the near wall, but a straight stroke from x=330 mm
    # must pass through the carton to reach the screw at x=364 mm.
    env = make_env()
    try:
        expert = make_expert()
        expert.reset(env, env.reset(0)[0])
        arm = expert.arms[0]
        start, end = np.array([0.330, 0.080]), np.array([0.423, 0.024])
        pose = (math.radians(-120), math.radians(88), False)
        cfg = expert.config
        quat = tool_quat(*pose)
        way = [((*start, cfg.above_z), quat), ((*start, cfg.nudge_z), quat), ((*end, cfg.nudge_z), quat)]
        assert expert._reach(arm, way, 0.0)
        env.backend_name = "steel"
        assert not expert._can_push(arm, start, end, pose)
        inside = np.array([0.385, 0.080])
        assert expert._can_push(arm, inside, end, (math.radians(105), math.radians(75), True))
    finally:
        env.close()


@pytest.mark.parametrize(
    "backend,kind,depth,slow",
    [
        ("steel", 1, 0.009, True),
        ("steel", 1, 0.006, False),
        ("steel", 2, 0.009, False),
        ("mujoco", 1, 0.009, False),
        ("mujoco", 0, 0.009, True),
    ],
)
def test_shallow_transfer_speed(backend, kind, depth, slow):
    """The 20 mm screw can slip from the tips during a Steel wrist turn."""
    env = make_env()
    try:
        obs, _ = env.reset(seed=0)
        expert = make_expert()
        expert.reset(env, obs)
        env.backend_name = backend
        arm = expert.arms[0]
        arm.pos = np.array([expert.bx, expert.by, expert.config.lift_z])
        obs["tcp_pos"][0] = arm.pos
        obs["screw_pos"][0] = arm.pos - [0, 0, depth]
        start = arm.pos.copy()
        expert._cmd_tcp[arm.name] = (start, arm.quat)
        next(expert._place(arm, 0, kind, (0.0, math.pi / 3)))
        assert arm.state == "carry"
        distance = expert.config.carry_speed * CONTROL_DT
        assert np.linalg.norm(arm.pos - start) == pytest.approx(distance * (0.5 if slow else 1.0))
    finally:
        env.close()
