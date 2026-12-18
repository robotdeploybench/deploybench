"""Action semantics, limits, Gym and Inspect across six- and seven-axis arms."""

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("mink")

from deploybench.core.registry import build
from deploybench.tasks.common.control import quat_matrix

pytestmark = [pytest.mark.mujoco, pytest.mark.slow]


@pytest.mark.parametrize("robot", ["i2rt_yam_bimanual", "franka_fr3_duo_robotiq2f85"])
def test_modes(robot):
    from unittest.mock import patch

    env = build("BoxPacking-v0", robot=robot, control_mode="joint_pos")
    try:
        obs, _ = env.reset(seed=0)
        q = obs["robot_qpos_cmd"].copy()
        action = env.hold_action()
        assert len(action) == len(q) + 2
        rows = action.reshape(2, -1)
        np.testing.assert_allclose(rows[:, :-1].ravel(), q)
        rows[:, :-1] = 100.0
        rows[:, -1] = [1, -1]
        env.step(action)
        assert np.all(abs(env._q_cmd - q) <= env.ik.max_step + 1e-12)
        assert np.all(env._q_cmd <= env.ik.upper + 1e-12)
        np.testing.assert_array_equal(env._gripper_cmd, [1, -1])
        env.set_control_mode("eef_delta_pose")
        delta = env.hold_action()
        assert len(delta) == 14
        delta[:6] = [0.001, -0.002, 0.003, 0, 0, np.pi / 2]
        p, r = env.tcp_poses()["left"]
        with patch.object(env.ik, "solve", return_value=env._q_cmd) as solve:
            env.step(delta)
            pos, quat = solve.call_args.args[1]["left"]
            np.testing.assert_allclose(env._mount_pos + env._mount_rot @ pos, p + delta[:3], atol=1e-9)
            rz = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
            np.testing.assert_allclose(env._mount_rot @ quat_matrix(quat), rz @ quat_matrix(r), atol=1e-9)
        env.set_control_mode("eef_abs_pose")
        assert env.hold_action().shape == (16,)
        with pytest.raises(ValueError):
            env.step(delta)
        with pytest.raises(ValueError):
            env.set_control_mode("unspecified")
    finally:
        env.close()


@pytest.mark.parametrize("mode", ["eef_abs_pose", "eef_delta_pose", "joint_pos"])
@pytest.mark.parametrize("robot", ["aloha_bimanual", "i2rt_yam_bimanual"])
def test_gym_and_inspect(mode, tmp_path, robot):
    pytest.importorskip("gymnasium")
    pytest.importorskip("inspect_robots")
    from inspect_robots.types import Action

    from deploybench.agents.openrouter import LLMAgent
    from deploybench.cli import verify_run
    from deploybench.integrations.gymnasium import make
    from deploybench.integrations.inspect_robots.bridge import NativeEmbodiment

    task = "BoxFolding-v0"
    gym = make(task, robot=robot, allow_development=True, control_mode=mode)
    try:
        gym.reset(seed=0)
        hold = gym.hold_action()
        assert gym.action_space.contains(hold)
        expected = gym.step(hold)[0]
    finally:
        gym.close()
    bridge = NativeEmbodiment(LLMAgent(task_id=task), tmp_path, robot=robot, seconds=0.05, control_mode=mode)
    try:
        bridge.reset(bridge.task([0]).scenes[0], seed=0)
        space = bridge.info.action_space
        assert space.semantics.control_mode == mode
        values = np.r_[hold, 1] if mode == "eef_abs_pose" else hold
        assert values.shape == space.shape
        result = bridge.step(Action(values))
        np.testing.assert_allclose(result.observation.state["robot_qpos"], expected["robot_qpos"], atol=1e-8)
        assert verify_run(bridge.path)[0]
    finally:
        bridge.close()
