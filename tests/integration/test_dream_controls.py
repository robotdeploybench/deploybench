"""Offline Dream protocol and kinematics checks. No credentials or network required."""

from unittest.mock import Mock, patch

import numpy as np
import pytest

pytest.importorskip("dream")
pytest.importorskip("mujoco")
pytest.importorskip("mink")
from dream.client import PolicyClient
from dream.transport import encode
from dream_ik.decode import rot6d_to_mat

from deploybench.core.registry import build
from deploybench.embodiments.catalog import ids_for_task
from deploybench.policies.dream1.controller import DreamController
from deploybench.tasks.common.control import quat_matrix

pytestmark = [pytest.mark.mujoco, pytest.mark.slow]
CASES = [
    (task, robot)
    for task in ("BoxFolding-v0", "BoxPacking-v0", "CamshaftTending-v0", "ArtichokeLoading-v0", "ScrewSorting-v0")
    for robot in ids_for_task(task)
]


@pytest.mark.parametrize("task,robot", CASES)
def test_dream_controls(task, robot, monkeypatch):
    monkeypatch.setenv("MUJOCO_GL", "egl")
    env = build(task, robot=robot)
    try:
        obs, _ = env.reset(seed=0)
        client = Mock()
        ctrl = DreamController(client, "dreamlabs/dream-1-beta", "test")
        ctrl.reset(env, obs)
        config = client.policy.call_args.args[0]
        if robot == "i2rt_yam_bimanual":
            q = obs["robot_qpos"].reshape(2, 6)
            client.get_action.return_value = {"q_l_chunk": [[*q[0] + 0.01, 1]], "q_r_chunk": [[*q[1] - 0.01, 0]]}
            with (
                patch.object(env.ik, "solve", side_effect=AssertionError),
                patch.object(env.ik, "tcp_poses", side_effect=AssertionError),
            ):
                action = ctrl.act(obs)
                env.step(action)
            np.testing.assert_allclose(env._q_cmd, env.ik.limit_targets(q.ravel(), np.r_[q[0] + 0.01, q[1] - 0.01]))
            np.testing.assert_array_equal(env._gripper_cmd, [-1, 1])
            return
        assert config["robot"] == "other_embodiment" and "ik" not in config
        assert env.control_mode == "eef_abs_pose"
        sdk = PolicyClient(session_config={k: config[k] for k in ("checkpoint", "robot", "embodiment")}, strict=True)

        def echo():
            frames, state = client.set_observation.call_args.args
            assert set(frames) == {"video.overhead", "video.wrist_l", "video.wrist_r"}
            payload = {**state, **{k: [v] for k, v in frames.items()}}
            parts = {}
            for i, side in enumerate(env.arm_names):
                key = f"state.{side}_"
                assert state[key + "arm"] == [0.0] * 6
                assert 0 <= state[key + "grip"][0] <= 1
                rot = ctrl.frames.rotations[i] @ rot6d_to_mat(np.array(state[key + "eef_rot6"]))
                tcp = quat_matrix(obs["tcp_quat"][i])
                np.testing.assert_allclose(rot[:, 0], tcp[:, 1], atol=1e-8)
                np.testing.assert_allclose(rot[:, 2], tcp[:, 2], atol=1e-8)
                xyz = state[key + "eef_xyz"]
                parts[f"action.{side}_eef_xyz"] = [xyz, np.array(xyz) + [0.005, 0, 0]]
                parts[f"action.{side}_eef_rot6"] = [state[key + "eef_rot6"]] * 2
                parts[f"action.{side}_grip"] = [1 - i, i]
            response = {"status": {"code": "DA-0000"}, "actions": {"per_key": parts}}
            with patch.object(sdk._transport, "request", return_value=response) as send:
                reply = sdk.get_action(payload)
                request = send.call_args.args[0]
                assert request["observation"]["embodiment"] == "other_embodiment"
                assert encode(request)
                return reply

        client.get_action.side_effect = echo
        first = ctrl.act(obs)
        assert first.shape == (16,)
        for i, row in enumerate(first.reshape(2, 8)):
            np.testing.assert_allclose(row[:3], obs["tcp_pos"][i], atol=1e-8)
            np.testing.assert_allclose(quat_matrix(row[3:7]), quat_matrix(obs["tcp_quat"][i]), atol=1e-8)
        with patch.object(env.ik, "solve", wraps=env.ik.solve) as solve:
            next_obs, *_ = env.step(first)
            assert solve.call_count == 1
        second = ctrl.act(next_obs)
        for i, row in enumerate(second.reshape(2, 8)):
            np.testing.assert_allclose(row[:3], obs["tcp_pos"][i] + 0.005 * ctrl.frames.rotations[i, :, 0], atol=1e-8)
        np.testing.assert_array_equal(second[7::8], [1, -1])
        env.step(second)
        assert client.get_action.call_count == 1
    finally:
        env.close()
