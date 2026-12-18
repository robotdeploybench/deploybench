"""Exercise the XDOF adapter without Isaac-GR00T, CUDA or a display."""

from unittest.mock import Mock, call

import numpy as np
import pytest

from deploybench.cli import main
from deploybench.policies import InvalidCommand
from deploybench.policies.groot.controller import GrootController, joint_targets, observation
from deploybench.policies.groot.runner import GrootModel
from deploybench.runtimes.workers.groot import configure_xdof


def test_relative_wrist_dimensions():
    policy = Mock()
    policy.embodiment_tag.value = "xdof"
    params = {
        "left_wrist_eef": {"dim": np.array(0), "min": np.zeros((40, 9))},
        "right_wrist_eef": {"dim": np.array(9)},
    }
    policy.processor.state_action_processor.norm_params = {"xdof": {"action": params}}
    configure_xdof(policy)
    assert sum(v["dim"].item() for v in params.values()) == 18


def test_observation():
    images = {
        f"video.{k}": np.full((240, 320, 3), i, np.uint8) for i, k in enumerate(("overhead", "wrist_l", "wrist_r"))
    }
    obs = dict(tcp_quat=[[1, 0, 0, 0], [0, 0, 0, 1]], tcp_pos=np.arange(6).reshape(2, 3), robot_qpos=np.arange(14))
    data = observation(
        images,
        {k: v + 3 for k, v in images.items()},
        obs,
        dict(left=slice(0, 6), right=slice(7, 13)),
        [0.25, 1],
        "Pack",
    )
    for i, name in enumerate(("top", "left", "right")):
        frames = data["video"][f"{name}_camera-images-rgb_320_240"]
        assert frames.shape == (1, 2, 240, 320, 3)
        np.testing.assert_array_equal(frames[0, :, 0, 0, 0], [i, i + 3])
    assert data["language"] == {"annotation.task": [["Pack"]]}
    state = data["state"]
    assert all(v.dtype == np.float32 for v in state.values())
    np.testing.assert_array_equal(state["right_joint_pos"], [[np.arange(7, 13)]])
    np.testing.assert_array_equal(state["right_wrist_eef"], [[[3, 4, 5, -1, 0, 0, 0, -1, 0]]])
    assert state["left_gripper_pos"].item() == 0.25


def test_joint_targets():
    actions = dict(
        left_joint_pos=np.ones((1, 40, 6)),
        right_joint_pos=np.full((1, 40, 6), 2),
        left_gripper_pos=np.zeros((1, 40, 1)),
        right_gripper_pos=np.ones((1, 40, 1)),
    )
    ticks = GrootController.unpack_actions(joint_targets(actions))
    assert ticks.shape == (27, 14)
    np.testing.assert_allclose(ticks[-1], [1] * 6 + [1] + [2] * 6 + [-1])
    actions["left_joint_pos"] = np.zeros((1, 39, 6))
    with pytest.raises(InvalidCommand, match="left_joint_pos"):
        joint_targets(actions)


def test_seed_only_on_first_request_per_episode():
    channel = Mock()
    channel.recv.return_value = "revision"
    model = GrootModel(channel, "checkpoint")
    model.reset(3)
    model.predict({})
    model.predict({})
    model.reset(4)
    model.predict({})
    assert channel.send.call_args_list == [call((3, {})), call((None, {})), call((4, {}))]


@pytest.mark.parametrize(
    "options", [["--device", "cpu"], ["--horizon", "28"], ["--checkpoint", " "], ["--revision", " "]]
)
def test_invalid_options(options, monkeypatch):
    monkeypatch.setenv("MUJOCO_GL", "egl")
    with pytest.raises(SystemExit, match="2"):
        main(["groot", "--prompt", "Pack", "--out", "unused", *options])
