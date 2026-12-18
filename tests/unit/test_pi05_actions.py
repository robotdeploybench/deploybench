from unittest.mock import Mock

import numpy as np
import pytest

from deploybench.cli import main
from deploybench.policies.pi05.controller import Pi05Controller
from deploybench.policies.pi05.model import Pi05Model


@pytest.mark.parametrize("include_right", [True, False])
def test_openpi_observation_and_seed(include_right):
    channel = Mock()
    channel.recv.side_effect = [(50, 32), np.zeros((50, 14)), np.zeros((50, 14))]
    model = Pi05Model(channel)
    frame = np.arange(60, dtype=np.uint8).reshape(4, 5, 3)
    images = {"video.overhead": frame, "video.wrist_l": frame + 1}
    if include_right:
        images["video.wrist_r"] = frame + 2
    state = np.arange(14, dtype=np.float32)
    for _ in range(2):
        model.reset(7)
        model.predict(images, state, "Pack")
    (obs, noise), (_, repeated) = [call.args[0] for call in channel.send.call_args_list]
    assert noise.shape == (50, 32)
    np.testing.assert_array_equal(noise, repeated)
    assert obs["prompt"] == "Pack"
    np.testing.assert_array_equal(obs["state"], state)
    views = obs["images"]
    np.testing.assert_array_equal(views["cam_high"], frame.transpose(2, 0, 1))
    np.testing.assert_array_equal(views["cam_left_wrist"], frame.transpose(2, 0, 1) + 1)
    assert ("cam_right_wrist" in views) == include_right
    if include_right:
        np.testing.assert_array_equal(views["cam_right_wrist"], frame.transpose(2, 0, 1) + 2)


def test_pi05_timing():
    actions = np.zeros((50, 14))
    actions[:, 0] = np.arange(1, 51)
    actions[:, 6] = 1.01
    ticks = Pi05Controller.unpack_actions(actions)
    assert ticks.shape == (20, 14)
    np.testing.assert_allclose(ticks[:, 0], np.arange(1, 21) * 2.5)
    np.testing.assert_allclose(ticks[:, 6], -1)
    np.testing.assert_allclose(ticks[:, 13], 1)


@pytest.mark.parametrize("args", [["--device", "cpu"], ["--horizon", "21"], ["--horizon", "0"]])
def test_pi05_invalid_options(args):
    with pytest.raises(SystemExit, match="2"):
        main(["pi05", "--prompt", "Pack", "--out", "unused", *args])
