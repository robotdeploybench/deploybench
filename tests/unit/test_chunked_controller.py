"""A different robot must not inherit YAM's joint layout, camera names or tick rate."""

from unittest.mock import Mock

import numpy as np

from deploybench.embodiments.control import JointControl
from deploybench.policies.chunked import ChunkedController


class SingleAxis(JointControl):
    cameras = {"front": "scene"}

    def __init__(self, env, *, optional_wrists=False):
        env.set_control_mode("joint_pos")

    def state(self, obs):
        return obs["angle"].copy()

    @staticmethod
    def targets(rows, hz):
        assert hz == 10
        return np.deg2rad(rows)


class ExampleController(ChunkedController):
    control = SingleAxis
    weights = "example"
    version = "1"
    action_hz = 10
    image_size = (3, 2)


def test_robot_binding_and_queue_are_recreated_on_reset():
    env = Mock()
    env.render.return_value = np.zeros((2, 3, 3), dtype=np.uint8)
    model = Mock()
    model.predict.side_effect = [[[90], [45], [30]], [[0], [90]], [[180]]]
    ctrl = ExampleController(model, "turn", horizon=2)
    obs = {"angle": np.array([45])}
    ctrl.reset(env, obs)
    np.testing.assert_allclose(ctrl.act(obs), [np.pi / 2])
    np.testing.assert_allclose(ctrl.act(obs), [np.pi / 4])
    env.render.assert_called_once_with("scene", 3, 2)
    images, state, prompt = model.predict.call_args.args
    assert list(images) == ["video.front"] and prompt == "turn"
    np.testing.assert_array_equal(state, [45])
    np.testing.assert_allclose(ctrl.act(obs), [0])
    assert ctrl.stats == {"chunks": 2, "rows": 3}
    ctrl.reset(env, obs)
    np.testing.assert_allclose(ctrl.act(obs), [np.pi])
    assert ctrl.stats == {"chunks": 1, "rows": 1}
