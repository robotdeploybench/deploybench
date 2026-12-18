import numpy as np
import pytest

pytest.importorskip("mujoco")
from deploybench.analysis.compatibility import reach  # noqa: E402
from deploybench.core.registry import build  # noqa: E402

pytestmark = pytest.mark.mujoco


def test_reach_is_diagnostic_only():
    env = build("BoxPacking-v0")
    try:
        env.reset(seed=0)
        actions = np.stack([env.hold_action()] * 2)
        actions[1, 0] = 10
        q = env.sim.data.qpos.copy()
        near, far = reach(env, actions)
        assert near["mm"] < 5 and near["deg"] < 5
        assert far["mm"] > 1000
        np.testing.assert_array_equal(env.sim.data.qpos, q)
    finally:
        env.close()
