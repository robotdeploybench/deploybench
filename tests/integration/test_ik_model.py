"""The lightweight IK model must give exactly the full robot's commands."""

import numpy as np
import pytest

pytestmark = pytest.mark.mujoco
pytest.importorskip("mujoco")
pytest.importorskip("mink")

from deploybench.embodiments import catalog  # noqa: E402
from deploybench.embodiments.build import robot_spec  # noqa: E402
from deploybench.sim import ik  # noqa: E402


@pytest.mark.parametrize("card", catalog.ids() + catalog.workcell_ids())
def test_ik_matches_full_robot(card, monkeypatch):
    emb = catalog.get(card)
    controller = ik.ArmIK(emb)
    monkeypatch.setattr(ik, "_ik_model", lambda robot: robot_spec(robot).compile())
    reference = ik.ArmIK(emb)
    if card == catalog.I2RT_YAM_BIMANUAL.id:
        # All YAM meshes are visual. The full robot must still have them.
        assert controller.model.nmesh == 0 < reference.model.nmesh

    rng = np.random.default_rng(7)
    q = reference.home.copy()
    for _ in range(10):
        current, expected = controller.tcp_poses(q), reference.tcp_poses(q)
        targets = {}
        for arm, (pos, quat) in expected.items():
            np.testing.assert_array_equal(current[arm][0], pos)
            np.testing.assert_array_equal(current[arm][1], quat)
            targets[arm] = pos + rng.normal(0, 0.06, 3), quat + rng.normal(0, 0.18, 4)
        command = controller.solve(q, targets)
        q = reference.solve(q, targets)
        np.testing.assert_array_equal(command, q)
