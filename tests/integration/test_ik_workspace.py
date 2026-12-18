"""The DAQP workspace must reproduce a freshly built Mink problem at every command."""

import numpy as np
import pytest

pytestmark = pytest.mark.mujoco
pytest.importorskip("mujoco")
mink = pytest.importorskip("mink")

from deploybench.embodiments.catalog import get, ids, workcell_ids  # noqa: E402
from deploybench.sim.ik import ArmIK  # noqa: E402


def _reference(ik, q, targets):
    # Reinstall targets with Mink's public constructors, including omitted arms.
    # Use the configuration prepared by ArmIK.solve.
    for arm, task in ik._frame_tasks.items():
        if targets.get(arm) is None:
            task.set_target_from_configuration(ik.configuration)
        else:
            pos, quat = targets[arm]
            task.set_target(mink.SE3.from_rotation_and_translation(mink.SO3(quat / np.linalg.norm(quat)), pos))
    try:
        v = mink.solve_ik(
            ik.configuration,
            ik._tasks,
            ik.dt,
            "daqp",
            damping=ik.damping,
            limits=ik._limits,
            constraints=ik._constraints,
        )
        dq = np.clip(v[ik._dadr] * ik.dt, -ik.max_step, ik.max_step)
    except mink.NoSolutionFound:
        dq = np.zeros_like(q)
    q_next = np.clip(np.clip(q, ik.lower, ik.upper) + dq, ik.lower, ik.upper)
    return np.clip(q_next, q - ik.max_step, q + ik.max_step)


@pytest.mark.parametrize("card", ids() + workcell_ids())
def test_exact_ik_against_mink(card):
    ik = ArmIK(get(card), dt_control=0.05, posture_cost=0.002, lm_damping=0.9)
    poses = ik.tcp_poses(ik.home)
    rng = np.random.default_rng(7)
    q = ik.home.copy()
    for i in range(50):
        if i in (20, 40):
            # A measurement outside the limit still obeys the speed cap.
            bound = ik.upper if i == 20 else ik.lower
            j = np.flatnonzero(np.isfinite(bound))[0]
            q[j] = bound[j] + (0.4 if i == 20 else -0.4)
        targets = {
            arm: (p + rng.normal(0, 0.06, 3), quat + rng.normal(0, 0.18, 4))
            for k, (arm, (p, quat)) in enumerate(poses.items())
            if i % (k + 3)
        }
        command = ik.solve(q, targets)
        np.testing.assert_array_equal(command, _reference(ik, q, targets))
        q = command
    assert ik._workspace is not None
