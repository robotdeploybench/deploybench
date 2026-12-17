"""Check the scripted YAM pair throughout a full batch, including contacts between control ticks."""

from __future__ import annotations

import pytest

pytest.importorskip("mujoco")
pytest.importorskip("mink")

from deploybench.tasks.screw_sorting.env import CONTROL_DT, make_env  # noqa: E402
from deploybench.tasks.screw_sorting.expert import make_expert  # noqa: E402
from deploybench.tasks.screw_sorting.protocol import PROTOCOL  # noqa: E402

pytestmark = [pytest.mark.mujoco, pytest.mark.slow]


@pytest.mark.parametrize("seed", [0, 101, 300])
def test_expert_sorts_without_arm_or_camera_contacts(seed):
    env = make_env()
    try:
        obs, _ = env.reset(seed)
        expert = make_expert()
        expert.reset(env, obs)
        model, data = env.sim.model, env.sim.data
        bodies = [model.body(i).name for i in model.geom_bodyid]
        jaws = [{f"robot/{arm}/left_pad", f"robot/{arm}/right_pad"} for arm in env.arm_names]
        step = env.sim.step
        substeps = 0

        def watched(n=1):
            nonlocal substeps
            for _ in range(n):
                step(1)
                substeps += 1
                for contact in data.contact:
                    if contact.exclude:
                        continue
                    a, b = (bodies[g] for g in contact.geom)
                    if not a.startswith("robot/"):
                        a, b = b, a
                    if not a.startswith("robot/") or {a, b} in jaws:
                        continue
                    # Only the fingers and pads may touch a part, carton or bin.
                    assert a.endswith(("_finger", "_pad")) and b.startswith(("screw_", "box/", "bin/")), (
                        substeps * env.sim.dt,
                        expert.state,
                        a,
                        b,
                        contact.dist,
                    )

        env.sim.step = watched
        for _ in range(round(PROTOCOL["session_s"] / CONTROL_DT)):
            obs, *_ = env.step(expert.act(obs))
        assert substeps == round(PROTOCOL["session_s"] / env.sim.dt)
        assert expert.stats()["stalls"] == 0
        assert env.process.counts["correct"] == env.cfg.screws.n_batch
    finally:
        env.close()


def test_expert_picks_the_upper_screw_in_a_crossed_pair_first():
    import math

    import numpy as np

    from deploybench.tasks._control_utils import quat_mul
    from deploybench.tasks.screw_sorting.config import ScrewConfig, ScrewSortingConfig

    env = make_env(task_cfg=ScrewSortingConfig(screws=ScrewConfig(batch_per_type=1)))
    try:
        obs, _ = env.reset(0)
        ids = np.flatnonzero(obs["screw_active"])
        cx, cy = env.cfg.box_centre
        poses = ((-0.05, 0.055, 0.008, 0), (0, 0, 0.012, math.pi / 2), (0, 0, 0.007, 0))
        for i, (dx, dy, z, yaw) in zip(ids, poses, strict=True):
            q = quat_mul(
                np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]),
                np.array([2**-0.5, 0, 2**-0.5, 0]),
            )
            env.sim.set_body_pose(env.scene.screws[i], np.array([cx + dx, cy + dy, z]), q)
        for _ in range(18):
            obs, *_ = env.step(None)
        crossing = {env.scene.screws[i] for i in ids[1:]}
        assert any(set(pair) == crossing for pair in env.sim.contacts())
        expert = make_expert()
        expert.reset(env, obs)
        first = None
        for _ in range(round(40 / CONTROL_DT)):
            obs, _, done, _, _ = env.step(expert.act(obs))
            if first is None:
                first = next((a.target for a in expert.arms if a.target in ids[1:]), None)
            if done:
                break
        assert first == ids[1]
        assert done and env.process.counts["correct"] == 3
    finally:
        env.close()
