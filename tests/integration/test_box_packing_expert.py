"""Physical clearance and packing progress of the two-arm BoxPacking-v0 expert."""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("MUJOCO_GL", "egl")
mujoco = pytest.importorskip("mujoco")
pytest.importorskip("mink")

from deploybench.tasks.box_packing.env import CONTROL_DT, make_env  # noqa: E402
from deploybench.tasks.box_packing.expert import make_expert  # noqa: E402


@pytest.mark.mujoco
@pytest.mark.slow
def test_expert_fills_carton_without_touching_walls_or_other_arm():
    env = make_env()
    try:
        obs, _ = env.reset(seed=0)
        expert = make_expert()
        expert.reset(env, obs)
        model, data = env.sim.model, env.sim.data
        bodies = [model.body(i).name for i in model.geom_bodyid]
        housings = [model.geom(f"robot/{arm}/gripper_housing").id for arm in env.arm_names]
        walls = [model.geom(f"carton/wall_y{i}").id for i in (0, 1)]
        step = env.sim.step
        touched = set()

        def check_substeps(n: int = 1) -> None:
            # The wrist can graze the wall and clear it again within one 50 ms control period.
            for _ in range(n):
                step(1)
                for contact in data.contact:
                    if contact.exclude:
                        continue
                    a, b = bodies[contact.geom1], bodies[contact.geom2]
                    if b.startswith("robot/"):
                        a, b = b, a
                    if a.startswith("robot/"):
                        assert a.endswith(("_pad", "_finger")) and b.startswith("box_"), (data.time, a, b)
                        touched.add(b)
                for housing in housings:
                    for wall in walls:
                        gap = mujoco.mj_geomDistance(model, data, housing, wall, 0.01, None)
                        assert gap > 0.001, (data.time, model.geom(housing).name, gap)

        env.sim.step = check_substeps
        packed = set()
        for _ in range(round(150.0 / CONTROL_DT)):
            obs, _, done, _, info = env.step(expert.act(obs))
            packed.update(event["art"] for event in info["events"] if event["type"] == "packed")
            if done:
                break
        assert done and len(packed) == obs["carton_count"] == env.cfg.carton.capacity
        assert touched == {env.scene.boxes[i] for i in packed}
        assert env.process.snapshot().valid.sum() == env.cfg.carton.capacity
        counts = env.process.counts
        assert counts["unpacked"] == counts["rework"] == counts["spilled"] == counts["dropped"] == 0
    finally:
        env.close()


@pytest.mark.mujoco
def test_recovery_can_reuse_the_final_slot_and_does_not_follow_a_parked_stray():
    import numpy as np

    env = make_env()
    try:
        obs, _ = env.reset(0)
        expert = make_expert()
        expert.reset(env, obs)
        arm = expert.arms[0]
        snap = env.process.snapshot()
        for layer in range(env.cfg.carton.layers):
            for k in range(env.cfg.carton.cols):
                i = layer * env.cfg.carton.cols + k
                snap.in_carton[i] = True
                snap.pos[i] = env.cfg.carton_slot(0, k, layer)
        assert arm._free_slot(snap) is None
        assert arm._free_slot(snap, lifting=i) == (layer, k)

        arm.state, arm.box = "align", i
        arm.cmd_pos = obs["tcp_pos"][0].copy()
        snap.active[i] = False
        snap.pos[i] = env.scene.bindings.park_slots[i]
        target, _, _ = arm.act(obs, snap, 1.0)
        assert arm.state == "abort"
        np.testing.assert_array_equal(target, obs["tcp_pos"][0])
    finally:
        env.close()


@pytest.mark.mujoco
@pytest.mark.slow
@pytest.mark.parametrize("seed", [3, 6])
def test_fr3_finishes_without_linkage_contact_or_rework(tmp_path, seed):
    """A neighbour used to jam the bottom pick, or the wrist hit the carton on recovery."""
    from deploybench.cli import verify_run
    from deploybench.core.results import read_run
    from deploybench.embodiments.catalog import FRANKA_FR3_DUO_ROBOTIQ2F85
    from deploybench.evaluation.audit_cycle import Audit
    from deploybench.tasks.box_packing.session import run_session

    audit = Audit(make_expert(), tmp_path, poses=False)
    run = run_session(tmp_path, 200.0, seed, robot=FRANKA_FR3_DUO_ROBOTIQ2F85.id, controller=audit)
    audit.finish()
    _, _, summary = read_run(run)
    assert verify_run(run)[0]
    counts = summary["counts"]
    assert counts["cartons_complete"] == 1 and counts["packed"] == 48
    assert counts["spilled"] == counts["rework"] == counts["dropped"] == 0
    for contact in audit.result["contacts"]:
        a, b = contact["pair"]
        assert a.startswith("box_") and b.endswith("_pad"), contact
