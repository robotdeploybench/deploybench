"""Audit active contacts on every MuJoCo substep of the reference folding cycles."""

import os

import pytest

os.environ.setdefault("MUJOCO_GL", "egl")
pytest.importorskip("mujoco")
pytest.importorskip("mink")

from deploybench.tasks.box_folding import expert, expert_jig  # noqa: E402
from deploybench.tasks.box_folding.config import BoxFoldingConfig  # noqa: E402
from deploybench.tasks.box_folding.env import make_env  # noqa: E402

pytestmark = pytest.mark.mujoco


@pytest.mark.parametrize(
    ("jig", "robot", "seed"),
    [(False, None, 0), (True, None, 0), *((True, "i2rt_yam_bimanual", seed) for seed in (0, 1, 2))],
    ids=("bare", "jig", "yam-jig-0", "yam-jig-1", "yam-jig-2"),
)
def test_reference_cycle_contact_envelope(monkeypatch, jig, robot, seed):
    cfg = BoxFoldingConfig()
    cfg.jig.enabled = jig
    env = make_env(task_cfg=cfg, robot=robot)
    try:
        obs, initial = env.reset(seed)
        assert not initial["robot_contacts"]
        controller = (expert_jig if jig else expert).make_expert()
        controller.reset(env, obs)
        model, data = env.sim.model, env.sim.data
        names = [model.body(i).name for i in model.geom_bodyid]
        step = env.sim.step
        touched_corner = False

        def audit(n):
            nonlocal touched_corner
            assert n == 1
            step(n)
            for pair, excluded, distance in zip(
                data.contact.geom.tolist(), data.contact.exclude.tolist(), data.contact.dist.tolist(), strict=True
            ):
                if excluded:
                    continue
                a, b = (names[i] for i in pair)
                if b.startswith("robot/"):
                    a, b = b, a
                if not a.startswith("robot/"):
                    if "blank/body" in (a, b) and "bench/bench" in (a, b):
                        assert distance > -cfg.box.board_t, (a, b, distance, data.time)
                    continue
                if b.startswith("robot/"):
                    assert a.endswith(("finger_link", "_pad")) and b.endswith(("finger_link", "_pad")), (a, b)
                    assert a.split("/")[1] == b.split("/")[1], (a, b)
                    continue
                assert b.startswith("blank/"), (a, b, data.time)
                if a.endswith(("finger_link", "_finger", "_pad")):
                    touched_corner |= "_flap_" in b
                else:
                    # The jig press can brush the upright board with the gripper housing.
                    assert jig and controller.state.startswith("push") and a.endswith(("gripper_base", "link_6")), (
                        a,
                        b,
                    )
                    assert b in {"blank/fbox_lid", "blank/fbox_inner_pos", "blank/fbox_inner_neg"}
                assert distance > -cfg.box.board_t, (a, b, distance, data.time)

        monkeypatch.setattr(env.sim, "step", audit)
        stages = []
        for _ in range(800):
            obs, _, _, _, info = env.step(controller.act(obs))
            stages.extend(e["type"] for e in info["events"] if e["type"] in ("picked", "seated", "extracted", "folded"))
            if any(e["type"] == "blank_removed" and e["result"] == "folded" for e in info["events"]):
                break
            assert env.process.retained_folds == 0
        else:
            pytest.fail("no retained fold in 40 simulated seconds")
        assert env.process.retained_folds == 1 and env.process.failed_blanks == 0
        if jig:
            assert stages == ["picked", "seated", "extracted", "folded"]
        assert jig or touched_corner, "the bare expert must touch the physical corner flaps"
    finally:
        env.close()


@pytest.mark.parametrize(
    "backend,angle,phase", [("steel", 81.5, "push0"), ("steel", 96.0, "stand0"), ("mujoco", 81.5, "stand0")]
)
def test_yam_jig_only_reaches_across_an_inward_wall_on_steel(backend, angle, phase):
    """Replay the controller decision at an unlocked left wall without running CUDA."""
    import numpy as np

    cfg = BoxFoldingConfig()
    cfg.jig.enabled = True
    env = make_env(task_cfg=cfg, robot="i2rt_yam_bimanual")
    try:
        obs, _ = env.reset(0)
        env.backend_name = backend
        ctrl = expert_jig.make_expert()
        ctrl.reset(env, obs)
        obs["box_pos"] = np.array([*ctrl._jig_xy, ctrl._seat + 0.003])
        obs["crease_locked"] = [True, False, True, True]
        obs["crease_angle"] = np.deg2rad([90, angle, 90, 90])
        next(ctrl._push())
        assert ctrl.state == phase
    finally:
        env.close()
