"""Tool-assisted setup of BoxFolding-v0 on MuJoCo: the scene, the jig erecting a pushed blank, the expert's cycle."""

from __future__ import annotations

import math
import os

import numpy as np
import pytest

os.environ.setdefault("MUJOCO_GL", "egl")
mujoco = pytest.importorskip("mujoco")
pytest.importorskip("mink")

from deploybench.cli import verify_run  # noqa: E402
from deploybench.core.results import read_run  # noqa: E402
from deploybench.tasks.box_folding.assets.box_folding_jig import jig_top_z, pick_z, seat_z  # noqa: E402
from deploybench.tasks.box_folding.env import make_env  # noqa: E402
from deploybench.tasks.box_folding.expert_jig import JigExpert, make_expert  # noqa: E402
from deploybench.tasks.box_folding.session import WALL_CLOCK_FIELDS, run_session  # noqa: E402
from deploybench.tasks.common.runner import level_config  # noqa: E402

pytestmark = pytest.mark.mujoco

EXPERT = "deploybench.tasks.box_folding.expert_jig:make_expert"
SEED, SECONDS = 3, 50.0  # two blanks (about 20 s each): the second starts from where the first cycle left the arms


@pytest.fixture(scope="module")
def env():
    e = make_env(task_cfg=level_config("BoxFolding-v0", "jig"))
    yield e
    e.close()


def _aabb(m, d, g):
    c, rot = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3)
    if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
        k = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[k] : m.mesh_vertadr[k] + m.mesh_vertnum[k]] @ rot.T + c
        return v.min(0), v.max(0)
    half = np.abs(rot) @ m.geom_size[g]
    return c - half, c + half


def test_the_blank_rests_on_the_feeder_and_the_robot_touches_nothing(env):
    obs, info = env.reset(seed=0)
    assert info["robot_contacts"] == []
    for _ in range(20):
        obs, *_ = env.step(None)
    p = env.cfg.jig_parameters()
    lay = env.cfg.layout
    assert abs(obs["box_pos"][2] - (pick_z(p) + env.cfg.box.board_t / 2)) < 0.003
    assert np.allclose(obs["box_pos"][:2], [lay.feed_x, lay.feed_y], atol=0.006)
    assert np.all(np.abs(obs["crease_angle"][:4]) < 0.25) and np.allclose(obs["blank_xy"], [lay.feed_x, lay.feed_y])


def test_yam_feeder_is_in_view_and_a_hold_times_out_without_credit():
    cfg = level_config("BoxFolding-v0", "jig")
    cfg.blank.timeout_s = 1.0
    env = make_env(task_cfg=cfg, robot="i2rt_yam_bimanual")
    try:
        for seed in (0, 1, 2):
            env.reset(seed)
            # The top camera looks straight down. Check the far edge of the lid and
            # the near edge of the blank at their closest distance to the camera.
            m, d = env.sim.model, env.sim.data
            camera = m.camera("top").id
            _, y, z = d.cam_xpos[camera]
            half_fov = math.radians(m.cam_fovy[camera]) / 2
            for g, body in enumerate(m.geom_bodyid):
                if m.body(body).name.startswith("blank/") and (m.geom_contype[g] or m.geom_conaffinity[g]):
                    lo, hi = _aabb(m, d, g)
                    assert max(hi[1] - y, y - lo[1]) < (z - hi[2]) * math.tan(half_fov)
            assert env.process.failed_blanks == 0
            for _ in range(21):
                _, reward, _, _, info = env.step(None)
                assert reward == 0 and env.process.retained_folds == 0
            assert env.process.failed_blanks == 1
            assert any(e.get("result") == "timeout" for e in info["events"])
    finally:
        env.close()


def test_jig_and_feeder_do_not_run_through_the_frame_or_the_arms(env):
    """Nothing of the fixture overlaps the ALOHA frame, the workshop props or the robot at rest (boxes around every geom)."""
    env.reset(seed=0)
    m, d = env.sim.model, env.sim.data
    # the fixture's collision shapes (what is drawn stays within 5 mm of them: tests/unit/test_box_folding_jig_definition.py)
    mine = [
        g for g in range(m.ngeom) if m.geom(g).name.startswith("jig/") and m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH
    ]
    assert len(mine) > 20
    for j in mine:
        lo, hi = _aabb(m, d, j)
        for g in range(m.ngeom):
            name, body = m.geom(g).name, m.body(m.geom_bodyid[g]).name
            if name.startswith(("jig/", "bench/")) or body.startswith("blank"):
                continue
            a, b = _aabb(m, d, g)
            assert not (np.all(a < hi - 1e-4) and np.all(b > lo + 1e-4)), (m.geom(j).name, body, name)


def test_pushing_the_floor_down_in_the_jig_erects_and_locks_the_four_walls(env):
    """The jig alone does the folding: a flat blank laid on it and pressed down level ends with every wall locked."""
    env.reset(seed=1)
    cfg, p = env.cfg, env.cfg.jig_parameters()
    lay = cfg.layout
    env.sim.set_body_pose(env.scene.box, [lay.jig_x, lay.jig_y, jig_top_z(p) + 0.004], [1.0, 0.0, 0.0, 0.0])
    for _ in range(20):
        obs, *_ = env.step(None)
    assert not obs["crease_locked"].any() and obs["box_pos"][2] > jig_top_z(p) - 0.003  # it lies on the rollers
    m, d = env.sim.model, env.sim.data
    joint = m.joint("blank/free")
    adr, dof = int(joint.qposadr[0]), int(joint.dofadr[0])
    z0 = float(obs["box_pos"][2])
    steps, events = 400, []
    for k in range(steps):  # a flat press plate, 15 N at most: lowers the floor level; the walls are left to the jig
        z = z0 + (seat_z(p) - 0.003 - z0) * min(1.0, (k + 1) / (0.8 * steps))
        err = np.array([lay.jig_x, lay.jig_y, z]) - d.qpos[adr : adr + 3]
        d.qfrc_applied[dof : dof + 3] = np.clip(600.0 * err - 2.0 * d.qvel[dof : dof + 3], -15.0, 15.0)
        tilt = d.qpos[adr + 4 : adr + 7]  # vector part of the floor's quaternion: half its rotation from level
        d.qfrc_applied[dof + 3 : dof + 6] = np.clip(-16.0 * tilt - 0.05 * d.qvel[dof + 3 : dof + 6], -1.0, 1.0)
        env.process.physics_step()
        events += env._events
        env._events.clear()
    d.qfrc_applied[dof : dof + 6] = 0.0
    for _ in range(20):
        obs, *_ = env.step(None)
    assert obs["crease_locked"][:4].all(), obs["crease_angle"]
    assert np.allclose(obs["crease_angle"][:4], math.pi / 2, atol=0.05)
    assert abs(obs["box_pos"][2] - seat_z(p)) < cfg.jig.seat_tol
    assert "locked" in {e["type"] for e in events}


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("jig_expert")
    cfg = level_config("BoxFolding-v0", "jig")
    return [run_session(root / name, SECONDS, SEED, controller=EXPERT, task_cfg=cfg) for name in ("a", "b")]


def test_the_expert_folds_two_blanks_in_a_row_and_the_run_verifies(runs):
    ok, problems = verify_run(runs[0])
    assert ok, problems
    manifest, events, summary = read_run(runs[0])
    assert summary["counts"]["folded"] == 2 and summary["counts"]["dropped"] == 0
    assert manifest["controller"]["kind"] == "scripted"
    for n in (0, 1):
        stages = [
            e["type"] for e in events if e.get("n") == n and e["type"] in ("picked", "seated", "extracted", "folded")
        ]
        assert stages == ["picked", "seated", "extracted", "folded"], (n, stages)
    assert all(e["after_s"] < 40.0 for e in events if e["type"] == "folded")


def test_the_same_seed_gives_the_same_events(runs):
    clean = [[{k: v for k, v in e.items() if k not in WALL_CLOCK_FIELDS} for e in read_run(r)[1]] for r in runs]
    assert clean[0] == clean[1]


def test_the_expert_refuses_the_bare_bench_and_acts_only_through_the_action_space(env):
    bare = make_env()
    obs, _ = bare.reset(seed=0)
    with pytest.raises(ValueError, match="jig"):
        make_expert().reset(bare, obs)
    bare.close()
    obs, _ = env.reset(seed=SEED)
    expert = make_expert()
    assert isinstance(expert, JigExpert) and expert.kind == "scripted"
    expert.reset(env, obs)
    for _ in range(60):
        action = expert.act(obs)
        assert action.shape == (env.action_dim,) and np.all(np.isfinite(action))
        assert set(np.unique(action[[7, 15]])) <= {-1.0, 1.0}
        obs, *_ = env.step(action)
