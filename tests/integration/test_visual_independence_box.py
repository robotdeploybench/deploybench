"""Appearance must not change BoxPacking-v0: same seed + same actions, same physics and events.

The packaged scene (the drawn boxes with their eased sleeve and tray, painted bench and carton, the double-wall
boards, folds and flaps of the carton, the drawn bench frame and rounded bench edges, the clutter on and around the
bench, the hall with its racking) is compared with a copy of the library that wears the bare look: every
visual-only geom of the box, the bench and the carton removed, no hall. The actions are recorded from the scripted expert on one and
replayed on the other, so both runs include contact with the boxes. Events and states must be exactly equal.

MuJoCo derives ``dof_length`` (the length scale of its sleep test) from every geom of a body, non-colliding
ones included, so the scene builder pins it to the value in the box's ``physics.json``.

The flaps and the props are visual only, so nothing stops a finger or a box from passing through them; the
last test checks over an expert run that none comes near them (as a wrist camera would show it).
"""

from __future__ import annotations

import os
import re
import shutil

import numpy as np
import pytest

os.environ.setdefault("MUJOCO_GL", "egl")
mujoco = pytest.importorskip("mujoco")
pytest.importorskip("mink")

from deploybench.assets import library  # noqa: E402
from deploybench.tasks.box_packing.env import BoxPackingEnv  # noqa: E402
from deploybench.tasks.box_packing.expert import make_expert  # noqa: E402

pytestmark = pytest.mark.mujoco

SEED = 0
STEPS = 360  # 18 s at 20 Hz: both arms pick, carry and place


def _rollout(actions=None):
    env = BoxPackingEnv()
    expert = make_expert() if actions is None else None
    obs, info = env.reset(SEED)
    events, used, states = list(info["events"]), [], []
    if expert is not None:
        expert.reset(env, obs)
    for k in range(STEPS):
        action = expert.act(obs) if expert is not None else actions[k]
        used.append(None if action is None else np.array(action, copy=True))
        obs, _, _, _, info = env.step(action)
        events += info["events"]
        states.append(np.concatenate([env.sim.data.qpos, env.sim.data.qvel]))
    return env, used, events, np.stack(states)


VISUAL_ONLY = re.compile(r'\s*<geom [^>]*contype="0"[^>]*/>')


def _bare_library(tmp_path):
    root = tmp_path / "assets"
    shutil.copytree(library.ASSET_ROOT, root)
    for rel in ("objects/product_box/v0", "fixtures/packing_bench/v0", "fixtures/shipping_carton/v0"):
        model = root / rel / "model.xml"
        text = model.read_text()
        bare = VISUAL_ONLY.sub("", text)
        assert bare != text, f"{rel}: no visual-only geom found to strip"
        model.write_text(bare)
    (root / "fixtures/packing_hall/v0/model.xml").write_text(
        '<mujoco model="packing_hall"><worldbody><body name="hall"/></worldbody></mujoco>\n'
    )
    return root


def test_appearance_does_not_change_physics_or_events(tmp_path, monkeypatch):
    env_a, actions, events_a, states_a = _rollout()
    monkeypatch.setattr(library, "ASSET_ROOT", _bare_library(tmp_path))
    env_b, _, events_b, states_b = _rollout(actions)
    # really swapped: the look has more geoms than the bare scene
    assert env_a.sim.model.ngeom > env_b.sim.model.ngeom + 100
    assert any(e["type"] == "packed" for e in events_a)
    assert events_a == events_b
    np.testing.assert_array_equal(states_a, states_b)


def test_pinned_sleep_length_is_the_bare_box_one(tmp_path, monkeypatch):
    pinned = np.array(BoxPackingEnv().sim.model.dof_length)
    monkeypatch.setattr(library, "ASSET_ROOT", _bare_library(tmp_path))
    bare = np.array(BoxPackingEnv().sim.model.dof_length)
    np.testing.assert_array_equal(pinned, bare)


def test_flaps_and_bench_props_stay_clear_of_the_robot_and_the_boxes():
    """Over an expert run (both arms pick, carry and place), no drawn robot part and no box comes within 2 mm of
    a carton flap (with its cut-edge strips) or of anything drawn on and around the bench, nor within 1 mm of the
    scored folds and corner folds of the carton, which lie against the outside of its walls. The drawn carton
    walls are left out: they share their inner faces and tops with the collision walls, which boxes touch."""
    env = BoxPackingEnv()
    m, d = env.sim.model, env.sim.data
    body = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in m.geom_bodyid]
    name = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "" for g in range(m.ngeom)]
    visual = (m.geom_contype == 0) & (m.geom_conaffinity == 0)
    folds = {g for g in range(m.ngeom) if visual[g] and name[g].startswith(("carton/score", "carton/corner"))}
    assert len(folds) == 8
    targets = np.array(
        [
            g
            for g in range(m.ngeom)
            if visual[g] and (body[g] == "bench/bench" or name[g].startswith("carton/flap") or g in folds)
        ]
    )
    robot = set(env.scene.robot_bodies)
    movers = np.array(
        [
            g
            for g in range(m.ngeom)
            if (body[g] in robot and m.geom_group[g] <= 2) or (body[g].startswith("box_") and name[g].endswith("shell"))
        ]
    )
    assert len(targets) > 40 and len(movers) > 50
    obs, _ = env.reset(SEED)
    expert = make_expert()
    expert.reset(env, obs)
    fromto, closest, closest_fold = np.zeros(6), 1.0, 1.0
    for _ in range(STEPS):
        obs, *_ = env.step(expert.act(obs))
        mujoco.mj_kinematics(m, d)
        gap = np.linalg.norm(d.geom_xpos[targets][:, None] - d.geom_xpos[movers][None], axis=2)
        near = gap < (m.geom_rbound[targets][:, None] + m.geom_rbound[movers][None] + 0.01)
        for i, j in zip(*np.nonzero(near), strict=True):
            gap = mujoco.mj_geomDistance(m, d, int(targets[i]), int(movers[j]), 0.01, fromto)
            if targets[i] in folds:
                closest_fold = min(closest_fold, gap)
            else:
                closest = min(closest, gap)
    assert closest > 0.002, f"a finger or a box came within {closest * 1000:.1f} mm of a visual-only flap or prop"
    assert closest_fold > 0.001, f"a finger or a box came within {closest_fold * 1000:.1f} mm of a fold of the carton"


def test_the_backdrop_never_collides_and_is_far_from_the_robot():
    env = BoxPackingEnv()
    m = env.sim.model
    hall = m.body("hall/hall").id
    geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == hall]
    assert len(geoms) > 100
    assert not any(m.geom_contype[g] or m.geom_conaffinity[g] for g in geoms)
    arms = np.array([0.21, 0.0])
    nearest = []
    for g in geoms:  # every wall and rack is far from the arms: the nearest point of a slab, the vertices of a mesh
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = m.geom_dataid[g]
            verts = m.mesh_vert[m.mesh_vertadr[mesh] : m.mesh_vertadr[mesh] + m.mesh_vertnum[mesh]]
            quat = np.zeros(9)
            mujoco.mju_quat2Mat(quat, m.geom_quat[g])
            xy = (m.geom_pos[g] + verts @ quat.reshape(3, 3).T)[:, :2]
            nearest.append(np.hypot(*(xy - arms).T).min())
        else:
            assert m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX and np.allclose(m.geom_quat[g], [1, 0, 0, 0])
            nearest.append(np.linalg.norm(np.maximum(np.abs(arms - m.geom_pos[g][:2]) - m.geom_size[g][:2], 0)))
    assert min(nearest) > 1.4
