"""Nothing in the BoxPacking-v0 scene runs through anything else.

The compiled scene at reset (robot at rest, both supplies full): every geom belongs to a thing (a product box, the
carton, the bench with its frame, one prop on or around the bench, one rack, one carton or basket on a rack, the
pallet, the walls, the station, the robot), and no geom of one thing may reach into a geom of another. Drawn
geoms count like the ones that collide: a tote through a shelf post or a carton through a rack beam is as wrong
to the eye as a box through the bench. Distances are MuJoCo's (``mj_geomDistance``: convex hulls of meshes), so a
hollow tote counts as full, which only makes the test stricter.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

os.environ.setdefault("MUJOCO_GL", "egl")
mujoco = pytest.importorskip("mujoco")
pytest.importorskip("mink")

from deploybench.tasks.box_packing.env import make_env  # noqa: E402

pytestmark = pytest.mark.mujoco

DRAWN_TOL = 0.0005  # m: drawn things may touch, not overlap
SOLID_TOL = 0.0010  # m: two things that collide rest in contact, the solver leaves them a little inside each other


@pytest.fixture(scope="module")
def scene():
    env = make_env()
    env.reset(seed=0)
    m, d = env.sim.model, env.sim.data
    mujoco.mj_forward(m, d)
    yield env, m, d
    env.close()


def _things(env, m) -> list[str]:
    """The thing each geom belongs to. Props and hall furniture are named ``<thing>-<part>``; what has no dash is
    the fixture's own structure (the bench with its frame; the hall's walls)."""
    robot = set(env.scene.robot_bodies)
    out = []
    for g in range(m.ngeom):
        body = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or "world"
        name = (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").split("/")[-1]
        if body in robot:
            out.append("robot")
        elif body in ("bench/bench", "hall/hall"):
            out.append(f"{body.split('/')[0]}:{name.split('-')[0] if '-' in name else 'structure'}")
        else:
            out.append(body.split("/")[0])  # a product box, the carton, the station, the world (floor)
    return out


def _overlaps(env, m, d) -> dict[tuple[str, str], tuple[float, str, str]]:
    """Deepest overlap of every pair of different things that reach into each other, with the two geoms."""
    things = _things(env, m)
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"#{g}" for g in range(m.ngeom)]
    # a thing is solid if any of its geoms collides (the drawn mesh of a product box moves with its collision box)
    solid = {things[g] for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]}
    plane = m.geom_type == mujoco.mjtGeom.mjGEOM_PLANE
    pos, reach = d.geom_xpos, m.geom_rbound
    fromto = np.zeros(6)
    found: dict[tuple[str, str], tuple[float, str, str]] = {}
    for a in range(m.ngeom):
        if plane[a]:
            continue
        near = np.nonzero((np.linalg.norm(pos - pos[a], axis=1) < reach + reach[a]) & (np.arange(m.ngeom) > a))[0]
        for b in near:
            pair = tuple(sorted((things[a], things[b])))
            if pair[0] == pair[1] or plane[b]:
                continue
            if pair[0].startswith("box_") and pair[1].startswith("box_"):
                continue  # boxes on boxes: the supplies, held apart by the contact solver
            if pair == ("robot", "station"):
                continue  # the robot is bolted to the station: its base reaches into the deck (not this task's)
            depth = -mujoco.mj_geomDistance(m, d, a, int(b), 0.01, fromto)
            tol = SOLID_TOL if pair[0] in solid and pair[1] in solid else DRAWN_TOL
            if depth > tol and depth > found.get(pair, (0.0,))[0]:
                found[pair] = (depth, names[a], names[b])
    return found


def test_no_thing_runs_through_another(scene):
    env, m, d = scene
    things = set(_things(env, m))
    # the scene is the one meant: props, racks and their goods, the pallet, the walls, 50 boxes
    assert {"bench:structure", "bench:tape", "bench:fan", "bench:roll", "bench:shelf", "bench:tote0"} <= things
    assert {"hall:structure", "hall:f1", "hall:l1", "hall:b1", "hall:pallet", "carton", "station", "robot"} <= things
    assert sum(t.startswith("hall:") for t in things) > 40 and sum(t.startswith("box_") for t in things) == 50
    found = _overlaps(env, m, d)
    report = [f"{a} x {b}: {depth * 1000:.1f} mm ({ga} / {gb})" for (a, b), (depth, ga, gb) in sorted(found.items())]
    assert not report, "\n".join(report)


def test_the_check_sees_an_overlap(scene):
    """Moved 30 mm into the bench top, a supply box is reported; moved back, the scene is clean again."""
    env, m, d = scene
    box = env.scene.boxes[int(np.flatnonzero(env.process.active)[0])]
    pos, quat = env.sim.body_poses([box])
    try:
        env.sim.set_body_pose(box, pos[0] - [0.0, 0.0, 0.03], quat[0])
        mujoco.mj_forward(m, d)
        found = _overlaps(env, m, d)
        assert ("bench:structure", box) in found and found[("bench:structure", box)][0] > 0.02
    finally:
        env.sim.set_body_pose(box, pos[0], quat[0])
        mujoco.mj_forward(m, d)


def _lowest(m, d, g: int) -> float:
    """World z of the lowest point of a geom: the vertices of a mesh, the corners of a box."""
    if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
        mesh = m.geom_dataid[g]
        local = m.mesh_vert[m.mesh_vertadr[mesh] : m.mesh_vertadr[mesh] + m.mesh_vertnum[mesh]]
    else:
        assert m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX
        local = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * m.geom_size[g]
    return float((d.geom_xpos[g] + local @ d.geom_xmat[g].reshape(3, 3).T)[:, 2].min())


def test_drawn_things_stand_on_something(scene):
    """What is drawn on the bench rests on its top and what is drawn on the floor rests on the floor: no prop
    hangs in the air or dips below."""
    env, m, d = scene
    things = _things(env, m)
    floor = env.cfg.floor_z
    lowest: dict[str, float] = {}
    for g in range(m.ngeom):
        if things[g].startswith(("bench:", "hall:")) and not things[g].endswith(":structure"):
            lowest[things[g]] = min(lowest.get(things[g], np.inf), _lowest(m, d, g))
    for name in ("tape", "fan", "roll", "shelf", "label_sheet", "printed_board", "instructions"):
        assert -1e-5 <= lowest[f"bench:{name}"] < 0.002, (name, lowest[f"bench:{name}"])
    for name in ("bench:spare0", "hall:f1", "hall:l1", "hall:b1", "hall:pallet"):
        assert -1e-5 <= lowest[name] - floor < 0.002, (name, lowest[name] - floor)
    # the stacked spare cartons and the cartons on the pallet rest on what is under them
    assert lowest["bench:spare1"] - lowest["bench:spare0"] == pytest.approx(0.30, abs=0.001)
    assert lowest["hall:pcarton00"] - lowest["hall:pallet"] == pytest.approx(0.144, abs=0.001)
    assert min(lowest.values()) >= floor - 1e-5  # and nothing drawn reaches below the floor
