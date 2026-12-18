"""ScrewSorting-v0: nothing in the compiled scene runs through anything else, and the robot touches only what it
works on.

Things are the bench, the box, the bin, the robot station, the robot, each loose part, the walls, and each prop of
the workshop room (a rack, every carton or tote on it, the pallet, every carton of its stack). Two things may touch
(a part lies on the box's floor, the bin stands on the bench); they may not overlap by more than half a millimetre.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

os.environ.setdefault("MUJOCO_GL", "egl")
mujoco = pytest.importorskip("mujoco")
pytest.importorskip("mink")

from deploybench.assets.environments.workshop import props as workshop_props  # noqa: E402
from deploybench.tasks.screw_sorting.env import CONTROL_DT, make_env  # noqa: E402
from deploybench.tasks.screw_sorting.expert import make_expert  # noqa: E402

pytestmark = [pytest.mark.mujoco]
TOLERANCE = 0.0005  # m
# Hidden collision shapes that are sunk into another thing by construction (both fixed to the world, so they make no
# contact). They are physics and stay as they are: the box's floor is a 20 mm slab sunk 16 mm into the bench, so
# that small parts cannot tunnel through 4 mm of board, and the base capsule of each Menagerie arm dips 7 mm into
# the station's deck. What is drawn of the box and of the arms does not run through anything.
KNOWN = {"box/floor": ("bench", 0.0161), "arm base": ("station", 0.0075)}


def _known(model, entry) -> tuple[str, float] | None:
    """The exception that covers this entry: a hidden collision geom listed in ``KNOWN``."""
    label, g = entry[1], entry[4]
    if g < 0 or not model.geom_contype[g] or model.geom_group[g] != 3:
        return None
    if label == "box/floor":
        return KNOWN["box/floor"]
    if label.startswith("robot/") and label.split("#")[0].endswith("/arm"):
        return KNOWN["arm base"]
    return None


@pytest.fixture(scope="module")
def env():
    e = make_env()
    e.reset(100)
    yield e
    e.close()


def _thing(model, g: int) -> str:
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
    body = model.body(model.geom_bodyid[g]).name
    for prefix in ("bench/", "box/", "bin/", "station/"):
        if name.startswith(prefix) or body.startswith(prefix):
            return prefix[:-1]
    if name.startswith("room/"):
        return "room:props" if name.startswith("room/props_") else "room:walls"
    if body.startswith("robot/"):
        return "robot"
    if body.startswith("screw_"):
        return body
    return "world"


def _components(model, g: int) -> list[np.ndarray]:
    """Vertices (geom frame) of each connected piece of a mesh geom: a drawn mesh is many closed shapes."""
    mesh = model.geom_dataid[g]
    v0, nv = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
    f0, nf = model.mesh_faceadr[mesh], model.mesh_facenum[mesh]
    verts = model.mesh_vert[v0 : v0 + nv]
    faces = model.mesh_face[f0 : f0 + nf]
    # vertices at the same place belong together (patches of one shape do not share their vertices)
    _, same = np.unique(np.round(verts, 5), axis=0, return_inverse=True)
    parent = np.arange(same.max() + 1)

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b, c in same.reshape(-1)[faces]:
        ra, rb, rc = find(a), find(b), find(c)
        parent[rb] = ra
        parent[find(rc)] = ra
    roots = np.array([find(i) for i in same.reshape(-1)])
    return [verts[roots == r] for r in np.unique(roots)]


def _boxes(model, data, g: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """World axis-aligned bounds of a geom; of a drawn mesh of the bench or the bin (many shapes in one mesh), of
    each of its connected pieces."""
    rot, pos = data.geom_xmat[g].reshape(3, 3), data.geom_xpos[g]
    drawn_mesh = model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and not model.geom_contype[g]
    if drawn_mesh and _thing(model, g) in ("bench", "bin"):
        pieces = _components(model, g)
    else:
        centre, half = model.geom_aabb[g, :3], model.geom_aabb[g, 3:]
        signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
        pieces = [centre + signs * half]
    out = []
    for piece in pieces:
        world = piece @ rot.T + pos
        out.append((world.min(axis=0), world.max(axis=0)))
    return out


def test_nothing_in_the_scene_runs_through_anything_else(env):
    model, data = env.sim.model, env.sim.data
    mujoco.mj_forward(model, data)
    entries = []  # (thing, label, low, high, geom or -1, simple shape?)
    for g in range(model.ngeom):
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE:
            continue
        thing = _thing(model, g)
        if thing == "room:props":
            continue  # taken from the generator's layout below, thing by thing
        if thing.startswith("screw_") and not model.geom_contype[g]:
            continue  # a part is drawn inside its two collision cylinders (tests/unit/test_screw_sorting_look.py)
        label = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or f"{model.body(model.geom_bodyid[g]).name}#{g}"
        boxes = _boxes(model, data, g)
        for lo, hi in boxes:
            entries.append((thing, label, lo, hi, g, len(boxes) == 1))
    floor = np.array([0.0, 0.0, env.cfg.floor_z])
    for thing, lo, hi in workshop_props.prop_bounds(workshop_props.workshop_props()):
        entries.append((f"room:{thing}", f"room:{thing}", lo + floor, hi + floor, -1, False))
    things = {e[0] for e in entries}
    assert {"bench", "box", "bin", "station", "robot", "room:walls", "room:rb", "room:pallet"} <= things
    assert sum(t.startswith("screw_") for t in things) == 15  # the batch lies in the box
    lo = np.array([e[2] for e in entries])
    hi = np.array([e[3] for e in entries])
    name = np.array([e[0] for e in entries])
    deep = np.all((lo[:, None] < hi[None] - TOLERANCE) & (lo[None] < hi[:, None] - TOLERANCE), axis=2)
    deep &= name[:, None] != name[None]
    fromto = np.zeros(6)
    found, seen = {}, set()
    for i, j in zip(*np.nonzero(np.triu(deep)), strict=True):
        a, b = entries[i], entries[j]
        if a[0].startswith("screw_") and b[0].startswith("screw_"):
            continue  # loose parts are placed apart by the process, and physics keeps them apart
        if a[5] and b[5]:  # two plain shapes: the exact distance of their convex hulls
            depth = -mujoco.mj_geomDistance(model, data, a[4], b[4], 0.0, fromto)
        else:  # a piece of a drawn mesh: its bounds
            depth = float(np.min(np.minimum(hi[i], hi[j]) - np.maximum(lo[i], lo[j])))
        if depth <= TOLERANCE:
            continue
        for hidden, other in ((a, b), (b, a)):
            sunk = _known(model, hidden)
            if sunk and other[0] == sunk[0]:
                assert depth <= sunk[1], (hidden[1], other[1], depth)
                seen.add(sunk[0])
                break
        else:
            key = tuple(sorted((a[1], b[1])))
            found[key] = max(found.get(key, 0.0), depth)
    assert seen == {thing for thing, _ in KNOWN.values()}  # the list of exceptions is exact: nothing in it is stale
    assert not found, sorted(found.items(), key=lambda kv: -kv[1])[:12]


def test_the_robot_at_rest_touches_nothing(env):
    model, data = env.sim.model, env.sim.data
    mujoco.mj_forward(model, data)
    robot = {model.body(n).id for n in env.scene.robot_bodies}
    touching = [
        (model.body(model.geom_bodyid[c.geom1]).name, model.body(model.geom_bodyid[c.geom2]).name)
        for c in data.contact[: data.ncon]
        if {int(model.geom_bodyid[c.geom1]), int(model.geom_bodyid[c.geom2])} & robot
    ]
    assert not touching


@pytest.mark.slow
def test_the_working_robot_touches_only_the_parts_the_box_and_the_bin():
    """While the expert sorts, no robot body touches the bench, the station, the floor or the room (checked after
    every physics step of 40 s on one seed). Contacts between the two arms are not covered here: the expert has
    some (deploybench/tasks/screw_sorting/README.md)."""
    e = make_env()
    try:
        obs, _ = e.reset(100)
        model, data = e.sim.model, e.sim.data
        robot = {model.body(n).id for n in e.scene.robot_bodies}
        allowed = ("screw_", "box/", "bin/")
        other: set[tuple[str, str]] = set()
        step = e.sim.step

        def watched(n: int = 1) -> None:
            for _ in range(n):
                step(1)
                for c in data.contact[: data.ncon]:
                    b1, b2 = int(model.geom_bodyid[c.geom1]), int(model.geom_bodyid[c.geom2])
                    if (b1 in robot) != (b2 in robot):
                        outside = model.body(b2 if b1 in robot else b1).name
                        if not outside.startswith(allowed):
                            other.add((model.body(b1 if b1 in robot else b2).name, outside))

        e.sim.step = watched
        expert = make_expert()
        expert.reset(e, obs)
        for _ in range(round(40.0 / CONTROL_DT)):
            obs, *_ = e.step(expert.act(obs))
    finally:
        e.close()
    assert not other, sorted(other)
