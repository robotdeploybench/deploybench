"""ScrewSorting-v0, the drawn layer (simulator-free): what is drawn stays with what collides, and the props of the
workshop room do not run through each other or the walls."""

from __future__ import annotations

import math
import re

import numpy as np
import pytest

pytest.importorskip("PIL")  # the generators write their textures with Pillow

from deploybench.assets.environments.room import STANDARD_ROOM  # noqa: E402
from deploybench.assets.environments.workshop import props as workshop_props  # noqa: E402
from deploybench.assets.fixtures.carton.model import CORNER_R, CartonGeom, carton_mjcf  # noqa: E402
from deploybench.assets.fixtures.sorting_bin.model import BEAD_PROUD, BinGeom, bin_mjcf  # noqa: E402
from deploybench.assets.fixtures.workbench.model import BenchGeom, bench_mjcf  # noqa: E402
from deploybench.assets.geometry import sorting_shapes as shapes  # noqa: E402
from deploybench.assets.objects.screws import model as screws  # noqa: E402


def _obj_vertices(path) -> np.ndarray:
    return np.array([line.split()[1:4] for line in path.read_text().splitlines() if line.startswith("v ")], float)


def _geoms(xml: str) -> dict[str, dict[str, str]]:
    tags = (dict(re.findall(r'(\w+)="([^"]*)"', tag)) for tag in re.findall(r"<geom ([^>]*)/>", xml))
    return {attrs["name"]: attrs for attrs in tags if "name" in attrs}


def _euler_matrix(text: str | None) -> np.ndarray:
    turn = np.eye(3)
    for axis, angle in zip("xyz", (float(v) for v in (text or "0 0 0").split()), strict=True):
        turn = turn @ shapes.rotation(axis, angle)  # MuJoCo's default sequence: intrinsic x, y, z
    return turn


def _box_distance(points: np.ndarray, boxes: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """Distance of each point to the nearest of the axis-aligned ``boxes`` (low, high); 0 inside."""
    lo, hi = np.array([b[0] for b in boxes]), np.array([b[1] for b in boxes])
    gap = np.maximum(np.maximum(lo[None] - points[:, None], points[:, None] - hi[None]), 0.0)
    return np.linalg.norm(gap, axis=2).min(axis=1)


def test_shapes_keep_their_size_and_ease_their_rims():
    square = np.array([[-0.05, -0.02], [0.05, -0.02], [0.05, 0.02], [-0.05, 0.02]])
    rounded = shapes.round_corners(square, (0.0, 0.0, 0.01, 0.01), 4)
    assert len(rounded) == 2 + 2 * 5
    assert rounded.min(axis=0) == pytest.approx([-0.05, -0.02]) and rounded.max(axis=0) == pytest.approx([0.05, 0.02])
    assert shapes.inset(square, 0.002) == pytest.approx(square * [0.96, 0.9])
    verts, faces = shapes.eased_slab(rounded, 0.006, 0.001)
    assert np.abs(verts).max(axis=0) == pytest.approx([0.05, 0.02, 0.003])
    # closed and facing outwards: the signed volume is a little under the sharp slab's (rims and corners are cut)
    a, b, c = (verts[faces[:, k]] for k in range(3))
    volume = float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6)
    assert 0.9 * 0.1 * 0.04 * 0.006 < volume < 0.1 * 0.04 * 0.006
    turned = shapes.placed((verts, faces), shapes.UPRIGHT_XZ, (0.0, 1.0, 0.0))[0]
    assert np.ptp(turned, axis=0) == pytest.approx([0.1, 0.006, 0.04])


@pytest.mark.parametrize("t", screws.SCREW_TYPES, ids=lambda t: t.name)
def test_a_screw_is_drawn_inside_its_two_collision_cylinders(t):
    verts, faces, uv = screws._mesh(t)
    assert len(verts) == len(uv) and faces.max() < len(verts) and len(verts) < 3500
    z0 = -t.com_from_tip
    r = np.hypot(verts[:, 0], verts[:, 1])
    z = verts[:, 2] - z0
    assert z.min() == pytest.approx(0.0, abs=1e-9) and z.max() == pytest.approx(t.length, abs=1e-9)
    in_head = z >= t.shank_len - 1e-9
    assert r[in_head].max() == pytest.approx(t.head_d / 2, abs=1e-9)
    assert r[~in_head].max() <= t.shank_d / 2 + 1e-9
    # the thread: crests at the shank's radius over the standard's threaded length, a plain shank on the long screw
    threaded = (z > 0.0005) & (z < 0.0003 + screws.thread_length(t) - 0.0002)
    assert r[threaded].max() == pytest.approx(t.shank_d / 2) and r[threaded].min() < t.shank_d / 2 - 0.0001
    assert screws.thread_length(t) == pytest.approx(min(t.shank_len - 0.0007, 0.018))  # DIN 912: b = 2 d + 12 mm
    # Undo the helix advance on each azimuth. Both edges of every full
    # crest land pitch/8 apart, at the same UV height all the way round.
    full = threaded & np.isclose(r, t.shank_d / 2, atol=1e-9)
    phase = ((z[full] - 0.0003) / 0.0005 - uv[full, 0]) % 1.0
    assert np.unique(phase.round(6)) == pytest.approx([7 / 16, 9 / 16])
    assert np.ptp(uv[full, 1]) == pytest.approx(0)
    # The six socket walls end in an inward recess with a visible floor.
    centre = (r < 1e-9) & in_head
    assert centre.any() and np.allclose(z[centre], t.length - t.socket_depth - 0.0004)
    floor_faces = faces[centre[faces].any(axis=1)]
    assert len(floor_faces) >= 6
    a, b, c = verts[floor_faces].transpose(1, 0, 2)
    assert np.all(np.cross(b - a, c - a)[:, 2] > 0)
    # the socket: a hexagon (six corners at the circumradius), not a round hole
    bottom = np.isclose(verts[:, 2], z0 + t.length - t.socket_depth) & (r > 1e-6)
    assert r[bottom].min() == pytest.approx(t.socket_af / 2) and r[bottom].max() == pytest.approx(
        t.socket_af / 2 / math.cos(math.pi / 6)
    )
    assert uv.min() >= 0.0 and uv.max() <= 1.0


def test_the_bin_is_drawn_on_its_collision_walls(tmp_path):
    """The moulded shell, its top beads and ribs follow the hidden collision walls: nothing drawn is farther than
    5 mm from a wall (the lids, covers and label holders are looks without a wall behind them, as before)."""
    g = BinGeom()
    xml = bin_mjcf(tmp_path, g).read_text()
    geoms = _geoms(xml)
    hidden = [n for n, a in geoms.items() if a.get("group") == "3"]
    assert {"back", "lip", *(f"wall{i}" for i in range(4)), *(f"stock{k}" for k in range(3))} == set(hidden)
    assert all("contype" not in geoms[n] for n in hidden)  # they still collide
    drawn = [n for n, a in geoms.items() if a.get("type") == "mesh" and a.get("contype") == "0"]
    assert {"shell", "rim", "ribs", "lids", "guides", "clips"} <= set(drawn)
    for name in drawn:
        assert geoms[name]["conaffinity"] == "0" and geoms[name]["density"] == "0"
    # The first texture row belongs at the top of both printed labels.
    # OBJ v=1 corresponds to MuJoCo v=0, and +y is the operator's left.
    for label in ("label", "lid_label"):
        path = tmp_path / f"{label}.obj"
        uv = np.array([line.split()[1:] for line in path.read_text().splitlines() if line.startswith("vt ")], float)
        verts = _obj_vertices(path)
        np.testing.assert_array_equal(uv[:, 1], verts[:, 2] > 0)
        np.testing.assert_array_equal(uv[:, 0], verts[:, 1] < 0)
    # the collision walls: back and lip boxes, and each side wall as its slab cut by the sloping top
    slope = (g.h_back - g.lip_h) / g.depth

    def wall_distance(p: np.ndarray) -> np.ndarray:
        best = np.full(len(p), np.inf)
        for i in range(g.n_compartments + 1):
            y = -g.width / 2 + g.wall / 2 + i * g.pitch
            top = g.lip_h + slope * (np.clip(p[:, 0], -g.depth / 2, g.depth / 2) + g.depth / 2)
            dx = np.maximum(np.abs(p[:, 0]) - g.depth / 2, 0.0)
            dy = np.maximum(np.abs(p[:, 1] - y) - g.wall / 2, 0.0)
            dz = np.maximum(np.maximum(p[:, 2] - top, -p[:, 2]), 0.0)
            best = np.minimum(best, np.sqrt(dx**2 + dy**2 + dz**2))
        boxes = []
        for name in ("back", "lip"):
            half, centre = (np.array(geoms[name][k].split(), float) for k in ("size", "pos"))
            boxes.append((centre - half, centre + half))
        return np.minimum(best, _box_distance(p, boxes))

    limits = {"rim": 0.0015, "ribs": 0.005, "guides": 0.005}
    for name, limit in limits.items():
        far = wall_distance(_obj_vertices(tmp_path / f"{name}.obj"))
        assert far.max() <= limit, (name, float(far.max()))
    shell = _obj_vertices(tmp_path / "shell.obj")
    holder = shell[:, 0] < -g.depth / 2 - 1e-6  # the label holders hang in front of the lip
    assert wall_distance(shell[~holder]).max() <= 1e-5  # the shell is the walls, eased inwards
    assert wall_distance(shell[holder]).max() <= 0.02
    assert BEAD_PROUD <= 0.001
    # a part rests on the drawn floor: it is drawn at the height of the collision floor
    for k in range(g.n_compartments):
        assert float(geoms[f"floor{k}"]["pos"].split()[2]) == pytest.approx(g.fill_h)


def test_the_box_is_drawn_inside_its_collision_walls(tmp_path):
    g = CartonGeom()
    xml = carton_mjcf(tmp_path, g).read_text()
    geoms = _geoms(xml)
    boxes = []
    for name in ("floor", "wall_near", "wall_far", "wall_left", "wall_right"):
        assert geoms[name]["group"] == "3" and "contype" not in geoms[name]
        half, centre = (np.array(geoms[name][k].split(), float) for k in ("size", "pos"))
        boxes.append((centre - half, centre + half))
    assert float(geoms["floor_vis"]["pos"].split()[2]) == pytest.approx(g.floor_h)
    corners = 0
    for stem in ("near", "far", "left", "right"):
        for part in ("out", "in", "top"):
            a = geoms[f"{stem}_{part}"]
            assert a["contype"] == "0" and a["conaffinity"] == "0"
            verts = _obj_vertices(tmp_path / f"{stem}_{part}.obj")
            world = verts @ _euler_matrix(a.get("euler")).T + np.array(a["pos"].split(), float)
            assert _box_distance(world, boxes).max() <= 2e-5, (stem, part)
            if part == "out" and stem in ("left", "right"):  # the long walls turn round the box's corners
                assert np.abs(world[:, 0]).max() == pytest.approx(g.outer_x / 2, abs=2e-5)
                assert np.abs(world[:, 1]).max() == pytest.approx(g.outer_y / 2, abs=2e-5)
                corners += int(len(np.unique(np.round(np.abs(world[:, 1]), 5))) > 3)
    assert corners == 2 and 0.0 < CORNER_R < g.wall


def test_the_bench_top_is_drawn_inside_its_collision_box(tmp_path, monkeypatch):
    from deploybench.assets.fixtures.workbench import model

    # The collision test consumes XML and OBJ only. Leave the real mesh writer in place.
    for name in ("bench_top", "plastic", "concrete", "plywood_edge"):
        monkeypatch.setattr(model.tex, name, lambda *args, **kwargs: np.zeros((8, 8, 3)))
    g = BenchGeom()
    xml = bench_mjcf(tmp_path, g).read_text()
    geoms = _geoms(xml)
    half, centre = (np.array(geoms["top"][k].split(), float) for k in ("size", "pos"))
    assert geoms["top"]["group"] == "3" and "contype" not in geoms["top"]
    collide = [n for n, a in geoms.items() if "contype" not in a]
    assert collide == ["top"]  # the frame is a look, as it always was
    for name in ("top_face", "top_edge"):
        verts = _obj_vertices(tmp_path / f"{name}.obj")
        assert _box_distance(verts, [(centre - half, centre + half)]).max() <= 1e-5, name
    face = _obj_vertices(tmp_path / "top_face.obj")
    assert face[:, 2].max() == pytest.approx(0.0)  # parts lie on what is drawn
    assert np.ptp(face[:, :2], axis=0) == pytest.approx([g.depth, g.width])
    # the frame stands on the floor and under the top
    for name in ("frame", "feet", "hardware", "drawers"):
        assert all(geoms[name][field] == "0" for field in ("contype", "conaffinity", "density"))
        verts = _obj_vertices(tmp_path / f"{name}.obj")
        assert verts[:, 2].min() >= -g.height - 1e-6 and verts[:, 2].max() <= -g.thickness + 1e-6
        assert np.abs(verts[:, 0]).max() <= g.depth / 2 and np.abs(verts[:, 1]).max() <= g.width / 2


def test_workshop_props_do_not_run_through_each_other_or_the_walls():
    """Racks, every carton and tote on them, the pallet and its stack: no two different things overlap (they may
    touch: a carton stands on a deck), and all of them stand inside the room, on its floor."""
    room = STANDARD_ROOM
    bounds = workshop_props.prop_bounds(workshop_props.workshop_props(room))
    things = sorted({t for t, _, _ in bounds})
    assert len(things) > 60 and {"rb", "rl", "pallet", "stack000"} <= set(things)
    lo = np.array([b[1] for b in bounds])
    hi = np.array([b[2] for b in bounds])
    assert lo[:, 0].min() >= room.x_min and hi[:, 0].max() <= room.x_max
    assert lo[:, 1].min() >= -room.y_half and hi[:, 1].max() <= room.y_half
    assert lo[:, 2].min() >= 0.0 and hi[:, 2].max() <= room.height
    name = np.array([b[0] for b in bounds])
    deep = np.all((lo[:, None] < hi[None] - 1e-4) & (lo[None] < hi[:, None] - 1e-4), axis=2)
    deep &= name[:, None] != name[None]
    pairs = sorted({tuple(sorted((name[i], name[j]))) for i, j in zip(*np.nonzero(deep), strict=True)})
    assert not pairs, pairs[:10]
    # every thing that is not a rack or the pallet stands on something: its underside meets a top
    tops = np.unique(np.round(hi[:, 2], 6))
    for thing in things:
        base = lo[name == thing][:, 2].min()
        assert base == pytest.approx(0.0, abs=1e-6) or np.isclose(tops, base, atol=1e-6).any(), thing
