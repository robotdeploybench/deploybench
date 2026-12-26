"""The drawn layer of BoxPacking-v0 without a simulator: the shapes of ``packing_mesh`` and how close the drawn
box, carton and bench frame stay to the shapes that collide (nothing solid is invisible, nothing visible is air)."""

import math
import re

import numpy as np
import pytest

from deploybench.assets.geometry import packing_mesh as pm
from deploybench.tasks.box_packing.config import BoxPackingTaskConfig

GEOM = re.compile(r"<geom ([^>]*)/>")


def _attrs(line: str) -> dict:
    return dict(re.findall(r'(\w+)="([^"]*)"', line))


def _vec(text: str) -> np.ndarray:
    return np.array(text.split(), float)


def _obj(path) -> tuple[np.ndarray, np.ndarray]:
    lines = path.read_text().splitlines()
    verts = np.array([line.split()[1:] for line in lines if line.startswith("v ")], float)
    faces = np.array([[int(c.split("/")[0]) - 1 for c in line.split()[1:]] for line in lines if line.startswith("f ")])
    return verts, faces


def _model(directory) -> tuple[list[dict], list[dict]]:
    """Geoms of a generated model.xml: (boxes that collide, drawn mesh geoms with their vertices in the body frame)."""
    solid, drawn = [], []
    for line in GEOM.findall((directory / "model.xml").read_text()):
        a = _attrs(line)
        pos = _vec(a.get("pos", "0 0 0"))
        if a.get("contype") == "0":
            if a.get("type") == "mesh":
                w, _, _, z = _vec(a.get("quat", "1 0 0 0"))
                verts, _ = _obj(directory / f"{a['mesh']}.obj")
                drawn.append({"name": a["name"], "verts": verts @ pm.rot_z(2 * math.atan2(z, w)).T + pos})
        elif a.get("type") == "box":
            solid.append({"name": a["name"], "lo": pos - _vec(a["size"]), "hi": pos + _vec(a["size"])})
    return solid, drawn


def _distance(points: np.ndarray, boxes: list[dict]) -> np.ndarray:
    """Distance from each point to the nearest of ``boxes`` (0 inside)."""
    best = np.full(len(points), np.inf)
    for b in boxes:
        best = np.minimum(best, np.linalg.norm(np.maximum(np.maximum(b["lo"] - points, points - b["hi"]), 0), axis=1))
    return best


# --------------------------------------------------------------------------------------------- the mesh kit


def _closed(faces: np.ndarray) -> bool:
    """Every edge is used once in each direction."""
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    forward = {tuple(e) for e in edges}
    return len(forward) == len(edges) and all((b, a) in forward for a, b in forward)


def test_rounded_box_is_eased_and_its_normals_point_out():
    size, r = (0.045, 0.185, 0.028), 0.0012
    v, n, f = pm.rounded_box(size, r, 2)
    half = np.array(size) / 2
    assert np.allclose(np.abs(v).max(axis=0), half)  # it fills its box
    assert np.allclose(np.linalg.norm(n, axis=1), 1.0)
    flat = np.abs(v[:, 2]) > half[2] - 1e-9  # the vertices of the two large faces: their normals are the face's
    assert np.allclose(np.abs(n[flat, 2]), 1.0)
    corner_gap = np.linalg.norm(half) - np.linalg.norm(v, axis=1).max()
    assert 0.3 * r < corner_gap <= (math.sqrt(3) - 1) * r + 1e-9  # no razor corner
    assert (np.einsum("ij,ij->i", v, n) > 0).all()


def test_tube_is_a_closed_ring_with_a_hole():
    v, n, f = pm.tube(0.05, 0.038, 0.048, 24, 0.001)
    radius = np.hypot(v[:, 0], v[:, 1])
    assert radius.min() == pytest.approx(0.038) and radius.max() == pytest.approx(0.05)
    assert np.abs(v[:, 2]).max() == pytest.approx(0.024)
    # welded by position, the ring is watertight
    _, index = np.unique(np.round(v, 7), axis=0, return_inverse=True)
    assert _closed(index.reshape(-1)[f])
    inner = np.isclose(radius, 0.038)
    assert (np.einsum("ij,ij->i", v[inner, :2], n[inner, :2]) <= 1e-9).all()  # the bore's normals do not point out


def test_atlas_uv_gives_each_face_of_a_box_its_own_tile_and_tile_uv_repeats_per_metre(tmp_path):
    size = (0.04, 0.2, 0.03)
    tiles = {
        (2, 1): ((0.0, 0.0, 0.25, 1.0), 1, 1),
        (2, -1): ((0.25, 0.0, 0.5, 1.0), 1, 1),
        (0, 1): ((0.5, 0.0, 0.6, 1.0), 1, 1),
        (0, -1): ((0.6, 0.0, 0.7, 1.0), 1, 1),
        (1, 1): ((0.7, 0.0, 1.0, 0.2), 2, 1),
        (1, -1): ((0.7, 0.3, 1.0, 0.5), None, 0),
    }
    uv = pm.atlas_uv(size, tiles)
    top = np.array([[[-0.02, 0.1, 0.015], [0.02, 0.1, 0.015], [0.02, -0.1, 0.015]]])  # far-left, far-right, near-right
    out = uv(top, np.array([[0.0, 0.0, 1.0]]))[0]
    assert np.allclose(out, [(0.0, 1.0), (0.25, 1.0), (0.25, 0.0)])  # image up is +y, right is +x, v counts up
    swatch = uv(top, np.array([[0.0, -1.0, 0.0]]))[0]
    assert np.allclose(swatch, (0.85, 0.6))  # a plain tile: its centre
    solid = pm.Solid().add(pm.rounded_box(size, 0.002), uv=uv)
    path = solid.write(tmp_path / "a.obj")
    text = path.read_text()
    assert text.count("\nvt ") == 3 * text.count("\nf ") and "\nvn " in text
    assert solid.write(tmp_path / "b.obj").read_bytes() == path.read_bytes()
    tile = pm.tile_uv(0.5)(top, np.array([[0.0, 0.0, 1.0]]))[0]
    assert np.allclose(tile, top[0][:, :2] / 0.5)
    with pytest.raises(ValueError):
        solid.add(pm.rounded_box(size, 0.002))  # textured throughout or not at all


# ------------------------------------------------------------------------------------- drawn against solid


def test_the_drawn_product_box_fills_its_collision_box_and_no_more():
    from deploybench.assets.objects.product_box import model as pb

    cfg = BoxPackingTaskConfig().box
    tiles = {k: ((0.0, 0.0, 1.0, 1.0), 1 if k[0] != 1 else 2, 1) for a in range(3) for k in ((a, 1), (a, -1))}
    tiles["card_edge"] = ((0.0, 0.0, 1.0, 1.0), None, 0)
    look = pb.box_look(cfg.width, cfg.length, cfg.thickness, tiles)
    lo, hi = look.bounds()
    half = np.array([cfg.width, cfg.length, cfg.thickness]) / 2
    assert np.allclose(hi, half, atol=1e-9) and np.allclose(lo, -half, atol=1e-9)  # it touches all six faces
    # eased, not razor: no drawn vertex in the box's corners, and the tray end is the smaller, rounder part
    assert np.linalg.norm(look.verts, axis=1).max() < np.linalg.norm(half) - 0.0003
    tray = look.verts[look.verts[:, 1] < -half[1] + pb.TRAY_LENGTH - 1e-6]
    assert np.abs(tray[:, 0]).max() == pytest.approx(half[0] - pb.TRAY_INSET, abs=1e-9)


def test_hanger_slot_is_open_through_the_mesh():
    """A vertical ray sees through the slot, but not through the nose or either shoulder."""
    from deploybench.assets.library import ASSET_ROOT
    from deploybench.assets.objects.product_box import model as pb

    vertices, faces = _obj(ASSET_ROOT / "objects/product_box/v0/box_look.obj")
    triangles = vertices[faces, :2]
    cfg = BoxPackingTaskConfig().box

    def covered(x: float, depth: float) -> bool:
        points = triangles - [x, -cfg.length / 2 + depth]
        ends = np.roll(points, -1, axis=1)
        cross = points[:, :, 0] * ends[:, :, 1] - points[:, :, 1] * ends[:, :, 0]
        return bool(((cross > 0).all(axis=1) | (cross < 0).all(axis=1)).any())

    assert not covered(0.001, 0.012)
    assert covered(0.001, 0.004)
    assert covered(0.018, 0.012) and covered(-0.018, 0.012)
    assert covered(0.001, pb.TRAY_LENGTH + 0.002)


def test_the_drawn_bench_frame_stays_within_5_mm_of_the_boxes_that_collide(tmp_path, monkeypatch):
    pytest.importorskip("PIL")
    from deploybench.assets.fixtures.packing_bench import model as bench

    # Only XML and OBJ enter the distance checks. Full texture bytes are covered by
    # tests/integration/test_asset_generators.py.
    monkeypatch.setattr(bench, "TOP_PX", 64)
    monkeypatch.setattr(bench.props, "PX", 64)
    monkeypatch.setattr(bench, "_floor", lambda seed, size: np.zeros((8, 8, 3)))

    cfg = BoxPackingTaskConfig()
    lay = cfg.layout
    bench.build_bench_asset(
        bench.bench_parameters(
            lay.bench_front, lay.bench_depth, lay.bench_width, lay.bench_t, lay.table_h, cfg.bench_zones()
        ),
        tmp_path,
    )
    solid, drawn = _model(tmp_path)
    frame = [b for b in solid if b["name"] != "top"]
    assert {b["name"] for b in frame} == {
        *(f"leg{i}" for i in range(4)),
        *(f"{kind}{i}" for kind in ("rail_side", "rail_cross", "apron") for i in range(2)),
    }
    text = (tmp_path / "model.xml").read_text()
    for b in frame:  # hidden: the drawn tube is what is seen
        assert re.search(rf'<geom name="{b["name"]}" [^>]*group="3"', text)
    looks = [g for g in drawn if "-" not in g["name"]]  # the frame's own parts; props read <thing>-<part>
    assert len(looks) == 4 * 3 + 6
    for g in looks:
        far = _distance(g["verts"], frame).max()
        assert far < 0.005, (g["name"], far)
    for b in frame:  # and every collision box is covered: its eight corners lie within 6 mm of a drawn vertex
        corners = np.array(
            [
                [x, y, z]
                for x in (b["lo"][0], b["hi"][0])
                for y in (b["lo"][1], b["hi"][1])
                for z in (b["lo"][2], b["hi"][2])
            ]
        )
        cloud = np.concatenate([g["verts"] for g in looks])
        gap = np.linalg.norm(corners[:, None] - cloud[None], axis=2).min(axis=1)
        assert gap.max() < 0.045, (b["name"], gap.max())  # a leg's foot is its end: stud and pad, not tube


def test_the_drawn_carton_is_one_folded_sheet_on_its_collision_walls(tmp_path, monkeypatch):
    pytest.importorskip("PIL")
    from deploybench.assets.fixtures.shipping_carton import model as sc

    monkeypatch.setattr(sc, "PX", 64)  # Keep the full geometry and draw smaller labels.
    cc = BoxPackingTaskConfig().carton
    p = sc.carton_parameters(cc.inner_x, cc.inner_y, cc.wall_h, cc.wall_t, cc.floor_t, cc.flap_m)
    sc.build_carton_asset(p, tmp_path)
    solid, drawn = _model(tmp_path)
    assert {b["name"] for b in solid} == {"base", "wall_x0", "wall_x1", "wall_y0", "wall_y1"}
    top = cc.floor_t + cc.wall_h
    by_name = {g["name"]: g["verts"] for g in drawn}
    # the four corner folds: on the collision corners, rounded outside, never inside the carton nor above the walls
    for i in range(4):
        v = by_name[f"corner{i}"]
        assert _distance(v, solid).max() < 0.005
        assert (np.abs(v[:, 0]) >= cc.inner_x / 2 - 1e-6).all() and (np.abs(v[:, 1]) >= cc.inner_y / 2 - 1e-6).all()
        assert v[:, 2].max() == pytest.approx(top, abs=1e-5)
        reach = np.hypot(np.abs(v[:, 0]) - cc.inner_x / 2, np.abs(v[:, 1]) - cc.inner_y / 2).max()
        assert reach == pytest.approx(sc.BOARD_T, abs=1e-5)  # a quarter circle, not a square corner
    # the scored folds: outside the collision walls, not above the wall tops by more than the far flap's root,
    # and each starts on its wall's outer top edge
    for key, axis, sign, inner in (
        ("x0", 0, 1, cc.inner_x),
        ("x1", 0, -1, cc.inner_x),
        ("y0", 1, 1, cc.inner_y),
        ("y1", 1, -1, cc.inner_y),
    ):
        v = by_name[f"score_{key}"]
        out = sign * v[:, axis] - inner / 2
        assert out.min() == pytest.approx(sc.BOARD_T, abs=1e-5)  # against the drawn wall's outer face
        assert out.min() > cc.wall_t  # beyond what collides
        edge = v[np.isclose(out, sc.BOARD_T, atol=1e-5)]
        assert edge[:, 2].max() == pytest.approx(top, abs=1e-5)
        assert v[:, 2].max() < top + 0.002
    # a folded flap rests on the bench and no flap floats: its root is on its fold
    for flap in (cc.flap_m, 0.06):
        e = sc.folded_angle(top, sc.BOARD_T, flap)
        out, up = sc.flap_root(e, sc.BOARD_T)
        low = np.array([out, top + up]) + flap * np.array([math.cos(e), math.sin(e)])
        low = low - sc.BOARD_T / 2 * np.array([-math.sin(e), math.cos(e)])
        if flap == cc.flap_m:
            assert 0 <= low[1] < 1e-6  # the free edge's lower corner touches the bench
        else:
            assert e == pytest.approx(-math.radians(sc.HANG_DEG)) and low[1] > 0  # too short: it hangs
        outline = sc.score_outline(e, sc.BOARD_T)
        root_low = np.array([out, up]) - sc.BOARD_T / 2 * np.array([-math.sin(e), math.cos(e)])
        assert np.isclose(outline, root_low).all(axis=1).any()
        assert root_low[0] == pytest.approx(sc.BOARD_T)  # the root's lower corner touches the wall's outer face
