"""Geometry and process-law invariants of ArtichokeLoading-v0 (numpy only)."""

import math

import numpy as np
import pytest

from deploybench.assets.fixtures.artichoke_peeler.model import PeelerGeom, _arc, star_decompose
from deploybench.tasks.artichoke.config import MachineConfig, cycloid


def _area(poly):
    x, y = np.asarray(poly).T
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _is_convex(poly, tol=1e-12):
    p = np.asarray(poly)
    signs = []
    for i in range(len(p)):
        a, b, c = p[i], p[(i + 1) % len(p)], p[(i + 2) % len(p)]
        cr = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        if abs(cr) > tol:
            signs.append(cr > 0)
    return all(signs) or not any(signs)


@pytest.mark.parametrize("n_hole", [12, 32])
def test_plate_sector_pieces_are_convex_and_tile_the_sector(n_hole):
    g = PeelerGeom()
    pitch = 2 * math.pi / g.n_holes
    a = 0.3
    outer = np.vstack(
        [
            _arc(g.plate_radius, a - pitch / 2, a + pitch / 2, 9),
            _arc(g.drum_radius - 0.03, a + pitch / 2, a - pitch / 2, 2),
        ]
    )
    c = g.hole_ring_radius * np.array([math.cos(a), math.sin(a)])
    r = g.funnel_top_d / 2
    pieces = star_decompose(outer, c, r, n_hole, phase=a)
    assert len(pieces) == n_hole
    assert all(_is_convex(p) for p in pieces)
    hole = n_hole / 2 * r * r * math.sin(2 * math.pi / n_hole)
    assert sum(_area(p) for p in pieces) == pytest.approx(_area(outer) - hole, rel=1e-9)


def test_holes_fit_inside_the_plate_and_clear_the_drum():
    g = PeelerGeom()
    assert g.hole_ring_radius + g.funnel_top_d / 2 < g.plate_radius
    assert g.hole_ring_radius - g.funnel_top_d / 2 > g.drum_radius
    assert g.tray_radius < g.hole_ring_radius - g.funnel_top_d / 2  # the loading hole sits outside the tray lip


def test_cycloid_index_law():
    assert cycloid(0.0) == (0.0, 0.0) and cycloid(1.0)[0] == pytest.approx(1.0)
    assert cycloid(0.5) == pytest.approx((0.5, 2.0))  # peak velocity is twice the mean
    assert cycloid(-1.0) == (0.0, 0.0) and cycloid(2.0)[0] == pytest.approx(1.0)


def test_index_schedule_gives_the_first_hole_a_full_dwell():
    m = MachineConfig(plate_motion="indexed")
    assert m.t0 == pytest.approx(m.index_period_s - m.index_move_s)
    assert m.index_count_at(0.0) == 0
    assert m.index_count_at(m.t0) == 1
    assert m.index_count_at(m.t0 + 10 * m.index_period_s) == 11
    assert m.rate_per_min == pytest.approx(60 / 2.20)


def test_default_continuous_schedule_starts_at_half_a_pitch():
    m = MachineConfig()
    assert m.plate_motion == "continuous" and m.t0 == pytest.approx(1.10)
    assert m.index_count_at(0) == 0 and m.index_count_at(m.t0) == 1
    with pytest.raises(ValueError, match="plate_motion"):
        MachineConfig(plate_motion="unknown")


def test_machine_mjcf_builds(tmp_path):
    pytest.importorskip("PIL")
    from deploybench.assets.fixtures.artichoke_peeler.model import machine_mjcf

    xml = machine_mjcf(PeelerGeom(), tmp_path).read_text()
    assert xml.count('joint name="spin"') == 1
    assert 'group="3"' in xml  # collision-only convex pieces


def test_housing_trim_has_no_mass_or_contacts():
    from xml.etree import ElementTree

    from deploybench.assets.fixtures.artichoke_peeler.model import _housing_trim, _Mj

    trim = _housing_trim(_Mj(), PeelerGeom())
    assert trim
    for item in trim:
        geom = ElementTree.fromstring(item)
        assert geom.tag == "geom"
        assert geom.get("contype") == geom.get("conaffinity") == geom.get("density") == "0"


def test_plate_and_deck_edges_face_the_clearance_gap():
    """Back-face culling must leave both vertical steel edges visible from the gap."""
    from deploybench.assets.fixtures.artichoke_peeler.model import deck_visual_mesh, plate_visual_mesh

    g = PeelerGeom()
    for (vertices, faces), sign in [(plate_visual_mesh(g, 0), 1), (deck_visual_mesh(g), -1)]:
        triangles = vertices[faces]
        sides = triangles[np.ptp(triangles[:, :, 2], axis=1) > 0]
        assert len(sides)
        a, b, c = sides.transpose(1, 0, 2)
        normals = np.cross(b - a, c - a)
        assert np.all(sign * (normals[:, :2] * a[:, :2]).sum(axis=1) > 0)
