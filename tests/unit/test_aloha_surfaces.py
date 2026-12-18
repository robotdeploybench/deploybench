"""The ALOHA workcell textures are drawn by code: deterministic, in range, and not flat."""

import numpy as np
import pytest

from deploybench.tasks.box_folding.assets import aloha_surfaces as a


def _check(img, shape):
    assert img.shape == shape and np.isfinite(img).all()
    assert 0.0 <= img.min() and img.max() <= 1.0
    assert img.std() > 0.01  # real detail, not a flat colour


def test_maple_is_deterministic_pale_and_warm():
    img = a.maple_butcher_block(width_px=256, height_px=192)
    _check(img, (192, 256, 3))
    assert np.array_equal(img, a.maple_butcher_block(width_px=256, height_px=192))
    assert not np.array_equal(img, a.maple_butcher_block(seed=22, width_px=256, height_px=192))
    r, g, b = img.reshape(-1, 3).mean(0)
    assert r > g > b and r > 0.6  # pale yellow-orange wood


def test_knots_match_full_board_at_edges_and_overlaps():
    actual = np.random.default_rng(21).random((29, 63, 3))
    expected = actual.copy()
    yy, xx = np.mgrid[:29, :63]
    for cx, cy, rx, ry in [(0.1, 0.2, 3, 4), (62.9, 28.2, 4, 3), (31, 15, 9, 1.2), (31.2, 15, 0.5, 3)]:
        a._paint_knot(actual, cx, cy, rx, ry)
        d = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
        rings = 0.5 + 0.5 * np.cos(d * 9.0)
        expected = a.mix(expected, (0.38, 0.22, 0.10), 0.85 * a.smooth(1.0, 0.2, d) * (0.5 + 0.5 * rings))
        expected = a.mix(expected, (0.60, 0.40, 0.20), 0.25 * a.smooth(2.2, 1.0, d))
        np.testing.assert_array_equal(actual, expected)


def test_bench_top_has_rows_along_x():
    img = a.maple_bench_top(1.2, 0.6, px_per_m=100)
    assert img.shape == (120, 60, 3)
    _check(img, (120, 60, 3))


def test_kraft_variants():
    outer, inner = a.kraft_cardboard(size=128), a.kraft_cardboard(size=128, variant="inner")
    _check(outer, (128, 128, 3))
    _check(inner, (128, 128, 3))
    assert outer[..., 0].mean() - outer[..., 2].mean() > inner[..., 0].mean() - inner[..., 2].mean()
    _check(a.kraft_edge(), (128, 128, 3))


def test_metal_and_concrete():
    _check(a.worn_black_anodised(size=128), (128, 128, 3))
    assert a.worn_black_anodised(size=128).mean() < 0.25  # still black
    _check(a.workshop_concrete(size=128), (128, 128, 3))


def test_write_textures(tmp_path):
    pytest.importorskip("PIL")  # textures are written with Pillow (extra `mujoco`)
    paths = a.write_aloha_textures(tmp_path)
    assert set(paths) == {
        "maple",
        "kraft_outer",
        "kraft_inner",
        "kraft_edge",
        "black_anodised",
        "concrete",
        "painted_steel",
    }
    assert all(p.is_file() and p.stat().st_size > 1000 for p in paths.values())
