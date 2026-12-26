"""Tape wear has a fixed RNG budget even when the marking is off the bench."""

import numpy as np
import pytest

from deploybench.assets.materials import packing_paint as paint


@pytest.mark.parametrize("rect", [(0.002, -0.01, 0.01, 0.012), (-1, -1, 0, 0), (2, 2, 3, 3)])
def test_tape_matches_full_blend_and_next_draw(rect):
    coords = np.linspace(-0.02, 0.02, 81)
    u, v = np.meshgrid(coords, coords[::-1])
    img = np.random.default_rng(23).random((*u.shape, 3))
    before = img.copy()
    colour = (0.92, 0.78, 0.14)
    rng, reference = np.random.default_rng(71), np.random.default_rng(71)

    actual = paint.tape_strip(img, u, v, rect, colour, rng, 0.45)

    distance = paint.rect_distance(u, v, *rect)
    wear = paint.noise(reference, u.shape, (40, 40)) + 0.5 * paint.noise(reference, u.shape, (120, 120))
    alpha = 0.45 * (1 - 0.6 * paint.smooth(0.2, 0.9, wear))[..., None]
    expected = np.where(distance[..., None] == 0, before * (1 - alpha) + colour * alpha, before)
    expected[(distance < 0.0012) & (distance > 0)] *= 0.7
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(img, before)
    assert not np.shares_memory(img, actual)
    assert rng.random() == reference.random()


def test_plane_tape_matches_full_grid_through_overlaps_and_clipping():
    u, v = paint.plane_coords(257, (0.0, 0.20), (-0.12, 0.12))
    img = np.random.default_rng(7).random((*u.shape, 3))
    expected = img.copy()
    rng, reference = np.random.default_rng(71), np.random.default_rng(71)
    colour = (0.92, 0.78, 0.14)
    for rect in [
        (0.02, -0.08, 0.18, 0.06),
        (-0.1, -0.02, 0.055, 0.25),
        (0.2, -0.08, 0.21, 0.08),  # dust only
        (0.3, 0.3, 0.4, 0.4),  # outside both axes
        (0.03, -0.11, 0.04, -0.09),
    ]:
        expected = paint.tape_strip(expected, u, v, rect, colour, reference, 0.45)
        paint.tape_strip_on_plane(img, u, v, rect, colour, rng, 0.45)
        np.testing.assert_array_equal(img, expected)
    assert rng.random() == reference.random()
