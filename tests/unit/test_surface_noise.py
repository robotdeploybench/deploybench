"""Surface textures must preserve every sample and the next procedural random draw."""

import numpy as np
import pytest

from deploybench.tasks.common.assets.fixtures.surfaces import noise


def _reference(rng, shape, cells):
    """Bilinear interpolation from the original four corners per pixel."""
    (h, w), (cy, cx) = shape, cells
    g = rng.uniform(-1.0, 1.0, (cy + 1, cx + 1))
    y, x = np.linspace(0, cy, h, endpoint=False), np.linspace(0, cx, w, endpoint=False)
    iy, ix = y.astype(int), x.astype(int)
    fy, fx = y - iy, x - ix
    fy, fx = (fy * fy * (3 - 2 * fy))[:, None], (fx * fx * (3 - 2 * fx))[None, :]
    a = g[np.ix_(iy, ix)] * (1 - fx) + g[np.ix_(iy, ix + 1)] * fx
    b = g[np.ix_(iy + 1, ix)] * (1 - fx) + g[np.ix_(iy + 1, ix + 1)] * fx
    return a * (1 - fy) + b * fy


@pytest.mark.parametrize(
    "shape,cells",
    [((97, 123), (3, 9)), ((1, 83), (1, 13)), ((13, 7), (13, 7)), ((5, 13), (80, 40))],
)
def test_noise_matches_original_grid_and_rng(shape, cells):
    reference, actual = np.random.default_rng(71), np.random.default_rng(71)
    np.testing.assert_array_equal(noise(actual, shape, cells), _reference(reference, shape, cells))
    assert actual.random() == reference.random()
