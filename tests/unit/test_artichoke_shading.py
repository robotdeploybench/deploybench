"""An overlapping bract shades its neighbour without repeatedly sampling the same profile."""

import numpy as np

from deploybench.tasks.artichoke.assets.artichoke_visual import _bract_shade


def test_profile_is_sampled_once_per_bract_and_resolution():
    angle, z = np.meshgrid(np.linspace(-0.4, 0.4, 7), np.linspace(0.02, 0.05, 8))
    surfaces = [np.stack((np.full_like(z, radius), angle, z), axis=-1) for radius in (0.03, 0.029)]
    calls = []

    def profile(grid):
        calls.append(grid.shape)
        return np.full_like(grid, 0.029)

    outer, inner = _bract_shade(surfaces, 0, 0.07, profile)
    np.testing.assert_array_equal(outer, np.ones_like(outer))
    assert inner.mean() < outer.mean()
    # One height-field sample and one texture-tile sample per bract, independent of ray count.
    assert len(calls) == 2 * len(surfaces)
