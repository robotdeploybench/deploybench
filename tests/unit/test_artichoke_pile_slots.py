"""Check peeler reset sampling against the original NumPy rejection test."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from deploybench.tasks.artichoke.config import ArtichokeTaskConfig
from deploybench.tasks.artichoke.dynamics import PILE_SPACING, PeelerProcess


def _reference(cfg, rng, n):
    g, ac = cfg.geom, cfg.artichoke
    r0 = max(g.pile_guide_radius + 0.045, ac.pile_r_min)
    r1 = g.tray_radius - 0.06
    half = math.radians(ac.pile_sector_deg)
    slots = []
    for layer in range(6):
        placed = []
        for _ in range(3000):
            if len(slots) == n:
                return slots
            r = math.sqrt(rng.uniform(r0**2, max((r1 - 0.035 * layer) ** 2, r0**2 + 1e-4)))
            a = math.radians(g.loading_angle_deg) + rng.uniform(-half, half)
            point = np.array([r * math.cos(a), r * math.sin(a), layer])
            if all(np.linalg.norm(point[:2] - other[:2]) >= PILE_SPACING for other in placed):
                placed.append(point)
                slots.append(point)
    return slots


@pytest.mark.parametrize("seed,count", [(0, 1), (7, 10), (31, 10), (42, 60)])
def test_pile_matches_reference_including_subsequent_rng_state(seed, count):
    proc = SimpleNamespace(cfg=ArtichokeTaskConfig(), rng=np.random.default_rng(seed))
    control = np.random.default_rng(seed)
    expected = _reference(proc.cfg, control, count)
    actual = PeelerProcess._pile_slots(proc, count)
    np.testing.assert_array_equal(actual, expected)
    assert proc.rng.bit_generator.state == control.bit_generator.state
