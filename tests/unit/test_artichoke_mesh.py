"""Procedural artichoke heads match their sampled caliber.

The caliber is the widest head width across the bracts. The gripper's graspable width and the
evidence card's caliber distribution are compared against it, so both the collision hull and
the visual mesh must span exactly that width.
"""

import math

import numpy as np
import pytest

pytest.importorskip("trimesh")

from deploybench.embodiments import get  # noqa: E402
from deploybench.tasks.artichoke.assets.artichoke import make_artichoke, sample_shapes, widest_width  # noqa: E402
from deploybench.tasks.artichoke.assets.artichoke_visual import make_visual  # noqa: E402
from deploybench.tasks.artichoke.config import ArtichokeConfig  # noqa: E402
from deploybench.tasks.artichoke.params import graspable_share  # noqa: E402

pytestmark = [pytest.mark.mujoco]  # trimesh ships with the mujoco extra

TOL = 0.02  # relative tolerance on width / caliber


def _caliper_width(points: np.ndarray, n_dir: int = 360) -> float:
    """Widest horizontal span over sampled directions (independent of ``widest_width``)."""
    a = np.linspace(0.0, math.pi, n_dir, endpoint=False)
    proj = np.asarray(points)[:, :2] @ np.stack([np.cos(a), np.sin(a)], axis=1).T
    return float((proj.max(axis=0) - proj.min(axis=0)).max())


@pytest.fixture(scope="module")
def pool():
    ac = ArtichokeConfig()
    shapes = sample_shapes(
        ac.n_pool, ac.shape_seed, ac.d_mean, ac.d_sd, ac.d_min, ac.d_max, ac.h_ratio, ac.stem_len, ac.stem_ratio
    )
    return [(s, *make_artichoke(s)) for s in shapes]


def test_hull_and_visual_width_equal_the_caliber(pool):
    for s, vis, hull in pool:
        assert _caliper_width(hull.vertices) == pytest.approx(s.diameter, rel=TOL)
        assert _caliper_width(vis.vertices) == pytest.approx(s.diameter, rel=TOL)


def test_head_keeps_its_axial_proportions(pool):
    for s, vis, _ in pool:
        z = np.asarray(vis.vertices)[:, 2]
        assert z.min() == pytest.approx(0.0, abs=1e-9)  # stem cut at the body origin
        assert z.max() == pytest.approx(s.stem_len + 1.01 * s.height, rel=1e-9)  # tip cap


def test_graspable_share_follows_the_caliber_distribution(pool):
    w_max = get("i2rt_yam_bimanual").arms[0].max_gripper_width
    hull_ok = np.array([_caliper_width(h.vertices) <= w_max for _, _, h in pool])
    caliber_ok = np.array([s.diameter <= w_max for s, _, _ in pool])
    np.testing.assert_array_equal(hull_ok, caliber_ok)
    assert 1.0 - graspable_share(wmax=w_max) == pytest.approx(0.003, abs=0.001)


def test_widest_width_is_the_planar_diameter():
    rng = np.random.default_rng(0)
    pts = rng.normal(size=(400, 3)) * [0.03, 0.02, 0.05]
    w, (a, b) = widest_width(pts)
    d = np.linalg.norm(pts[:, None, :2] - pts[None, :, :2], axis=-1)
    assert w == pytest.approx(d.max(), rel=1e-12)
    assert np.linalg.norm(pts[a, :2] - pts[b, :2]) == pytest.approx(w, rel=1e-12)


def test_artistic_visual_spans_the_caliber_and_keeps_the_axial_extent(pool):
    for s, _, _ in pool:
        v, f, uv, _ = make_visual(s)
        assert _caliper_width(v) == pytest.approx(s.diameter, rel=TOL)
        assert v[:, 2].min() == pytest.approx(0.0, abs=1e-9)
        assert v[:, 2].max() == pytest.approx(s.stem_len + 1.01 * s.height, rel=1e-9)
        assert np.isfinite(v).all() and f.max() < len(v) and len(uv) == len(v)
        assert uv.min() >= 0.0 and uv.max() <= 1.0


def test_artistic_visual_is_deterministic(pool):
    s = pool[0][0]
    for a, b in zip(make_visual(s), make_visual(s), strict=True):
        np.testing.assert_array_equal(a, b)
