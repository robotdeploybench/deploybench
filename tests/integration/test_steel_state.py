"""Check the Steel mirror on CPU without requiring Newton or a CUDA device."""

import numpy as np
import pytest

mj = pytest.importorskip("mujoco")
from deploybench.sim.steel_state import FreeJointMap  # noqa: E402

pytestmark = pytest.mark.mujoco


def _model(n):
    hinge = '<body><joint/><geom type="sphere" size=".01"/></body>'
    free = '<body><freejoint/><geom type="sphere" size=".01" pos=".3 -.15 .6"/></body>'
    return mj.MjModel.from_xml_string(f"<mujoco><worldbody>{hinge}{(free + hinge) * n}</worldbody></mujoco>")


def _scalar(model, q, v, to_steel):
    """The original per-body conversion, including its rounding on uploads."""
    for j in np.flatnonzero(model.jnt_type == mj.mjtJoint.mjJNT_FREE):
        p, d = model.jnt_qposadr[j], model.jnt_dofadr[j]
        quat, linear, omega = q[p + 3 : p + 7], v[d : d + 3], v[d + 3 : d + 6]
        if not to_steel:
            quat[:] = np.roll(quat, 1)
        mat = np.empty(9)
        mj.mju_quat2Mat(mat, quat)
        rot = mat.reshape(3, 3)
        offset = rot @ model.body_ipos[model.jnt_bodyid[j]]
        if to_steel:
            quat[:] = np.roll(quat, -1)
            omega[:] = rot @ omega
            linear += np.cross(omega, offset)
        else:
            linear -= np.cross(omega, offset)
            omega[:] = rot.T @ omega


@pytest.mark.parametrize("n", [0, 1, 80])
@pytest.mark.parametrize("to_steel", [True, False])
def test_mirror_matches_scalar_with_interleaved_joints(n, to_steel):
    model = _model(n)
    layout = FreeJointMap(model)
    rng = np.random.default_rng(17)
    dtype = np.float32 if to_steel else np.float64
    for _ in range(3):
        # Extra tail coordinates can occur when a loop closure is appended.
        q = rng.normal(size=model.nq + 4).astype(dtype)
        v = rng.normal(size=model.nv + 3).astype(dtype)
        expected_q, expected_v = q.copy(), v.copy()
        _scalar(model, expected_q, expected_v, to_steel)
        layout.convert(q, v, model.body_ipos, to_steel=to_steel)
        np.testing.assert_array_equal(q, expected_q)
        np.testing.assert_array_equal(v, expected_v)


def test_filter_pairs_preserve_original_shape_order():
    pytest.importorskip("newton")
    from deploybench.sim.steel_scene import _filters

    model = mj.MjModel.from_xml_string("""
        <mujoco>
          <default><geom type="sphere" size=".02"/></default>
          <worldbody>
            <geom/><geom/>
            <body name="parent">
              <joint/><geom/>
              <body><geom/></body>
              <body name="child"><joint/><geom/></body>
            </body>
            <body name="other"><joint/><geom/></body>
            <body name="isolated"><joint/><geom contype="2" conaffinity="2"/></body>
          </worldbody>
          <contact><exclude body1="parent" body2="other"/></contact>
        </mujoco>
    """)

    class Pairs:
        def __init__(self):
            self.pairs = []

        def add_shape_collision_filter_pair(self, a, b):
            self.pairs.append((a, b))

    builder = Pairs()
    _filters(builder, model, np.arange(model.ngeom))
    # Static-static pairs never reach the solver. Keep welded, parent-child,
    # explicitly excluded and disjoint-mask pairs, ordered by later shape.
    assert builder.pairs == [(2, 3), (2, 4), (3, 4), (2, 5)] + [(i, 6) for i in range(6)]


def test_free_part_friction_preserves_mjcf_dimensions_and_lengths():
    newton = pytest.importorskip("newton")
    import warp as wp

    from deploybench.sim.steel_scene import build_steel_scene

    model = mj.MjModel.from_xml_string("""
        <mujoco>
          <default><geom type="sphere" size=".01" friction=".8 .002 .0003"/></default>
          <worldbody>
            <body><freejoint/><geom condim="3"/></body>
            <body><freejoint/><geom condim="4"/></body>
            <body><freejoint/><geom condim="6"/></body>
          </worldbody>
        </mujoco>
    """)
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    with wp.ScopedDevice("cpu"):
        world, *_ = build_steel_scene(model, data)
    mode = newton.ShapeFrictionMode
    assert world.shape_material_friction_mode.numpy().tolist() == [
        mode.SLIDING,
        mode.SLIDING_TORSIONAL,
        mode.SLIDING_TORSIONAL_ROLLING,
    ]
    np.testing.assert_allclose(world.shape_material_mu_torsional.numpy()[1:], 0.002)
    np.testing.assert_allclose(world.shape_material_mu_rolling.numpy()[2], 0.0003)
