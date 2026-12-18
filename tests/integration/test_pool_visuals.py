"""Repeated product visuals share storage without joining the bodies or their materials."""

import shutil

import numpy as np
import pytest

from deploybench.core.assets import asset_path

mujoco = pytest.importorskip("mujoco")

from deploybench.tasks.common.assets.workcell_common import attach_pool_body  # noqa: E402

pytestmark = pytest.mark.mujoco


def _pair(path, *, share):
    spec = mujoco.MjSpec()
    sources = {} if share else None
    for i in range(2):
        attach_pool_body(spec, path, f"piece{i}", [0, 0, 0.1 * i], visual_sources=sources)
    return spec.compile()


def test_pool_retains_independent_materials_and_dynamics():
    path = asset_path("objects/product_box/v0/model.xml")
    original = _pair(path, share=False)
    shared = _pair(path, share=True)
    assert original.ntex == original.nmesh == 2
    assert shared.ntex == shared.nmesh == 1
    assert shared.nmat == 2
    for key in ("body_mass", "body_inertia", "geom_type", "geom_pos", "geom_quat", "geom_size", "dof_length"):
        np.testing.assert_array_equal(getattr(shared, key), getattr(original, key))
    for i in range(2):
        name = f"piece{i}"
        assert shared.body(name).id == original.body(name).id
        assert shared.geom(name + "/vis").dataid[0] == 0
        np.testing.assert_array_equal(
            shared.material(name + "/print").texid >= 0, original.material(name + "/print").texid >= 0
        )
    shared.material("piece0/print").rgba[0] = 0.0
    assert shared.material("piece1/print").rgba[0] == 1.0


def test_same_filename_in_a_different_directory_is_a_distinct_asset(tmp_path):
    folder = asset_path("objects/product_box/v0")
    copied = shutil.copytree(folder, tmp_path / "different")
    spec = mujoco.MjSpec()
    sources = {}
    for i, root in enumerate((folder, copied, folder, copied)):
        attach_pool_body(spec, root / "model.xml", f"piece{i}", [0, 0, i * 0.1], visual_sources=sources)
    model = spec.compile()
    assert model.ntex == model.nmesh == 2
    assert [model.geom(f"piece{i}/vis").dataid[0] for i in range(4)] == [0, 1, 0, 1]


def test_collision_mesh_is_not_shared():
    path = next((asset_path("objects/artichoke/v0")).rglob("model.xml"))
    model = _pair(path, share=True)
    assert model.geom("piece0/visual").dataid[0] == model.geom("piece1/visual").dataid[0]
    assert model.geom("piece0/collision").dataid[0] != model.geom("piece1/collision").dataid[0]
