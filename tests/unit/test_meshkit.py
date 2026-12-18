"""The mesh kit: closed, outward-facing shapes of the asked size (no simulator)."""

import numpy as np
import pytest

from deploybench.tasks.common.assets import geometry as meshkit
from deploybench.tasks.common.assets.fixtures import tslot


def _volume(shape) -> float:
    v, f = shape
    return float(np.einsum("ij,ij->i", v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])).sum() / 6)


def _open_edges(shape) -> int:
    """Edges that are not shared by exactly two triangles, on vertices merged by position."""
    v, f = shape
    _, index = np.unique(np.round(v, 7), axis=0, return_inverse=True)
    f = index.reshape(-1)[f]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    edges = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return int((counts != 2).sum())


SHAPES = {
    "rounded_box": (meshkit.rounded_box((0.10, 0.06, 0.04), 0.005), 0.10 * 0.06 * 0.04, (0.10, 0.06, 0.04)),
    "cylinder": (meshkit.cylinder(0.02, 0.05, 32, 0.002), np.pi * 0.02**2 * 0.05, (0.04, 0.04, 0.05)),
    "plate": (
        meshkit.plate(meshkit.rounded_rectangle(0.20, 0.10, 0.01), 0.006, 0.001),
        0.20 * 0.10 * 0.006,
        (0.20, 0.10, 0.006),
    ),
    "profile": (
        meshkit.prism(tslot.outline(tslot.MODULE, tslot.MODULE) * 0.5, 0.3),
        0.02 * 0.02 * 0.3,
        (0.02, 0.02, 0.3),
    ),
}


@pytest.mark.parametrize("name", SHAPES)
def test_shapes_are_closed_face_outward_and_have_the_asked_size(name):
    shape, solid, size = SHAPES[name]
    assert _open_edges(shape) == 0
    volume = _volume(shape)
    assert 0.45 * solid < volume <= solid * 1.0001  # outward faces, never more than the block it is cut from
    v = shape[0]
    assert np.allclose(v.max(axis=0) - v.min(axis=0), size, atol=1e-6)


def test_a_mesh_collects_turned_and_moved_shapes_and_writes_an_obj(tmp_path):
    mesh = meshkit.Mesh()
    assert not mesh
    mesh.add(meshkit.cylinder(0.01, 0.2, 12), (1.0, 0.0, 0.0), "x")
    mesh.add(meshkit.cylinder(0.01, 0.2, 12), (0.0, 2.0, 0.0), "y")
    v = mesh.verts
    first, second = v[: len(v) // 2], v[len(v) // 2 :]
    assert np.allclose(first.max(axis=0) - first.min(axis=0), (0.2, 0.02, 0.02), atol=1e-3)
    assert np.allclose(second.max(axis=0) - second.min(axis=0), (0.02, 0.2, 0.02), atol=1e-3)
    assert _volume((v, mesh.faces)) > 0
    text = mesh.write(tmp_path / "m.obj").read_text()
    assert text.startswith("v ") and "\nf " in text and "vn" not in text
