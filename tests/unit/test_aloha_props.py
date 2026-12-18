"""The workshop props are built from primitives by code: valid triangles, sane extents, loadable files."""

import numpy as np
import pytest

from deploybench.assets.environments.box_folding_workshop import model as workshop
from deploybench.assets.environments.box_folding_workshop import props as p


def test_parts_are_valid_meshes():
    parts = p.workshop_parts()
    assert {x.name for x in parts} >= {"steel", "maple_top", "cartons", "tool_red"}
    for part in parts:
        v, f = np.array(part.verts), np.array(part.faces)
        assert len(v) == len(part.uvs) and f.max() < len(v) and f.min() >= 0
        area = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)
        assert (area > 1e-9).all(), part.name  # no degenerate triangle
        assert v[:, 2].min() >= -1e-6 and v[:, 2].max() < 3.5  # standing on the floor, under 3.5 m


def test_scale_and_write(tmp_path):
    pytest.importorskip("PIL")  # textures are written with Pillow (extra `mujoco`)
    assert np.allclose(np.array(p.workshop_parts(0.5)[0].verts), 0.5 * np.array(p.workshop_parts()[0].verts))
    specs = p.write_workshop_props(tmp_path)
    assert all(s["obj"].is_file() and s["obj"].read_text().startswith("v ") for s in specs)
    assert any(s["texture"] is not None for s in specs)


def test_both_box_folding_shelves_leave_clearance_between_props(monkeypatch):
    lower, upper = [], []
    params = workshop.workshop_parameters()
    closed_carton, tote = p._closed_carton, p._tote

    def record_closed(part, tape, centre, *args, **kwargs):
        start, tape_start = len(part.verts), len(tape.verts)
        closed_carton(part, tape, centre, *args, **kwargs)
        vertices = np.asarray(part.verts[start:] + tape.verts[tape_start:])
        if tape.name == "carton_tape":
            # Include the sealing tape in the lower shelf's clearance check.
            assert vertices[:, 2].max() > np.asarray(part.verts[start:])[:, 2].max()
            lower.append(params["x"] + params["scale"] * vertices[:, 0])
        elif centre[0] >= 0:
            upper.append(vertices[:, 0])

    def record_tote(part, centre, *args):
        start = len(part.verts)
        tote(part, centre, *args)
        if centre[0] >= 0:
            upper.append(np.asarray(part.verts[start:])[:, 0])

    monkeypatch.setattr(p, "_closed_carton", record_closed)
    monkeypatch.setattr(p, "_tote", record_tote)
    p.workshop_parts()
    workshop._clutter_parts(params)

    for shelf, count in ((lower, 2), (upper, 4)):
        assert len(shelf) == count
        bounds = sorted((coords.min(), coords.max()) for coords in shelf)
        assert all(
            right_min - left_max >= 0.02 for (_, left_max), (right_min, _) in zip(bounds[:-1], bounds[1:], strict=True)
        )
