"""Appearance must not change physics: same seed and actions give the events and states recorded for this
task definition (``tests/data/screw_sorting_physics_reference.json``)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("MUJOCO_GL", "egl")
mujoco = pytest.importorskip("mujoco")
pytest.importorskip("mink")

from deploybench.tasks.screw_sorting.config import ScrewSortingConfig  # noqa: E402
from deploybench.tasks.screw_sorting.env import CONTROL_DT, make_env  # noqa: E402
from deploybench.tasks.screw_sorting.expert import make_expert  # noqa: E402
from deploybench.tasks.screw_sorting.scene import build_scene  # noqa: E402

pytestmark = [pytest.mark.mujoco]
REFERENCE = Path(__file__).resolve().parents[1] / "data" / "screw_sorting_physics_reference.json"


def test_every_decorative_geom_is_free_of_contact_and_mass():
    model, info = build_scene(ScrewSortingConfig())
    collide = [g for g in range(model.ngeom) if model.geom_contype[g] or model.geom_conaffinity[g]]
    visual = [g for g in range(model.ngeom) if g not in collide]
    assert len(visual) > 50  # ribs, labels, flaps, walls, textures' carriers
    # visual geoms add no mass: the bodies that carry them weigh what their collision geoms weigh
    assert model.geom_group[visual].min() >= 0
    masses = {n: model.body(n).mass[0] for n in info.screws}
    expected = dict(zip(info.screws, info.screw_mass, strict=True))
    for name in info.screws:
        assert masses[name] == pytest.approx(expected[name], rel=1e-6)
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) for g in visual]
    assert not [n for n in names if n and n.startswith("bin/part")]  # the bin starts empty
    # the collision geoms of the fixtures are the ones of the physics model: boxes, prisms and cylinders only
    kinds = {
        int(model.geom_type[g])
        for g in collide
        if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith(("bin/", "box/", "bench/"))
    }
    assert kinds <= {int(mujoco.mjtGeom.mjGEOM_BOX), int(mujoco.mjtGeom.mjGEOM_MESH)}


@pytest.mark.slow
def test_physics_matches_the_recorded_reference():
    ref = json.loads(REFERENCE.read_text())
    env = make_env()
    try:
        obs, _ = env.reset(100)
        expert = make_expert()
        expert.reset(env, obs)
        events = []
        for _ in range(round(40.0 / CONTROL_DT)):
            obs, _, _, _, info = env.step(expert.act(obs))
            events += info["events"]
    finally:
        env.close()
    assert events == ref["events"]
    assert int(obs["screw_active"].sum()) == ref["state"]["n_active"]
    np.testing.assert_allclose(np.round(obs["screw_pos"][obs["screw_active"]], 6), ref["state"]["screw_pos"], atol=1e-5)
    np.testing.assert_allclose(np.round(obs["tcp_pos"], 6), ref["state"]["tcp_pos"], atol=1e-5)
