"""Appearance must not change BoxFolding-v0: same seed + same actions, same physics, states and events.

The packaged scene (maple bench with its far strip, the workshop with shelving, cartons, drums and back wall) is
compared with a copy of the library that wears the bare look: every visual-only geom of the
bench and blank removed and an empty workshop. Two runs are replayed on both: the hold controller, and a fixed open-loop sequence
of TCP targets that takes both grippers to the blank, closes them on it and drags it (so contact happens). Events and
states must be exactly equal. MuJoCo derives ``dof_length`` from every geom of a body, so the scene builder pins the
box's to the value in its ``physics.json``; the workshop is static and adds no degree of freedom.

The workshop is visual only, so nothing stops an arm from passing through it: the last test checks that no collision
geom of the robot comes near it over the replay.
"""

from __future__ import annotations

import os
import re
import shutil

import numpy as np
import pytest

os.environ.setdefault("MUJOCO_GL", "egl")
mujoco = pytest.importorskip("mujoco")
pytest.importorskip("mink")

from deploybench.assets import library  # noqa: E402
from deploybench.tasks.box_folding.env import make_env  # noqa: E402
from deploybench.tasks.common.control import heading_frame  # noqa: E402

pytestmark = pytest.mark.mujoco

SEED = 0
VISUAL_ONLY = re.compile(r'\s*<geom [^>]*contype="0"[^>]*/>')


def _bare_library(tmp_path):
    root = tmp_path / "assets"
    shutil.copytree(library.ASSET_ROOT, root)
    # Keep the static bodies too, so MuJoCo assigns the same body IDs in both models.
    for model in (
        "fixtures/box_folding_bench",
        "objects/folding_box",
        "fixtures/box_folding_jig",
        "fixtures/box_folding_workshop",
    ):
        path = root / model / "v0/model.xml"
        text = path.read_text()
        bare = VISUAL_ONLY.sub("", text)
        assert bare != text, f"no visual-only geom found to strip in {model}"
        path.write_text(bare)
    return root


def _replay(mode="sweep", actions=None, steps=200):
    """Run ``steps`` control steps; with ``actions`` None they are made from the hold pose (``mode`` "hold" or
    "sweep") and returned."""
    env = make_env()
    obs, info = env.reset(SEED)
    events, used, states = list(info["events"]), [], []
    hold = env.hold_action()
    for k in range(steps):
        if actions is not None:
            action = actions[k]
        elif mode == "hold":
            action = hold
        else:
            action = _sweep(hold, k)
        used.append(np.array(action, copy=True))
        obs, _, _, _, info = env.step(action)
        events += info["events"]
        states.append(np.concatenate([env.sim.data.qpos, env.sim.data.qvel]))
    return env, used, events, np.stack(states)


def _sweep(hold: np.ndarray, k: int) -> np.ndarray:
    """Fixed targets: from the rest pose both TCPs go down onto the blank's flat side walls, close and drag it towards -y."""
    a = hold.copy()
    s = min(k / 80.0, 1.0)  # reach
    d = np.clip((k - 110) / 60.0, 0.0, 1.0)  # drag
    for arm, sx in ((0, -1.0), (1, 1.0)):
        i = 8 * arm
        goal = np.array([sx * 0.13, -0.17, 0.003])
        a[i : i + 3] = (1 - s) * hold[i : i + 3] + s * goal + np.array([0.0, -0.05 * d, 0.0])
        a[i + 3 : i + 7] = heading_frame(0.0 if arm == 0 else np.pi, np.radians(70), False)[0]
        a[i + 7] = -1.0 if k > 100 else 1.0
    return a


def test_appearance_does_not_change_physics_or_events(tmp_path, monkeypatch):
    for mode, steps in (("hold", 40), ("sweep", 200)):
        env_a, actions, events_a, states_a = _replay(mode, steps=steps)
        monkeypatch.setattr(library, "ASSET_ROOT", _bare_library(tmp_path / mode))
        env_b, _, events_b, states_b = _replay(mode, actions, steps=steps)
        monkeypatch.undo()
        # really swapped: the look has more geoms than the bare scene
        assert env_a.sim.model.ngeom > env_b.sim.model.ngeom + 25
        assert events_a == events_b
        np.testing.assert_array_equal(states_a, states_b)
        if mode == "sweep":
            assert any(e["type"] == "touch" for e in events_a), "the replay never touched the blank"


@pytest.mark.parametrize("jig", [False, True])
def test_bare_and_dressed_cells_have_identical_sleep_lengths_and_contacts(tmp_path, monkeypatch, jig):
    from deploybench.assets.scenes.box_folding import workcell as box_folding_workcell
    from deploybench.tasks.box_folding.config import BoxFoldingConfig

    def physics():
        cfg = BoxFoldingConfig()
        cfg.jig.enabled = jig
        env = make_env(task_cfg=cfg)
        model = env.sim.model
        solid = (model.geom_contype | model.geom_conaffinity) != 0
        result = [model.dof_length.copy(), model.body_mass.copy(), model.body_inertia.copy()]
        for key in ("bodyid", "type", "size", "pos", "quat", "friction", "solimp", "solref", "contype", "conaffinity"):
            result.append(getattr(model, f"geom_{key}")[solid])
        env.close()
        return result

    dressed = physics()
    monkeypatch.setattr(library, "ASSET_ROOT", _bare_library(tmp_path))
    # The ALOHA mounts are added by the scene builder after the bench XML is loaded.
    monkeypatch.setattr(box_folding_workcell, "_attach_mounts", lambda spec, directory: None)
    for actual, bare in zip(dressed, physics(), strict=True):
        np.testing.assert_array_equal(actual, bare)


def test_the_workshop_stays_clear_of_the_robot_and_the_box():
    """No collision-capable geom of the robot or the box comes within 2 cm of the workshop's drawn geoms over
    the sweep."""
    env, actions, _, _ = _replay()
    m, d = env.sim.model, env.sim.data
    name = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "" for g in range(m.ngeom)]
    shop = np.array([g for g in range(m.ngeom) if name[g].startswith("workshop/")])
    movers = np.array(
        [
            g
            for g in range(m.ngeom)
            if (m.geom_contype[g] or m.geom_conaffinity[g]) and name[g] != "floor" and not name[g].startswith("bench/")
        ]
    )
    assert len(shop) > 15 and len(movers) > 20
    env.reset(SEED)
    closest = 1.0
    c = np.zeros(6)
    for k, a in enumerate(actions):
        env.step(a)
        if k % 8:
            continue
        mujoco.mj_kinematics(m, d)
        gap = np.linalg.norm(d.geom_xpos[shop][:, None] - d.geom_xpos[movers][None], axis=2)
        near = gap < m.geom_rbound[shop][:, None] + m.geom_rbound[movers][None] + 0.1
        for i, j in zip(*np.nonzero(near), strict=True):
            closest = min(closest, mujoco.mj_geomDistance(m, d, int(shop[i]), int(movers[j]), 0.1, c))
    assert closest > 0.02, closest
