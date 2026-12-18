"""Appearance must not change the benchmark: same seed + same actions, same physics and events.

The packaged heads are compared with a copy that wears the plain reference look. The actions are
recorded from the scripted expert on one and replayed on the other, so both runs include contact
with the heap. Events and states must be exactly equal.

MuJoCo derives ``dof_length`` (the length scale of its sleep test) from every geom of a body,
non-colliding ones included, so the scene builder pins it to the value in each head's
``physics.json``. The second case removes that pin and shows the runs then differ.
"""

from __future__ import annotations

import json
import os
import shutil

import numpy as np
import pytest

os.environ.setdefault("MUJOCO_GL", "egl")
pytest.importorskip("mujoco")
pytest.importorskip("mink")

from deploybench.assets import library  # noqa: E402
from deploybench.assets.objects.artichoke.model import ArtichokeShape, make_artichoke, write_reference_visual  # noqa: E402
from deploybench.assets.scenes.artichoke_loading import workcell as peeler_workcell  # noqa: E402
from deploybench.tasks.artichoke.env import ArtichokeLoadingEnv  # noqa: E402
from deploybench.tasks.artichoke.expert import make_expert  # noqa: E402

pytestmark = pytest.mark.mujoco

SEED = 0
STEPS = 300  # 15 s of machine time at 20 Hz


def _rollout(actions=None):
    env = ArtichokeLoadingEnv()
    expert = make_expert() if actions is None else None
    obs, info = env.reset(SEED)
    events, used = list(info["events"]), []
    if expert is not None:
        expert.reset(env, obs)
    states = []
    for k in range(STEPS):
        action = expert.act(obs) if expert is not None else actions[k]
        used.append(None if action is None else np.array(action, copy=True))
        obs, _, _, _, info = env.step(action)
        events += info["events"]
        states.append(np.concatenate([env.sim.data.qpos, env.sim.data.qvel]))
    return env, used, events, np.stack(states)


def _reference_library(tmp_path):
    root = tmp_path / "assets"
    shutil.copytree(library.ASSET_ROOT, root)
    objects = root / "objects/artichoke/v0"
    for entry in json.loads((objects / "catalog.json").read_text())["objects"]:
        directory = (objects / entry["model"]).parent
        write_reference_visual(make_artichoke(ArtichokeShape(**entry["shape"]))[0], directory)
    return root


@pytest.mark.parametrize("pinned", [True, False])
def test_appearance_does_not_change_physics_or_events(tmp_path, monkeypatch, pinned):
    if not pinned:
        monkeypatch.setattr(peeler_workcell, "pin_dof_lengths", lambda *args: None)
    env_a, actions, events_a, states_a = _rollout()
    monkeypatch.setattr(library, "ASSET_ROOT", _reference_library(tmp_path))
    env_b, _, events_b, states_b = _rollout(actions)

    name = "artichoke_000/vis"
    assert env_a.sim.model.mesh(name).facenum[0] != env_b.sim.model.mesh(name).facenum[0]  # really swapped
    assert any(e["type"] != "hole" for e in events_a)
    if pinned:
        assert events_a == events_b
        np.testing.assert_array_equal(states_a, states_b)
    else:
        assert not np.array_equal(states_a, states_b)


def test_pinned_sleep_length_is_the_reference_one(tmp_path, monkeypatch):
    """``physics.json`` holds what MuJoCo itself derives from the reference look (to rounding)."""
    pinned = np.array(ArtichokeLoadingEnv().sim.model.dof_length)
    monkeypatch.setattr(peeler_workcell, "pin_dof_lengths", lambda *args: None)
    monkeypatch.setattr(library, "ASSET_ROOT", _reference_library(tmp_path))
    np.testing.assert_allclose(pinned, ArtichokeLoadingEnv().sim.model.dof_length, rtol=1e-12)
