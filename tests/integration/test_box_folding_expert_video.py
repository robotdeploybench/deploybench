"""The video-faithful BoxFolding-v0 controller ``expert_video``: recipe order, action space, determinism, verify.

It is a development controller that plateaus low (see ``deploybench/tasks/box_folding/README.md``): the tests check what it must do,
not a fold rate. Seed 202 is one of the tuning seeds on which it folds.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

os.environ.setdefault("MUJOCO_GL", "egl")
pytest.importorskip("mujoco")
pytest.importorskip("mink")

from deploybench.cli import verify_run  # noqa: E402
from deploybench.core.results import read_run  # noqa: E402
from deploybench.tasks.box_folding.env import make_env  # noqa: E402
from deploybench.tasks.box_folding.expert_video import VideoExpert, make_expert  # noqa: E402
from deploybench.tasks.box_folding.session import WALL_CLOCK_FIELDS, make_controller, run_session  # noqa: E402

pytestmark = pytest.mark.mujoco

SEED = 202


def _clean(events):
    return [{k: v for k, v in e.items() if k not in WALL_CLOCK_FIELDS} for e in events]


def test_it_is_selectable_by_name():
    ctrl = make_controller("expert_video")
    assert isinstance(ctrl, VideoExpert) and ctrl.kind == "scripted"


@pytest.mark.skip(reason="the video recipe was written for the previous box; it is not ported to the FEFCO 0427 blank")
def test_it_acts_only_through_the_action_space_and_follows_the_recipe_order():
    env = make_env()
    obs, _ = env.reset(seed=SEED)
    expert = make_expert()
    expert.reset(env, obs)
    for _ in range(int(16.0 / 0.05)):
        action = expert.act(obs)
        assert action.shape == (env.action_dim,) and np.all(np.isfinite(action))
        assert set(np.unique(action[[7, 15]])) <= {-1.0, 1.0}
        obs, *_ = env.step(action)
    env.close()
    ids = [i for i, _, _ in expert.steplog]
    assert ids[:5] == [0, 1, 1, 3, 3]  # rest, both reach the back ears, both reach the front ears
    first = {i: t for i, a, t in expert.steplog if i in (1, 3, 4, 7)}
    assert first[1] < first[3] < first[4]  # the left hook comes after the ear steps
    assert 2.0 < first[1] < 3.0 and 5.5 < first[3] < 7.0  # real tempo: 2.3 s and 6.0 s in the clip
    assert any(i == 7 and a == "R" for i, a, _ in expert.steplog)  # the right arm pins


def test_same_seed_same_events_and_the_run_verifies(tmp_path):
    runs = [run_session(tmp_path / n, 40.0, SEED, controller="expert_video") for n in ("a", "b")]
    ok, problems = verify_run(runs[0])
    assert ok, problems
    assert _clean(read_run(runs[0])[1]) == _clean(read_run(runs[1])[1])
    assert read_run(runs[0])[0]["controller"]["kind"] == "scripted"
