"""The scripted BoxFolding-v0 expert on the reference robot: it folds a blank, repeats exactly, verifies, stays in bounds.

Seed 202 is one of the four tuning seeds (200-203); the unseen-seed numbers are in ``deploybench/tasks/box_folding/README.md``.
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
from deploybench.tasks.box_folding.expert import ScriptedExpert, make_expert  # noqa: E402
from deploybench.tasks.box_folding.session import WALL_CLOCK_FIELDS, run_session  # noqa: E402

pytestmark = pytest.mark.mujoco

EXPERT = "deploybench.tasks.box_folding.expert:make_expert"
SEED, SECONDS = 202, 50.0  # the expert folds this blank within this time


def _clean(events):
    return [{k: v for k, v in e.items() if k not in WALL_CLOCK_FIELDS} for e in events]


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("expert")
    return [run_session(root / name, SECONDS, SEED, controller=EXPERT) for name in ("a", "b")]


def test_the_expert_folds_a_blank_and_the_run_verifies(runs):
    ok, problems = verify_run(runs[0])
    assert ok, problems
    _, events, summary = read_run(runs[0])
    assert summary["counts"]["folded"] == 1 and summary["counts"]["dropped"] == 0
    folded = [e for e in events if e["type"] == "folded"]
    assert folded and folded[0]["after_s"] < 48.0  # the clip's robot needs 18-22 s; this expert is slower
    manifest = read_run(runs[0])[0]
    assert manifest["controller"]["kind"] == "scripted"


def test_the_same_seed_gives_the_same_events(runs):
    assert _clean(read_run(runs[0])[1]) == _clean(read_run(runs[1])[1])


def test_the_expert_acts_only_through_the_action_space():
    from deploybench.tasks.box_folding.env import make_env

    env = make_env()
    obs, _ = env.reset(seed=SEED)
    expert = make_expert()
    assert isinstance(expert, ScriptedExpert) and expert.kind == "scripted"
    expert.reset(env, obs)
    for _ in range(40):
        action = expert.act(obs)
        assert action.shape == (env.action_dim,) and np.all(np.isfinite(action))
        assert set(np.unique(action[[7, 15]])) <= {-1.0, 1.0}
        obs, *_ = env.step(action)
    env.close()


def test_the_expert_grasps_and_lifts_the_blank_by_friction_alone():
    """The floor panel is carried off the bench (above 10 cm) while it is the gripper's pinch that holds it: the
    only thing that can raise a 2.5 mm board there. No weld or constraint exists between gripper and board."""
    from deploybench.tasks.box_folding.env import make_env

    env = make_env()
    obs, _ = env.reset(seed=SEED)
    expert = make_expert()
    expert.reset(env, obs)
    top, held = 0.0, 0
    for _ in range(int(30.0 / 0.05)):
        obs, *_ = env.step(expert.act(obs))
        z = float(obs["box_pos"][2])
        top = max(top, z)
        held += z > 0.05
    env.close()
    assert top > 0.10 and held * 0.05 > 10.0  # lifted high, and carried for more than 10 s


def test_yam_regrasps_and_releases_a_stable_box(tmp_path):
    run = run_session(tmp_path / "yam", 50, 0, controller=EXPERT, robot="i2rt_yam_bimanual")
    assert verify_run(run)[0]
    manifest, events, summary = read_run(run)
    assert manifest["embodiment"] == "i2rt_yam_bimanual"
    assert {e["arm"] for e in events if e["type"] == "touch"} == {"left", "right"}
    assert {e["panel"] for e in events if e["type"] == "tucked"} == {"end_pos", "end_neg"}
    assert summary["counts"]["folded"] == 1 and summary["counts"]["dropped"] == 0
    assert any(e["type"] == "blank_removed" and e["result"] == "folded" for e in events)
