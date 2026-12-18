"""BoxFolding-v0 end to end on MuJoCo: scene, environment layout, sessions, verification, determinism."""

from __future__ import annotations

import importlib
import os

import numpy as np
import pytest

os.environ.setdefault("MUJOCO_GL", "egl")  # headless rendering; must precede the first mujoco import
pytest.importorskip("mujoco")
pytest.importorskip("mink")

from deploybench.cli import verify_run  # noqa: E402
from deploybench.core.registry import spec  # noqa: E402
from deploybench.core.results import read_run  # noqa: E402
from deploybench.embodiments import get  # noqa: E402
from deploybench.tasks.box_folding import TASK_ID  # noqa: E402
from deploybench.tasks.box_folding.config import BoxFoldingConfig  # noqa: E402
from deploybench.tasks.box_folding.envspec import ENV_SPEC, symbols  # noqa: E402
from deploybench.tasks.box_folding.scene import (  # noqa: E402
    build_scene,
    rest_pose,
    robot_contacts,
    robot_self_contacts,
    set_robot_rest,
)
from deploybench.tasks.box_folding.session import WALL_CLOCK_FIELDS, run_session, summary_line  # noqa: E402

pytestmark = pytest.mark.mujoco

REFERENCE = "aloha_bimanual"
OTHER_CARDS = ["franka_fr3_duo_robotiq2f85"]


def test_the_task_is_registered_with_every_hook():
    s = spec(TASK_ID)
    assert s.status == "in-development" and s.assets and s.env_spec and s.viewer and s.aggregator and s.asset_builder
    for entry in (s.entry_point, s.runner, s.summarizer, s.aggregator, s.asset_builder):
        module, _, attr = entry.partition(":")
        assert hasattr(importlib.import_module(module), attr)


@pytest.mark.parametrize("robot", [None, REFERENCE, "i2rt_yam_bimanual"])
def test_scene_builds_and_the_rest_pose_is_collision_free(robot):
    from deploybench.sim.mujoco_backend import MujocoBackend

    cfg = BoxFoldingConfig()
    emb = get(robot) if robot else None
    model, scene = build_scene(cfg, robot=emb, robot_rest=rest_pose(emb) if emb else None)
    assert scene.floor_z == cfg.floor_z and scene.box == "blank/body" and len(scene.creases) == 6
    assert {"cam_front", "top", "overview"} <= set(scene.cameras)
    if emb is not None:
        sim = MujocoBackend(model)
        set_robot_rest(sim, scene)
        sim.step(40)
        assert robot_contacts(sim, scene) == [] and robot_self_contacts(sim, scene) == []
        sim.close()


@pytest.fixture(scope="module")
def env():
    from deploybench.tasks.box_folding.env import make_env

    e = make_env()
    yield e
    e.close()


def test_observation_and_action_follow_the_env_spec(env):
    obs, info = env.reset(seed=0)
    shapes = ENV_SPEC.shapes({"n_arms": len(env.arm_names), "n_joints": len(env.robot_joints), **symbols(env)})
    assert env.embodiment.id == REFERENCE and set(obs) == set(ENV_SPEC.names())
    for name, shape in shapes.items():
        assert np.asarray(obs[name]).shape == shape, name
    obs, reward, terminated, truncated, info = env.step(None)
    assert (reward, terminated, truncated) == (0.0, False, False) and "events" in info
    assert env.action_dim == ENV_SPEC.action.per_arm * len(env.arm_names)


def test_reset_with_a_seed_repeats(env):
    a, _ = env.reset(seed=4)
    for _ in range(5):
        env.step(env.hold_action())
    b, _ = env.reset(seed=4)
    assert all(np.array_equal(a[k], b[k]) for k in a)


SECONDS = 10.0


@pytest.fixture(scope="module")
def hold_run(tmp_path_factory):
    return run_session(tmp_path_factory.mktemp("hold") / "run", SECONDS, 0, controller="hold")


def test_hold_session_writes_a_verifiable_run(hold_run):
    ok, problems = verify_run(hold_run)
    assert ok, problems
    _, events, summary = read_run(hold_run)
    assert summary["counts"]["folded"] == 0 and summary["counts"]["blanks"] == 1 and summary["task_id"] == TASK_ID
    assert summary["clocks"]["sim_s"] == pytest.approx(SECONDS)
    assert summary_line(summary).startswith("folded 0")


def test_random_controller_session_verifies_and_repeats(tmp_path):
    runs = [run_session(tmp_path / n, 5.0, 2, controller="random") for n in "ab"]
    for run in runs:
        ok, problems = verify_run(run)
        assert ok, problems
    clean = [[{k: v for k, v in e.items() if k not in WALL_CLOCK_FIELDS} for e in read_run(r)[1]] for r in runs]
    assert clean[0] == clean[1]


def test_the_blank_rests_flat_on_the_bench_and_stays_put_while_the_arms_hold():
    from deploybench.tasks.box_folding.env import make_env

    env = make_env()
    obs, _ = env.reset(seed=1)
    angles = obs["crease_angle"].copy()
    pos = obs["box_pos"].copy()
    for _ in range(100):  # 5 s
        obs, *_ = env.step(env.hold_action())
    assert np.abs(obs["box_pos"] - pos).max() < 2e-3 and np.abs(obs["crease_angle"] - angles).max() < 0.02
    assert abs(obs["box_pos"][2] - env.cfg.box.board_t / 2) < 1e-3 and list(obs["crease_locked"][:4]) == [False] * 3 + [
        True
    ]  # only the pre-creased back wall starts locked
    env.close()


def test_folding_the_creases_by_hand_engages_the_locks_and_is_judged_folded():
    """Physics + process: the snap locks hold the walls at 90 degrees, the judge sees an open box."""
    from deploybench.tasks.box_folding.assets.folding_box import HINGES
    from deploybench.tasks.box_folding.env import make_env

    env = make_env()
    env.reset(seed=0)
    events = []
    for h in ("front", "back", "end_pos", "end_neg"):  # the FEFCO 0427 order
        env.sim.set_joint_state(env.scene.creases[HINGES.index(h)], np.pi / 2)
        for _ in range(10):
            obs, reward, *_, info = env.step(env.hold_action())
            events += info["events"]  # the back wall starts up, so only three walls report side_up
    assert np.abs(obs["crease_angle"][:4] - np.pi / 2).max() < 0.03 and obs["crease_locked"][:4].all()
    assert "folded" not in [e["type"] for e in events]  # the side walls' inner leaves still stand
    for side in ("pos", "neg"):  # push both inner leaves over, as the gripper does
        for leaf in ("ridge", "inner"):
            env.sim.set_joint_state(f"blank/fbox_jf_{leaf}_{side}", np.pi / 2)
        for _ in range(10):
            obs, reward, *_, info = env.step(env.hold_action())
            events += info["events"]
    for _ in range(40):  # the fold stands released for the hold time
        obs, reward, *_, info = env.step(env.hold_action())
        events += info["events"]
    kinds = [e["type"] for e in events]
    assert kinds.count("locked") == 4 and kinds.count("side_up") == 3 and kinds.count("folded") == 1
    assert ENV_SPEC.reward.of(events) == 1.0
    env.close()


@pytest.mark.parametrize("robot", [*OTHER_CARDS, "franka_panda_pair_robotiq2f85"])
def test_folding_rejects_other_stations(robot):
    with pytest.raises(ValueError, match="supports only aloha_bimanual"):
        build_scene(BoxFoldingConfig(), robot=get(robot))
