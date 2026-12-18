"""ScrewSorting-v0 on MuJoCo: scene, env API, determinism, robustness, sessions, expert."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest

os.environ.setdefault("MUJOCO_GL", "egl")  # headless rendering; must precede the first mujoco import
mujoco = pytest.importorskip("mujoco")
pytest.importorskip("mink")

from deploybench.assets.library import ASSET_ROOT  # noqa: E402
from deploybench.assets.objects.screws import model as screws  # noqa: E402
from deploybench.cli import verify_run  # noqa: E402
from deploybench.core.fingerprint import fingerprint, recorded_fingerprints  # noqa: E402
from deploybench.core.results import SCHEMA, read_run  # noqa: E402
from deploybench.embodiments import get  # noqa: E402
from deploybench.tasks.screw_sorting import TASK_ID  # noqa: E402
from deploybench.tasks.screw_sorting.config import ScrewSortingConfig  # noqa: E402
from deploybench.tasks.screw_sorting.dynamics import REGION_BOX  # noqa: E402
from deploybench.tasks.screw_sorting.env import CONTROL_DT, REFERENCE_ROBOT, make_env  # noqa: E402
from deploybench.tasks.screw_sorting.metrics import summarize  # noqa: E402
from deploybench.tasks.screw_sorting.scene import build_scene, rest_pose, robot_contacts, robot_self_contacts  # noqa: E402
from deploybench.tasks.screw_sorting.session import WALL_CLOCK_FIELDS, run_session  # noqa: E402

pytestmark = [pytest.mark.mujoco]
RANDOM = "deploybench.tasks.screw_sorting.controllers:make_random"
EXPERT = "deploybench.tasks.screw_sorting.expert:make_expert"


@pytest.fixture(scope="module")
def env():
    e = make_env()
    yield e
    e.close()


def _comparable(events):
    return [{k: v for k, v in e.items() if k not in WALL_CLOCK_FIELDS} for e in events]


def test_scene_free_bodies_are_capped_and_assets_are_packaged(monkeypatch, tmp_path):
    monkeypatch.setenv("DEPLOYBENCH_CACHE", str(tmp_path))  # a default scene must not generate anything
    model, info = build_scene(ScrewSortingConfig())
    assert len(info.screws) == 24  # the cap on free bodies
    free = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
    assert len(free) == 24
    assert model.opt.timestep == 0.005
    assert list(tmp_path.iterdir()) == []
    assert {"head", "top", "bench", "overview"} <= set(info.cameras)
    for t in ScrewSortingConfig().screws.types:
        i = list(info.screw_kind).index(t.kind)
        assert model.body(info.screws[i]).mass[0] == pytest.approx(t.mass, rel=1e-6)


def test_the_screw_model_files_are_standalone():
    for path in (ASSET_ROOT / "objects/screws/v0").glob("*/model.xml"):
        assert mujoco.MjModel.from_xml_path(str(path)).nbody == 2
    for name in ("sorting_bin", "carton", "workbench"):
        assert mujoco.MjModel.from_xml_path(str(ASSET_ROOT / f"fixtures/{name}/v0/model.xml")).ngeom > 3
    assert screws.SCREW_TYPES[0].mass < screws.SCREW_TYPES[2].mass


def test_yam_builds_and_rests_collision_free():
    emb = get(REFERENCE_ROBOT)
    cfg = ScrewSortingConfig()
    model, info = build_scene(cfg, robot=emb, robot_rest=rest_pose(emb))
    data = mujoco.MjData(model)
    for joint, q in info.robot_rest.items():
        data.qpos[model.jnt_qposadr[model.joint(joint).id]] = q
    mujoco.mj_forward(model, data)
    from deploybench.sim.mujoco_backend import MujocoBackend

    backend = MujocoBackend(model, data)
    assert robot_contacts(backend, info) == [] and robot_self_contacts(backend, info) == []


def test_reset_settles_parts_in_the_box(env):
    obs, info = env.reset(seed=3)
    assert info["events"] == [] and info["robot_contacts"] == [] and obs["time"] == 0.0
    cfg = env.cfg
    active = obs["screw_active"]
    assert active.sum() == cfg.screws.n_batch
    assert (obs["screw_region"][active] == REGION_BOX).all()
    z = obs["screw_pos"][active][:, 2]
    assert z.max() < 0.02 and z.min() > cfg.box.floor_h  # lying on the cardboard
    for key in ("robot_qpos", "robot_qpos_cmd", "tcp_pos", "tcp_quat", "gripper_cmd", "screw_pos", "box_xy"):
        assert np.isfinite(obs[key]).all()
    assert obs["tcp_pos"].shape == (2, 3) and env.action_dim == 16


def test_step_returns_the_gymnasium_tuple_and_holds_still(env):
    obs, _ = env.reset(seed=0)
    hold = env.hold_action()
    obs2, reward, terminated, truncated, info = env.step(hold)
    assert (reward, terminated, truncated) == (0.0, False, False) and [e["type"] for e in info["events"]] == ["batch"]
    assert obs2["time"] == pytest.approx(CONTROL_DT)
    for _ in range(40):
        obs2, *_ = env.step(hold)
    assert np.abs(obs2["tcp_pos"] - obs["tcp_pos"]).max() < 0.01  # no drift while holding
    # the parts rest
    still = obs["screw_active"]
    assert np.abs(obs2["screw_pos"][still] - obs["screw_pos"][still]).max() < 0.005


def test_bad_actions_are_rejected(env):
    env.reset(seed=0)
    with pytest.raises(ValueError, match="shape"):
        env.step(np.zeros(5))
    bad = env.hold_action()
    bad[0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        env.step(bad)
    zero_quat = env.hold_action()
    zero_quat[3:7] = 0.0
    with pytest.raises(ValueError, match="zero norm"):
        env.step(zero_quat)
    env.step(None)  # None holds the joint targets


def test_cameras_render(env):
    env.reset(seed=0)
    for cam in ("head", "top", "bench", "robot/left/wrist_cam"):
        img = env.render(cam, 160, 120)
        assert img.shape == (120, 160, 3) and img.std() > 1.0


def _random_rollout(seed, steps=120):
    e = make_env()
    try:
        obs, _ = e.reset(seed=seed)
        rng = np.random.default_rng(1)
        events = []
        for _ in range(steps):
            a = e.hold_action().reshape(-1, 8)
            a[:, :3] += rng.uniform(-0.05, 0.05, (2, 3))
            a[:, 7] = rng.choice([-1.0, 1.0], 2)
            obs, r, _, _, info = e.step(a.reshape(-1))
            events += info["events"]
        return obs, events
    finally:
        e.close()


@pytest.mark.slow
def test_same_seed_and_actions_give_identical_events_and_state():
    a, ea = _random_rollout(7)
    b, eb = _random_rollout(7)
    assert ea == eb
    np.testing.assert_array_equal(a["screw_pos"], b["screw_pos"])
    np.testing.assert_array_equal(a["robot_qpos"], b["robot_qpos"])
    c, _ = _random_rollout(8)
    assert not np.array_equal(a["screw_pos"], c["screw_pos"])


def test_reset_is_repeatable_within_one_env(env):
    first, _ = env.reset(seed=2)
    for _ in range(20):
        env.step(env.hold_action())
    again, _ = env.reset(seed=2)
    np.testing.assert_array_equal(first["screw_pos"], again["screw_pos"])
    np.testing.assert_array_equal(first["tcp_pos"], again["tcp_pos"])


@pytest.fixture(scope="module")
def hold_run(tmp_path_factory):
    return run_session(tmp_path_factory.mktemp("hold") / "run", 10.0, 0, controller="hold")


def test_hold_session_verifies_and_records_provenance(hold_run):
    assert {p.name for p in hold_run.iterdir()} == {"manifest.json", "events.jsonl", "summary.json"}
    ok, problems = verify_run(hold_run)
    assert ok, problems
    man, events, summary = read_run(hold_run)
    assert man["schema"] == SCHEMA and man["task_id"] == TASK_ID
    assert man["task_fingerprint"] == fingerprint(TASK_ID) == recorded_fingerprints()[TASK_ID]
    assert man["embodiment"] == REFERENCE_ROBOT and man["config"] == json.loads(
        json.dumps(ScrewSortingConfig().to_dict())
    )
    assert "session length 10 s" in man["protocol"]["notes"]
    c = summary["counts"]
    assert c["correct"] == 0 and c["left_over"] == c["batch"] == 15  # hold never touches the box
    assert events[-1]["type"] == "session_end" and events[-1]["steps"] == 200
    assert summarize(events)["counts"] == c


def test_random_controller_session_verifies(tmp_path):
    run = run_session(tmp_path / "run", 20.0, 1, controller=RANDOM)
    ok, problems = verify_run(run)
    assert ok, problems
    _, events, summary = read_run(run)
    assert events[-1]["process_counts"]["correct"] == summary["counts"]["correct"]
    times = [e["t"] for e in events]
    assert times == sorted(times)


@pytest.mark.slow
def test_same_seed_same_event_log_through_the_runner(hold_run, tmp_path):
    again = run_session(tmp_path / "run", 10.0, 0, controller="hold")
    assert _comparable(read_run(again)[1]) == _comparable(read_run(hold_run)[1])


def test_unknown_camera_and_controller_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="unknown camera"):
        run_session(tmp_path / "a", 1.0, 0, video_camera="nope")
    with pytest.raises(ValueError, match="unknown controller"):
        run_session(tmp_path / "b", 1.0, 0, controller="nope")


@pytest.mark.slow
def test_scripted_expert_sorts_parts_and_the_run_verifies(tmp_path):
    run = run_session(tmp_path / "run", 45.0, 100, controller=EXPERT)
    ok, problems = verify_run(run)
    assert ok, problems
    man, events, summary = read_run(run)
    assert man["controller"]["kind"] == "scripted"
    c = summary["counts"]
    assert c["correct"] >= 3 and c["wrong"] <= 1  # development bar, not a result
    sorted_events = [e for e in events if e["type"] == "sorted"]
    assert all(e["compartment_kind"] == e["kind"] for e in sorted_events if e["result"] == "correct")
