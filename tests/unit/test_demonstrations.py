import argparse
from types import SimpleNamespace

import numpy as np
import pytest

from deploybench.demonstrations.motion import transfer_motion
from deploybench.demonstrations.rollout import rollout
from deploybench.scripts.demos import seeds


def test_training_seeds():
    assert seeds("100:300") == range(100, 300)
    for value in ("19:100", "100:100", "300:100", "100"):
        with pytest.raises(argparse.ArgumentTypeError):
            seeds(value)


@pytest.mark.parametrize("mode", ["curved", "ocbench"])
def test_curves_are_seeded_and_preserve_grip_orientation_and_endpoints(mode):
    raw = np.zeros((25, 16))
    raw[:, 0] = np.arange(25) * 0.01

    def path(seed):
        motion = transfer_motion(mode, seed, 30)
        return np.stack([motion(a) for a in raw])

    curved = path(100)
    np.testing.assert_array_equal(curved, path(100))
    assert not np.array_equal(curved, path(101))
    np.testing.assert_array_equal(curved[:, 3:], raw[:, 3:])
    np.testing.assert_array_equal(curved[[0, -1]], raw[[0, -1]])
    assert 0 < np.max(np.abs(curved - raw)) < 0.005


@pytest.mark.parametrize(
    ("task", "terminal", "events", "frames", "successes", "attempts"),
    [
        ("artichoke", False, [{"type": "hole", "result": "loaded"}], 3, 3, 3),
        ("camshaft", False, [{"type": "slot", "result": "missed"}], 3, 0, 3),
        ("box_folding", False, [{"type": "blank_removed", "result": "folded"}], 1, 1, 1),
        ("box_folding_jig", False, [{"type": "blank_removed", "result": "timeout"}], 1, 0, 1),
        ("box_packing", True, [], 1, 1, 1),
        ("box_packing", False, [], 3, 0, 1),
        ("screw_sorting", True, [], 1, 0, 1),
    ],
)
def test_episode_boundaries(task, terminal, events, frames, successes, attempts):
    ticks = iter(range(1, 4))
    env = SimpleNamespace(
        sim=SimpleNamespace(dt=0.005),
        control_dt=1 / 30,
        process=SimpleNamespace(counts=dict(correct=1, wrong=0, dropped=1)),
        reset=lambda seed: ({"time": 0}, {"events": []}),
        step=lambda action: ({"time": next(ticks) / 30}, 0, terminal, False, {"events": events}),
    )
    if task == "artichoke":
        env.cfg = SimpleNamespace(artichoke=SimpleNamespace(pile_init=10))
        env.process.active = env.process.pending = np.ones(10, dtype=bool)
        env.process.snapshot = lambda: SimpleNamespace(hole_of=np.full(10, -1))
        env.process.counts = {"loaded": 0}
    expert = SimpleNamespace(reset=lambda env, obs: None, act=lambda obs: np.zeros(16))
    result = rollout(task, env, expert, 100, "raw", 3)
    assert result["frames"] == frames
    assert (result["successes"], result["attempts"]) == (successes, attempts)
    assert result["events"] == events * frames


@pytest.mark.parametrize(("loaded", "end"), [(10, "complete"), (8, "incomplete")])
def test_artichoke_batch_stops_without_replenishing(loaded, end):
    process = SimpleNamespace(
        active=np.ones(10, dtype=bool), pending=np.zeros(10, dtype=bool), counts={"loaded": loaded}
    )
    env = SimpleNamespace(
        sim=SimpleNamespace(dt=0.005),
        control_dt=0.05,
        cfg=SimpleNamespace(artichoke=SimpleNamespace(pile_init=10)),
        process=process,
        reset=lambda seed: ({"time": 0}, {"events": []}),
        step=lambda action: ({"time": 0.05}, 0, False, False, {"events": [{"type": "hole", "result": "loaded"}]}),
    )
    expert = SimpleNamespace(reset=lambda env, obs: None, act=lambda obs: np.zeros(16))
    result = rollout("artichoke", env, expert, 100, "ocbench", 60)
    assert (result["end"], result["frames"], result["loaded"], result["batch_size"]) == (end, 1, loaded, 10)
    process.active[0] = False
    with pytest.raises(ValueError, match="instead of 10"):
        rollout("artichoke", env, expert, 100, "ocbench", 60)


def test_loader_samples_before_preview_only():
    from deploybench.demonstrations.motion import sample_grasp

    profile = (35, 0, False, 0.008, 0.002, 0.005)
    sample = sample_grasp(np.random.default_rng(100), profile)
    assert sample == sample_grasp(np.random.default_rng(100), profile)
    assert sample != sample_grasp(np.random.default_rng(101), profile)
    assert sample[2] == profile[2] and sample[4] == profile[4]
    assert transfer_motion("ocbench", 100, 30, "artichoke") is None


@pytest.mark.parametrize("fps", [20, 30, 60])
def test_waypoint_offset_speed_is_bounded(fps):
    motion = transfer_motion("ocbench", 100, fps, "box_packing")
    raw = np.zeros((fps, 16))
    raw[:, 0] = np.arange(fps) * 0.3 / fps
    offsets = np.stack([motion(row) for row in raw]) - raw
    assert 0 < np.max(np.abs(np.diff(offsets, axis=0))) <= 0.03 / fps + 1e-12
    np.testing.assert_array_equal(offsets[-1], 0)


@pytest.mark.parametrize(("task", "parked"), [("box_packing", "idle/idle"), ("screw_sorting", "park|park")])
def test_idle_watchdog_keeps_failure_and_allows_restock(task, parked):
    ticks = iter(range(1, 601))

    def step(action):
        tick = next(ticks)
        events = [{"type": "supplied"}] if tick == 200 else []
        return {"time": tick / 30}, 0, False, False, {"events": events}

    env = SimpleNamespace(
        control_dt=1 / 30,
        sim=SimpleNamespace(dt=0.005),
        process=SimpleNamespace(counts={}),
        reset=lambda seed: ({}, {"events": []}),
        step=step,
    )
    expert = SimpleNamespace(reset=lambda env, obs: None, act=lambda obs: np.zeros(16), state=parked)
    if task == "screw_sorting":
        expert.cooldown = {4: 8.0}
    result = rollout(task, env, expert, 100, "ocbench", 600)
    expected = 599 if task == "screw_sorting" else 560
    assert (result["end"], result["frames"], result["successes"]) == ("stalled", expected, 0)
    assert result["ocbench"]["segments"][-1]["end"] == expected


def test_unavailable_robot_fails_before_creating_output(tmp_path):
    from deploybench.scripts.demos import main

    out = tmp_path / "unused"
    with pytest.raises(SystemExit):
        main(["collect", "artichoke", "--robot", "aloha_bimanual", "--out", str(out)])
    assert not out.exists()


def test_scenario_factory_receives_requested_robot(monkeypatch):
    from deploybench import demonstrations

    monkeypatch.setattr(demonstrations, "build", lambda task, **kw: (task, kw))
    monkeypatch.setattr(demonstrations, "_resolve", lambda path: path)
    (task, options), expert = demonstrations.station("camshaft", robot="franka_panda_pair_robotiq2f85")
    assert task == "CamshaftTending-v0" and options["robot"] == "franka_panda_pair_robotiq2f85"
    assert expert == "deploybench.tasks.camshaft.expert:make_demo_expert"


def test_single_arm_transfers():
    motion = transfer_motion("curved", 100, 30)
    for x in np.arange(0, 0.2, 0.01):
        assert motion(np.array([x, 0, 0, 1, 0, 0, 0, -1])).shape == (8,)


def test_expert_specific_mounts(monkeypatch):
    from deploybench import DemoSpec, spec
    from deploybench.demonstrations import SCENARIOS, check_station

    demo = DemoSpec("trial", "Fold.", "example:make", robots=("aloha_bimanual",))
    monkeypatch.setitem(SCENARIOS, demo.name, (spec("BoxFolding-v0"), demo))
    assert check_station("trial", None, "mujoco") == "aloha_bimanual"
    with pytest.raises(ValueError, match="aloha_bimanual"):
        check_station("trial", "i2rt_yam_bimanual", "mujoco")
