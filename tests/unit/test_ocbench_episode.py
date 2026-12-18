"""Check the annotations independently of rendering, LeRobot and physics."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from deploybench.demonstrations.episode import DemoEpisode, verify_annotations
from deploybench.demonstrations.motion import SplineTransfers, transfer_motion
from deploybench.demonstrations.rollout import rollout


def test_seeded_independent_decisions_and_physical_time():
    slow = DemoEpisode(100, 20, mistake_probability=1, pause_probability=1)
    fast = DemoEpisode(100, 30, mistake_probability=0, pause_probability=1)
    assert slow.mistake() and not slow.mistake() and not fast.mistake()
    assert abs(slow.pause_steps() / 20 - fast.pause_steps() / 30) <= 0.5 / 20 + 0.5 / 30
    slow.pause_steps()
    assert slow.rng.uniform() == fast.rng.uniform()
    assert DemoEpisode(100, 30, pause_probability=0).pause_steps() == 0
    for p in (-1, 1.1, np.nan):
        with pytest.raises(ValueError):
            DemoEpisode(100, 30, mistake_probability=p)


def test_hermite_velocity_matched_at_both_interior_waypoints():
    motion = SplineTransfers(101, 30)
    points = motion._sample(np.array([1.0, 0.0]))
    eps = 1e-6
    for i in (1, 2):
        t = i / 3
        np.testing.assert_allclose(motion._interpolate(points, t), points[i])
        before = (points[i] - motion._interpolate(points, t - eps)) / eps
        after = (motion._interpolate(points, t + eps) - points[i]) / eps
        assert np.linalg.norm(before) > 0
        np.testing.assert_allclose(before, after, atol=2e-7)
    # Datasets created before the new annotations use the earlier single offset.
    old = transfer_motion("ocbench", 101, 30, "box_packing", version=0)
    assert old._sample(np.array([1.0, 0.0])).shape == (3,)


def _episode():
    controller = SimpleNamespace(state="approach", reset=lambda env, obs: None)
    controller.annotate = lambda: {"arm_target": [2, -1]}
    outcomes = [
        [],
        [],
        [{"type": "sorted", "screw": 3, "result": "wrong"}],
        [{"type": "sorted", "screw": 2, "result": "correct"}],
    ]

    def act(obs):
        demo = controller.demo
        if demo.frame == 0:
            demo.note("strategy", name="test")
        if demo.frame == 1:
            demo.note("mistake", arm=0)
        if demo.frame == 2:
            demo.note("recovery", arm=0)
        if demo.frame == 3:
            controller.state = "release"
        return np.zeros(16)

    controller.act = act
    ticks = iter(range(4))

    def step(action):
        i = next(ticks)
        return {"time": (i + 1) / 30}, int(i == 3), False, False, {"events": outcomes[i]}

    env = SimpleNamespace(
        sim=SimpleNamespace(dt=0.005),
        control_dt=1 / 30,
        reset=lambda seed: ({}, {"events": [{"type": "batch"}]}),
        step=step,
        process=SimpleNamespace(counts={"correct": 1, "wrong": 1, "dropped": 0}),
    )
    result = rollout("screw_sorting", env, controller, 101, "ocbench", 4, mistake_probability=1)
    return json.loads(json.dumps(result)), dict(
        mode="ocbench", ocbench_version=1, mistake_probability=1, pause_probability=0.4
    )


def test_subtasks_capture_executed_frames_and_only_matching_judgments():
    result, summary = _episode()
    verify_annotations(result, summary)
    segments = result["ocbench"]["segments"]
    assert [s["is_mistake"] for s in segments] == [False, True, False, False]
    assert [s["subtask_success"] for s in segments] == [None, None, None, True]
    assert [s["subtask_return"] for s in segments] == [0, 0, 0, 1]
    assert [s["subtask_name"] for s in segments] == ["approach"] * 3 + ["release"]
    assert [(s["start"], s["end"]) for s in segments] == [(i, i + 1) for i in range(4)]
    assert [s["event_end"] for s in segments] == [1, 1, 2, 3]
    verify_annotations({}, {"mode": "raw"})


@pytest.mark.parametrize(
    "key,value",
    [
        ("start", 0),
        ("end", 6),
        ("event_start", 0),
        ("event_end", 8),
        ("is_mistake", False),
        ("subtask_success", True),
        ("subtask_return", np.nan),
    ],
)
def test_corrupted_subtasks_are_rejected(key, value):
    result, summary = _episode()
    result["ocbench"]["segments"][1][key] = value
    with pytest.raises(ValueError):
        verify_annotations(result, summary)
