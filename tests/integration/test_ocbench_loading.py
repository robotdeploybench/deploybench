"""Exercise seeded approach decisions up to the first grasp, without collecting data."""

from functools import partial

import numpy as np
import pytest

from deploybench.demonstrations import station
from deploybench.demonstrations.episode import DemoEpisode
from deploybench.demonstrations.motion import sample_grasp, transfer_motion

pytestmark = pytest.mark.mujoco


def approach(task, env, factory, seed):
    obs, _ = env.reset(100)
    expert = factory()
    demo = expert.demo = DemoEpisode(seed, 30, mistake_probability=1, pause_probability=1)
    if task == "artichoke":
        expert.grasp_variant = partial(sample_grasp, np.random.default_rng(seed))
    motion = transfer_motion("ocbench", seed, 30, task)
    expert.reset(env, obs)
    actions = []
    for demo.frame in range(180):
        action = expert.act(obs)
        assert action is not None
        if motion:
            action = motion(action)
        actions.append(action.reshape(2, 8))
        labels = expert.annotate()
        assert "demo_note" not in labels
        if task == "box_packing":
            assert np.shape(labels["arm_slot"]) == (2, 2)
        if "close" in labels["arm_state"] and all(s not in ("settle_pick", "descend") for s in labels["arm_state"]):
            break
        obs, *_ = env.step(action)
    else:
        pytest.fail("No grasp after correcting the approach")
    return np.stack(actions), demo.notes


@pytest.mark.parametrize("task", ["artichoke", "box_packing"])
def test_approach_recovery_precedes_grasp_and_uses_seeded_waypoints(task):
    pytest.importorskip("mujoco")
    pytest.importorskip("mink")
    env, factory = station(task)
    try:
        actions, notes = approach(task, env, factory, 100)
        repeat, same_notes = approach(task, env, factory, 100)
        other, variants = approach(task, env, factory, 101)
    finally:
        env.close()
    np.testing.assert_array_equal(actions, repeat)
    assert notes == same_notes
    assert notes[0]["kind"] == "strategy" and notes[0]["name"] != variants[0]["name"]
    assert not np.array_equal(actions[-1], other[-1])
    # Speculative planner attempts cannot leak into the executed timeline.
    (mistake,) = (n for n in notes if n["kind"] == "mistake")
    (recovery,) = (n for n in notes if n["kind"] == "recovery")
    arm = mistake["arm"]
    assert recovery["arm"] == arm and recovery["target"] == mistake["target"]
    assert mistake["frame"] < recovery["frame"] < len(actions) - 1
    assert recovery["reached"] and recovery["error_m"] <= 0.008
    (pause,) = (n for n in notes if n["kind"] == "pause" and n["arm"] == arm)
    start = pause["frame"]
    dwell = actions[start : start + pause["steps"], arm]
    assert len(dwell) == pause["steps"] > 0
    assert np.allclose(dwell, dwell[0])
    (grasp,) = (n for n in notes if n["kind"] == "grasp" and n["arm"] == arm)
    variant = next(n for n in variants if n["kind"] == "grasp")
    assert grasp["target"] == recovery["target"]
    if task == "artichoke":
        assert grasp["pitch_deg"] != variant["pitch_deg"]
        assert grasp["depth_m"] != variant["depth_m"]
        assert grasp["arc_height_m"] != variant["arc_height_m"]
        assert grasp["mouth_x"] != variant["mouth_x"]
        assert recovery["frame"] < start < grasp["frame"]
        assert np.ptp(actions[mistake["frame"] : recovery["frame"], arm, 1]) >= 0.03
    else:
        assert grasp["target"] != variant["target"]
        assert grasp["shift_m"] != variant["shift_m"] and grasp["tilt_deg"] != variant["tilt_deg"]
        assert grasp["travel_z"] != variant["travel_z"]
        assert recovery["frame"] < start
