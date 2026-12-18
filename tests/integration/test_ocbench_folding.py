"""Check seeded pre-grasp behavior on one fixed blank. Stop at first closure."""

import numpy as np
import pytest

from deploybench.demonstrations import station
from deploybench.demonstrations.episode import DemoEpisode
from deploybench.demonstrations.motion import transfer_motion

pytestmark = pytest.mark.mujoco


def approach(env, factory, task, seed):
    expert = factory()
    demo = expert.demo = DemoEpisode(seed, 30, mistake_probability=1, pause_probability=1)
    obs, _ = env.reset(seed=100)
    expert.reset(env, obs)
    motion = transfer_motion("ocbench", seed, 30, task)
    idle = expert.demo_target()
    actions = []
    for demo.frame in range(240):
        action = motion(expert.act(obs))
        actions.append(action)
        if max(action[7], action[15]) > 0:
            break
        obs, *_ = env.step(action)
    else:
        pytest.fail("Expert did not close the jaws after correcting the approach")
    assert idle == {"blank": 0, "arm_target": [-1, -1]}
    panels = [2, 1] if task == "box_folding_jig" else [3 if g > 0 else -1 for g in actions[-1][[7, 15]]]
    assert expert.demo_target() == {"blank": 0, "arm_target": panels}
    return np.stack(actions), {note["kind"]: note for note in demo.notes}


@pytest.mark.parametrize("task", ["box_folding", "box_folding_jig"])
def test_folding_variations_are_reproducible_and_correct_before_descent(task):
    pytest.importorskip("mujoco")
    pytest.importorskip("mink")
    env, factory = station(task, fps=30)
    try:
        actions, notes = approach(env, factory, task, 100)
        repeat, same_notes = approach(env, factory, task, 100)
        other, other_notes = approach(env, factory, task, 102)
    finally:
        env.close()
    np.testing.assert_array_equal(actions, repeat)
    assert notes == same_notes
    assert notes["strategy"]["name"] != other_notes["strategy"]["name"]
    assert notes["grasp"]["pitch_deg"] != other_notes["grasp"]["pitch_deg"]
    assert not np.array_equal(actions[-1], other[-1])
    assert notes["mistake"]["frame"] < notes["recovery"]["frame"] < len(actions) - 1
    assert notes["recovery"]["reached"] and notes["recovery"]["error_m"] <= 0.005
    assert np.all(actions[:-1, [7, 15]] == -1.0)
    pause = notes["pause"]
    start = pause["frame"]
    dwell = actions[start : start + pause["steps"]]
    assert len(dwell) == pause["steps"] > 0
    assert np.allclose(dwell, dwell[0])
    if task == "box_folding":
        assert actions[-1, 7] != other[-1, 7]  # switching the first wall swaps the holding hand
    else:
        assert np.all(actions[-1, [7, 15]] == 1.0)
        assert notes["grasp"]["pinch_m"] != other_notes["grasp"]["pinch_m"]
