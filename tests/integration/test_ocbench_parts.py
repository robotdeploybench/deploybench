"""Short, forced controller branches. No completed work orders or dataset writes."""

import numpy as np
import pytest

from deploybench.demonstrations import station
from deploybench.demonstrations.episode import DemoEpisode
from deploybench.demonstrations.motion import transfer_motion

pytest.importorskip("mujoco")
pytest.importorskip("mink")
pytestmark = pytest.mark.mujoco


@pytest.mark.parametrize("task", ["camshaft", "screw_sorting"])
def test_strategy_changes_target_and_grasp_at_fixed_reset(task):
    env, factory = station(task)
    try:

        def first_grasp(seed):
            obs, _ = env.reset(101)
            ctrl = factory()
            ctrl.demo = demo = DemoEpisode(seed, 30)
            ctrl.reset(env, obs)
            for frame in range(2):  # sorting starts with one held pose
                demo.frame = frame
                command = ctrl.act(obs)
                if any(note["kind"] == "grasp" for note in demo.notes):
                    break
                obs, *_ = env.step(command)
            strategy = next(n for n in demo.notes if n["kind"] == "strategy")
            grasp = next(n for n in demo.notes if n["kind"] == "grasp")
            return strategy, grasp

        first = first_grasp(100)
        assert first == first_grasp(100)
        second = first_grasp(101)
        assert first[0]["name"] != second[0]["name"]
        a, b = first[1], second[1]
        assert a["target"] != b["target"]
        assert a["approach_rate"] != b["approach_rate"]
        if task == "camshaft":
            assert a["pitch_offset_rad"] != b["pitch_offset_rad"]
            assert a["depth_m"] != b["depth_m"]
            assert a["standoff_m"] != b["standoff_m"]
        else:
            assert a["yaw_rad"] != b["yaw_rad"]
            assert a["offset_xy_m"] != b["offset_xy_m"]
            assert a["standoff_z_m"] != b["standoff_z_m"]
    finally:
        env.close()


@pytest.mark.parametrize("task", ["camshaft", "screw_sorting"])
def test_premature_close_reopens_then_reaches_same_target(task):
    env, factory = station(task)
    try:
        obs, _ = env.reset(100)
        ctrl = factory()
        ctrl.demo = demo = DemoEpisode(100, 30, mistake_probability=1, pause_probability=1)
        motion = transfer_motion("ocbench", 100, 30, task)
        ctrl.reset(env, obs)
        trace = []
        for frame in range(240):
            demo.frame = frame
            command = motion(ctrl.act(obs))
            trace.append((command.reshape(2, 8), ctrl.annotate()))
            obs, *_ = env.step(command)
            if any(ctrl.arms[n["arm"]].state == "close" for n in demo.notes if n["kind"] == "mistake"):
                break
        (mistake,) = [n for n in demo.notes if n["kind"] == "mistake"]
        (recovery,) = [n for n in demo.notes if n["kind"] == "recovery"]
        index = mistake["arm"]
        pause = next(n for n in demo.notes if n["kind"] == "pause" and n["arm"] == index)
        assert index == recovery["arm"]
        assert mistake["target"] == recovery["target"] == ctrl.arms[index].target
        assert mistake["frame"] < recovery["frame"] <= pause["frame"]
        assert ctrl.arms[index].state == "close"
        assert trace[mistake["frame"]][0][index, 7] > trace[recovery["frame"]][0][index, 7]
        states = [annotation["arm_state"][index] for _, annotation in trace]
        assert "reopen" in states[mistake["frame"] : recovery["frame"]]
        assert states.count("pause") == pause["steps"]
        assert np.linalg.norm(trace[-1][0][index, :3] - trace[pause["frame"]][0][index, :3]) > 0.04
    finally:
        env.close()
