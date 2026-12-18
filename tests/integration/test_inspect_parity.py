"""Opt-in offline parity checks. These tests execute real MuJoCo sessions."""

import os
from contextlib import closing
from copy import deepcopy

import numpy as np
import pytest

pytest.importorskip("inspect_robots")
from inspect_robots.eval import eval as inspect_eval

from deploybench.agents.openrouter import LLMAgent
from deploybench.cli import verify_run
from deploybench.core.observations import proprio
from deploybench.core.registry import _resolve, spec
from deploybench.core.results import read_run
from deploybench.integrations.inspect_robots.__main__ import HoldClient
from deploybench.integrations.inspect_robots.bridge import DEFAULT_TASK, METRICS, NativeEmbodiment
from deploybench.integrations.inspect_robots.policy import AgentPolicy
from deploybench.tasks.box_folding.expert import make_expert
from deploybench.tasks.common.runner import WALL_CLOCK_FIELDS, HoldController

pytestmark = [
    pytest.mark.mujoco,
    pytest.mark.slow,
    pytest.mark.skipif(os.getenv("DEPLOYBENCH_INSPECT_PARITY") != "1", reason="requires explicit session opt-in"),
]


def task_events(events):
    return [
        {k: v for k, v in event.items() if k not in (*WALL_CLOCK_FIELDS, "controller_state", "controller_stats")}
        for event in events
        if event["type"] != "controller"
    ]


@pytest.mark.parametrize("case", ["hold", "expert", "scripted_chat"])
def test_native_parity(case, tmp_path):
    seconds = 60 if case == "expert" else 1
    native = (
        LLMAgent(task_id=DEFAULT_TASK, client=HoldClient(), model="offline")
        if case == "scripted_chat"
        else (make_expert() if case == "expert" else HoldController())
    )
    trace = []
    original = native.act

    def capture(obs):
        action = original(obs)
        trace.append((proprio(DEFAULT_TASK, obs), deepcopy(action)))
        return action

    native.act = capture
    path = _resolve(spec(DEFAULT_TASK).runner)(tmp_path / "baseline", seconds, 0, controller=native)
    assert verify_run(path)[0]
    _, events, summary = read_run(path)
    metric = METRICS[DEFAULT_TASK]
    if case == "expert":
        assert summary["metrics"][metric] > 0

    class Replay(LLMAgent):
        name = "action_replay"
        kind = "scripted"

        def act(self, obs):
            return trace[index][1]

    cls = LLMAgent if case == "scripted_chat" else Replay
    agent = cls(task_id=DEFAULT_TASK, client=HoldClient(), model="offline")
    index = 0
    with closing(NativeEmbodiment(agent, tmp_path, seconds=seconds)) as env:
        step = env.step
        policy = AgentPolicy(agent, env.info)
        act = policy.act

        def checked_act(observation):
            expected, _ = trace[index]
            assert set(observation.state) == set(expected)
            for key, value in expected.items():
                np.testing.assert_array_equal(observation.state[key], value, err_msg=f"step {index} {key}")
            return act(observation)

        def checked_step(action):
            nonlocal index
            from deploybench.integrations.inspect_robots.policy import decode

            np.testing.assert_array_equal(decode(action, env.dim), trace[index][1])
            index += 1
            return step(action)

        policy.act = checked_act
        env.step = checked_step
        (log,) = inspect_eval(env.task([0]), policy, env, log_dir=str(tmp_path / "inspect"), fail_on_error=True)
        assert log.status == "success", log.error
        assert verify_run(env.path)[0]
        _, replay_events, replay_summary = read_run(env.path)
        assert index == len(trace)
        assert task_events(events) == task_events(replay_events)
        assert log.samples[0].epochs[0][metric] == replay_summary["metrics"][metric] == summary["metrics"][metric]
        if case == "scripted_chat":
            assert native.transcript == agent.transcript


@pytest.mark.parametrize("task_id", METRICS)
def test_three_view_decisions(task_id, tmp_path):
    """Exercise the real renderer, message builder and queued commands without a provider."""
    from unittest.mock import Mock

    from inspect_robots._pngenc import png_data_url

    client = Mock(wraps=HoldClient())
    agent = LLMAgent(task_id=task_id, client=client, chunk_steps=2)
    with closing(NativeEmbodiment(agent, tmp_path, seconds=0.15, vision=True)) as env:
        policy = AgentPolicy(agent, env.info)
        scene = env.task([0]).scenes[0]
        policy.reset(scene)
        obs = env.reset(scene, seed=0)
        names = ("overhead", "wrist_l", "wrist_r")
        for tick in range(3):
            assert obs.state_time == pytest.approx(tick * 0.05)
            action = policy.act(obs).actions[0]
            if tick == 1:
                assert not obs.images and client.complete.call_count == 1
            else:
                assert tuple(obs.images) == names
                assert obs.image_times == dict.fromkeys(names, obs.state_time)
                messages = client.complete.call_args.args[0]
                assert all(isinstance(m["content"], str) for m in messages[:-1])
                parts = messages[-1]["content"]
                assert len(parts) == 7
                for i, name in enumerate(names):
                    rgb = obs.images[name]
                    assert rgb.shape == (384, 512, 3) and rgb.dtype == np.uint8 and rgb.std() > 1
                    assert name in parts[1 + 2 * i]["text"]
                    assert parts[2 + 2 * i]["image_url"]["url"] == png_data_url(rgb)
            obs = env.step(action).observation
        assert client.complete.call_count == 2
        assert "base64" not in str(policy.transcript())
        assert verify_run(env.path)[0]
        manifest, events, summary = read_run(env.path)
        assert manifest["controller"]["config"]["observation"] == "proprio+rgb"
        assert agent.config["observation"] == "proprio"
        native = _resolve(spec(task_id).runner)(tmp_path / "native-hold", 0.15, 0, controller=HoldController())
        _, expected_events, expected_summary = read_run(native)
        assert task_events(events) == task_events(expected_events)
        assert summary["counts"] == expected_summary["counts"]
