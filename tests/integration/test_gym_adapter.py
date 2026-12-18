"""The optional Gymnasium adapter: spaces from the EnvSpec, ``check_env`` and the declared layout on every task."""

from __future__ import annotations

import numpy as np
import pytest

gymnasium = pytest.importorskip("gymnasium")
pytest.importorskip("mujoco")

from gymnasium.utils.env_checker import check_env  # noqa: E402

from deploybench.core.registry import _resolve, registered_tasks, spec  # noqa: E402
from deploybench.integrations.gymnasium import DeployBenchEnv, register_envs  # noqa: E402
from deploybench.integrations.gymnasium import make as _make  # noqa: E402

pytestmark = pytest.mark.mujoco

TASKS = sorted(registered_tasks())


def make(task_id, *args, **kwargs):
    return _make(task_id, *args, **{"allow_development": True, **kwargs})


@pytest.mark.parametrize("task_id", TASKS)
def test_check_env_passes_for_every_task(task_id):
    env = make(task_id, robot=None)
    try:
        check_env(env, skip_render_check=True)
    finally:
        env.close()


@pytest.mark.parametrize("task_id", TASKS)
def test_spaces_follow_the_spec_and_the_env_returns_what_they_declare(task_id):
    env = make(task_id, robot=None, render_mode="rgb_array")
    try:
        obs, info = env.reset(seed=3)
        assert env.observation_space.contains(obs)
        assert set(obs) == set(env.env_spec.names())
        assert env.action_space.shape == (8 * len(env.unwrapped.env.arm_names),)
        for _ in range(3):
            obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
            assert env.observation_space.contains(obs)
            assert isinstance(reward, float) and terminated is False and truncated is False
            assert "events" in info
        assert env.render().ndim == 3
    finally:
        env.close()


@pytest.mark.parametrize("task_id", TASKS)
def test_same_seed_and_actions_give_the_same_observations(task_id):
    runs = []
    for _ in range(2):
        env = make(task_id, robot=None)
        obs, _ = env.reset(seed=5)
        trace = [obs]
        rng = np.random.default_rng(0)
        for _ in range(4):
            a = env.hold_action()
            a[:3] += rng.normal(0, 0.01, 3)
            trace.append(env.step(a)[0])
        runs.append(trace)
        env.close()
    for x, y in zip(*runs, strict=True):
        assert all(np.array_equal(x[k], y[k]) for k in x)


def test_proprio_view_drops_the_privileged_fields_and_episode_s_truncates():
    env = make("BoxPacking-v0", observation="proprio", episode_s=0.2)
    try:
        obs, _ = env.reset(seed=0)
        assert "box_pos" not in obs and "tcp_pos" in obs
        flags = [env.step(env.hold_action())[3] for _ in range(6)]
        assert flags[:3] == [False, False, False] and flags[-1] is True  # 0.05 s per step: 0.2 s after 4 steps
    finally:
        env.close()


def test_time_limit_truncation_and_protocol_episode():
    env = make("BoxPacking-v0", observation="proprio", episode_s=0.2)
    try:
        env.reset(seed=0)
        out = [env.step(env.hold_action()) for _ in range(6)]
        assert [o[2] for o in out] == [False] * 6  # never terminated
        assert [o[3] for o in out] == [False, False, False, True, True, True]
        assert "TimeLimit.truncated" not in out[2][4] and out[3][4]["TimeLimit.truncated"] is True
        env.reset(seed=0)  # a new episode starts clean
        assert env.step(env.hold_action())[3] is False
    finally:
        env.close()
    default = make("BoxPacking-v0")
    try:
        assert default.episode_s is None
    finally:
        default.close()
    proto = make("BoxPacking-v0", episode_s="protocol")
    try:
        assert proto.episode_s == float(_resolve(spec("BoxPacking-v0").protocol)["session_s"])
    finally:
        proto.close()
    for bad in (0, -1.0, "never"):
        with pytest.raises(ValueError):
            make("BoxPacking-v0", episode_s=bad)


def test_in_development_gate_is_explicit_in_the_adapter():
    with pytest.raises(NotImplementedError, match="allow_development"):
        _make("BoxPacking-v0")


def test_a_degenerate_sampled_quaternion_is_repaired_not_rejected():
    env = make("BoxPacking-v0")
    try:
        env.reset(seed=0)
        a = env.hold_action()
        a.reshape(-1, 8)[:, 3:7] = 0.0
        env.step(a)  # a zero quaternion would raise in the raw environment
    finally:
        env.close()


def test_registration_and_errors():
    register_envs(allow_development=True)
    env = gymnasium.make("deploybench/CamshaftTending-v0")
    assert isinstance(env.unwrapped, DeployBenchEnv)
    env.close()
    with pytest.raises(ValueError):
        make("BoxPacking-v0", observation="pixels")
    with pytest.raises(KeyError):
        make("Nope-v0")


def test_every_registered_task_declares_an_env_spec():
    assert all(spec(t).env_spec for t in TASKS)


@pytest.mark.parametrize("task_id", ["BoxPacking-v0", "CamshaftTending-v0"])
def test_franka_spaces_and_measurements(task_id):
    from deploybench.embodiments.catalog import ids_for_task

    robot = ids_for_task(task_id)[1]
    env = make(task_id, robot=robot)
    try:
        obs, _ = env.reset(seed=0)
        assert env.env.embodiment.id == robot
        assert env.action_space.shape == (16,)
        assert env.observation_space.contains(obs)
        obs, *_ = env.step(env.hold_action())
        assert env.observation_space.contains(obs)
    finally:
        env.close()
