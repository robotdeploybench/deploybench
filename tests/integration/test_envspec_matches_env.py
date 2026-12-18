"""The declared EnvSpec is what the environments return: field names, shapes, kinds and the step reward."""

from __future__ import annotations

import importlib

import numpy as np
import pytest

pytest.importorskip("mujoco")

from deploybench.core.registry import _resolve, build, registered_tasks, spec  # noqa: E402
from deploybench.tasks.common.runner import make_controller  # noqa: E402

pytestmark = pytest.mark.mujoco

KIND = {"float": "f", "int": "i", "bool": "b"}
EXPERT_SECONDS = 12.0


def _symbols(task_id, env):
    module = importlib.import_module(spec(task_id).env_spec.partition(":")[0])
    return {"n_arms": len(env.arm_names), "n_joints": len(env.robot_joints), **module.symbols(env)}


@pytest.mark.parametrize("task_id", registered_tasks())
def test_layout_and_reward_match_the_environment(task_id):
    env_spec = _resolve(spec(task_id).env_spec)
    env = build(task_id)
    try:
        obs, _ = env.reset(seed=1)
        shapes = env_spec.shapes(_symbols(task_id, env))
        controller = make_controller(_resolve(spec(task_id).viewer).expert)
        controller.reset(env, obs)
        for step in range(round(EXPERT_SECONDS / 0.05) + 1):
            assert set(obs) == set(env_spec.names()), "observation keys differ from the spec"
            for f in env_spec.observation:
                value = np.asarray(obs[f.name])
                assert value.shape == shapes[f.name], f"{f.name}: {value.shape} vs {shapes[f.name]}"
                assert value.dtype.kind == KIND[f.dtype] or (f.dtype == "float" and value.dtype.kind == "f"), f.name
            if step == round(EXPERT_SECONDS / 0.05):
                break
            obs, reward, terminated, truncated, info = env.step(controller.act(obs))
            assert reward == env_spec.reward.of(info["events"])
            assert terminated is False and truncated is False
        assert env.action_dim == env_spec.action.per_arm * len(env.arm_names)
    finally:
        env.close()
