"""Optional Gymnasium adapter: every DeployBench task as a ``gymnasium.Env``.

    pip install "deploybench[gym,mujoco]"

    from deploybench.integrations.gymnasium import make
    env = make("BoxPacking-v0", robot=None)        # robot=None: the reference robot
    obs, info = env.reset(seed=0)
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())

Gymnasium is an optional extra, never a core dependency; importing this module without it raises ``ImportError``.

The spaces come from the task's :class:`~deploybench.tasks.common.envspec.EnvSpec` and the robot card:

- ``action_space`` defaults to eight values per arm, a TCP position target (world frame, m), a quaternion
  (wxyz) and a gripper command in [-1, 1]. The adapter normalises each quaternion before it reaches the
  environment (a sampled one may be near zero). In ``joint_pos`` and ``eef_delta_pose`` modes each arm
  takes joint angles or a six-component world-frame delta, respectively, followed by the gripper.
- ``observation_space``: a ``Dict`` with one entry per field of the spec (floats as ``float64``, ints as ``int64``,
  booleans as ``int8`` 0/1). ``observation="proprio"`` leaves out the fields marked privileged (simulator state of
  the objects); camera images come from ``render()``.
- Episodes: a protocol session is one unbroken stretch of machine time, so most tasks have no terminal state
  (``terminated`` stays False; a task with a closed batch, such as BoxPacking-v0, sets it when the batch is done). ``episode_s=None`` (default) never truncates, like a protocol session.
  ``episode_s=<seconds>`` sets ``truncated=True`` from the first step at which that much simulated time has passed
  (a time limit, not a failure: bootstrap the value); ``episode_s="protocol"`` uses the frozen protocol's
  ``session_s``. ``info["TimeLimit.truncated"]`` is True on those steps. The protocol, events and physics are the
  same either way; call ``reset`` to start a new episode.
- ``allow_development``: tasks whose status is ``in-development`` are refused unless ``allow_development=True``
  (the same gate as ``registry.make`` and ``deploybench run --development``); the default protects published
  reference results. Every task is in-development today, so RL use passes ``allow_development=True``.
- ``reward`` is the events-based reward of the task (never a benchmark metric).
- Same seed and same actions give the same observations and events (the benchmark's determinism guarantee).

``info["events"]`` carries the raw event log of the step; benchmark metrics come from the event log, never from the
reward.
"""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError as exc:  # pragma: no cover - exercised only without the extra
    raise ImportError('deploybench.integrations.gymnasium needs Gymnasium: pip install "deploybench[gym]"') from exc

from deploybench.core.registry import _resolve, build, ensure_available, registered_tasks, spec

__all__ = ["DeployBenchEnv", "make", "register_envs"]

_DTYPES = {"float": np.float64, "int": np.int64, "bool": np.int8}


def _space(field, shape: tuple[int, ...]) -> spaces.Box:
    if field.dtype == "float":
        return spaces.Box(-np.inf, np.inf, shape=shape, dtype=np.float64)
    if field.dtype == "bool":
        return spaces.Box(0, 1, shape=shape, dtype=np.int8)
    info = np.iinfo(np.int64)
    return spaces.Box(info.min, info.max, shape=shape, dtype=np.int64)


class DeployBenchEnv(gym.Env):
    """A DeployBench task behind the Gymnasium API (see the module docstring)."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(
        self,
        task_id: str,
        robot: str | None = None,
        *,
        observation: str = "full",
        episode_s: float | str | None = None,
        allow_development: bool = False,
        render_mode: str | None = None,
        render_camera: str | None = None,
        task_cfg: Any = None,
        **task_kwargs: Any,
    ) -> None:
        if observation not in ("full", "proprio"):
            raise ValueError("observation must be 'full' or 'proprio'")
        if render_mode not in (None, "rgb_array"):
            raise ValueError("render_mode must be None or 'rgb_array'")
        task = ensure_available(task_id, allow_development)
        if episode_s == "protocol":
            if not task.protocol:
                raise ValueError(f"{task_id} has no frozen protocol")
            from deploybench.tasks.common.runner import protocol_seconds

            cfg = task_cfg if task_cfg is not None else _resolve(task.config)()
            episode_s = protocol_seconds(_resolve(task.protocol), cfg.to_dict())
        if episode_s is not None and not (isinstance(episode_s, (int, float)) and episode_s > 0):
            raise ValueError("episode_s must be None, 'protocol' or a positive number of simulated seconds")
        if not task.env_spec:
            raise NotImplementedError(f"{task_id} declares no env_spec")
        self.task_id, self.render_mode, self.render_camera = task_id, render_mode, render_camera
        self.episode_s = None if episode_s is None else float(episode_s)
        self._privileged = observation == "full"
        self.env_spec = _resolve(task.env_spec)
        extra = {} if task_cfg is None else {"task_cfg": task_cfg}
        self.env = build(task_id, robot=robot, **extra, **task_kwargs)
        symbols = {"n_arms": len(self.env.arm_names), "n_joints": len(self.env.robot_joints)}
        symbols.update(importlib.import_module(task.env_spec.partition(":")[0]).symbols(self.env))
        shapes = self.env_spec.shapes(symbols)
        self._fields = tuple(f for f in self.env_spec.observation if self._privileged or not f.privileged)
        self.observation_space = spaces.Dict({f.name: _space(f, shapes[f.name]) for f in self._fields})
        a = self.env_spec.action
        n = len(self.env.arm_names)
        low = np.tile([*a.pos_low, -1.0, -1.0, -1.0, -1.0, -1.0], n)
        high = np.tile([*a.pos_high, 1.0, 1.0, 1.0, 1.0, 1.0], n)
        if self.env.control_mode == "joint_pos":
            ik = self.env.ik
            low = np.concatenate([np.r_[ik.lower[ik.arm_slices[name]], -1.0] for name in self.env.arm_names])
            high = np.concatenate([np.r_[ik.upper[ik.arm_slices[name]], 1.0] for name in self.env.arm_names])
        elif self.env.control_mode == "eef_delta_pose":
            high = np.tile([np.inf] * 3 + [np.pi] * 3 + [1.0], n)
            low = -high
        self.action_space = spaces.Box(low, high, dtype=np.float64)
        self.reward_spec = self.env_spec.reward

    # ------------------------------------------------------------------ Gymnasium API

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple[dict, dict]:
        super().reset(seed=seed)
        obs, info = self.env.reset(seed=seed)
        return self._obs(obs), info

    def step(self, action: np.ndarray) -> tuple[dict, float, bool, bool, dict]:
        obs, reward, terminated, truncated, info = self.env.step(self._action(action))
        if self.episode_s is not None and float(obs["time"]) >= self.episode_s:
            truncated = True
            info = {**info, "TimeLimit.truncated": True}
        return self._obs(obs), float(reward), bool(terminated), bool(truncated), info

    def render(self) -> np.ndarray | None:
        if self.render_mode != "rgb_array":
            return None
        return self.env.render(self.render_camera)

    def close(self) -> None:
        self.env.close()

    # ------------------------------------------------------------------ helpers

    def hold_action(self) -> np.ndarray:
        """The action that keeps every arm at its current commanded pose (a valid member of the action space)."""
        return np.asarray(self.env.hold_action(), dtype=np.float64)

    def _action(self, action: np.ndarray) -> np.ndarray:
        if self.env.control_mode != "eef_abs_pose":
            return np.asarray(action, dtype=np.float64)
        a = np.array(action, dtype=np.float64).reshape(-1, self.env_spec.action.per_arm)
        q = a[:, 3:7]
        norm = np.linalg.norm(q, axis=1, keepdims=True)
        identity = np.array([1.0, 0.0, 0.0, 0.0])
        a[:, 3:7] = np.where(norm < 1e-6, identity, q / np.maximum(norm, 1e-12))
        a[:, 7] = np.clip(a[:, 7], -1.0, 1.0)
        return a.reshape(-1)

    def _obs(self, obs: dict) -> dict:
        return {f.name: np.array(obs[f.name], dtype=_DTYPES[f.dtype]) for f in self._fields}


def make(task_id: str, robot: str | None = None, **kwargs: Any) -> DeployBenchEnv:
    """``DeployBenchEnv(task_id, robot, **kwargs)``; ``robot=None`` is the task's reference robot. In-development
    tasks (all of them today) need ``allow_development=True``."""
    return DeployBenchEnv(task_id, robot, **kwargs)


def register_envs(allow_development: bool = False) -> None:
    """Register ``deploybench/<task id>`` with Gymnasium so ``gymnasium.make("deploybench/BoxPacking-v0")`` works.

    Only published (``available``) tasks unless ``allow_development=True``, which registers every task with the flag
    set (Gymnasium kwargs such as ``episode_s`` can still be passed to ``gymnasium.make``)."""
    for task_id in registered_tasks():
        gym_id = f"deploybench/{task_id}"
        task = spec(task_id)
        if gym_id in gym.registry or not task.env_spec:
            continue
        if task.status == "available" or allow_development:
            gym.register(
                id=gym_id,
                entry_point="deploybench.integrations.gymnasium:DeployBenchEnv",
                kwargs={"task_id": task_id, "allow_development": allow_development},
            )
