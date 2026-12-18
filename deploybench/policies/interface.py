"""Detached observations and validated robot actions for local and HTTP policies."""

from __future__ import annotations

import importlib
import json
import math
import urllib.request
from dataclasses import asdict, dataclass
from typing import Any, Protocol

import numpy as np

from deploybench.core.results import ControllerCard
from deploybench.tasks.common.envspec import ROBOT_FIELDS, ActionSpec

PROPRIO = tuple(f.name for f in ROBOT_FIELDS)


@dataclass(frozen=True)
class Inputs:
    cameras: tuple[str, ...] = ()
    width: int = 320
    height: int = 240
    state: bool = False
    normalized: bool = False
    control_mode: str = "eef_abs_pose"

    def __post_init__(self):
        if self.control_mode not in ("eef_abs_pose", "eef_delta_pose", "joint_pos"):
            raise ValueError("unsupported control mode")
        if self.normalized and self.control_mode != "eef_abs_pose":
            raise ValueError("normalized inputs require eef_abs_pose")
        if not isinstance(self.cameras, (tuple, list)) or any(not isinstance(x, str) or not x for x in self.cameras):
            raise ValueError("cameras must be a list of names")
        if len(set(self.cameras)) != len(self.cameras):
            raise ValueError("duplicate cameras")
        if not all(type(x) is int and x > 0 for x in (self.width, self.height)):
            raise ValueError("image dimensions must be positive integers")
        if type(self.state) is not bool or type(self.normalized) is not bool:
            raise ValueError("state and normalized must be booleans")


def actions(
    value: Any, arms: int, dim: int, normalized: bool = False, control_mode: str = "eef_abs_pose"
) -> list[np.ndarray | None]:
    """Validate a single target or a nonempty chunk. Never clip invalid gripper/arm commands."""
    if value is None:
        return [None]
    a = np.array(value, dtype=np.float64, copy=True)
    if a.ndim == 1:
        a = a[None, :]
    if control_mode != "eef_abs_pose":
        if control_mode not in ("eef_delta_pose", "joint_pos") or normalized:
            raise ValueError("invalid control mode or normalization")
        if a.ndim != 2 or not len(a) or a.shape[1] != dim or not np.isfinite(a).all():
            raise ValueError("expected a finite action or chunk matching the robot card")
        if (np.abs(a[:, dim // arms - 1 :: dim // arms]) > 1).any():
            raise ValueError("gripper command outside the action space")
        return list(a)
    if a.ndim != 2 or not len(a) or a.shape[1] not in (8 * arms, dim) or not np.isfinite(a).all():
        raise ValueError("expected a finite action or chunk matching the robot card")
    arm = a[:, : 8 * arms].reshape(len(a), arms, 8)
    low, high = np.array(ActionSpec.pos_low), np.array(ActionSpec.pos_high)
    if normalized:
        if a.shape[1] != 8 * arms or (np.abs(arm) > 1).any():
            raise ValueError("normalized commands must be arm-only and within [-1, 1]")
        arm[..., :3] = low + (arm[..., :3] + 1) * (high - low) / 2
    if (arm[..., :3] < low).any() or (arm[..., :3] > high).any() or (np.abs(arm[..., 7]) > 1).any():
        raise ValueError("position or gripper command outside the action space")
    norm = np.linalg.norm(arm[..., 3:7], axis=-1, keepdims=True)
    if (norm < 1e-6).any() or not np.isfinite(norm).all():
        raise ValueError("invalid tool quaternion")
    arm[..., 3:7] /= norm
    return list(a)


class PolicyClient(Protocol):
    """User policies receive detached observations and return one action or a chunk."""

    def reset(self, obs: dict[str, Any]) -> None: ...

    def act(self, obs: dict[str, Any]) -> Any: ...


class Policy:
    """Adapter for a trusted local policy. Only this adapter sees the environment."""

    def __init__(self, client: PolicyClient, inputs: Inputs = Inputs(), *, identity: str | None = None):
        self.client, self.inputs = client, inputs
        self.card = ControllerCard(
            name=identity or getattr(client, "name", type(client).__qualname__),
            kind=getattr(client, "kind", "unspecified"),
            version=getattr(client, "version", None),
            weights=getattr(client, "weights", None),
            config={"inputs": asdict(inputs), "client": getattr(client, "config", {})},
        )

    def snapshot(self, obs):
        fields = obs if self.inputs.state else PROPRIO
        snapshot = {k: np.asarray(obs[k]).copy() for k in fields if k in obs}
        if self.inputs.cameras:
            snapshot["rgb"] = {
                key: self._render(key, self.inputs.width, self.inputs.height).copy() for key in self.inputs.cameras
            }
        return snapshot

    def reset(self, env, obs):
        if self.inputs.control_mode != "eef_abs_pose":
            env.set_control_mode(self.inputs.control_mode)
        self.arms, self.dim = len(env.arm_names), env.action_dim
        for name in self.inputs.cameras:
            if name not in env.scene.cameras:
                raise ValueError(f"unknown policy camera {name!r}")
        self._render = env.render if self.inputs.cameras else None
        self.client.reset(self.snapshot(obs))

    def infer(self, snapshot):
        return actions(self.client.act(snapshot), self.arms, self.dim, self.inputs.normalized, self.inputs.control_mode)

    def act(self, obs):
        result = self.infer(self.snapshot(obs))
        if len(result) != 1:
            raise ValueError("action chunks require a scheduled session")
        return result[0]


class Remote:
    """Small synchronous JSON transport, one session per endpoint. The scheduler owns concurrency."""

    def __init__(self, endpoint: str, timeout: float = 10.0):
        if not endpoint.startswith(("http://", "https://")) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("provide an HTTP(S) endpoint and positive timeout")
        self.endpoint, self.timeout = endpoint, timeout

    def _post(self, method, obs):
        data = json.dumps({"method": method, "observation": obs}, default=np.ndarray.tolist, allow_nan=False).encode()
        request = urllib.request.Request(self.endpoint, data, {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return json.load(response)

    def reset(self, obs):
        self._post("reset", obs)

    def act(self, obs):
        return self._post("act", obs)["action"]


def load_policy(factory: str, inputs: Inputs = Inputs()) -> Policy:
    module, sep, name = factory.partition(":")
    if not sep or not module or not name:
        raise ValueError("a policy factory is module:callable")
    return Policy(getattr(importlib.import_module(module), name)(), inputs, identity=factory)


class Stay:
    """Public-input example. Store the initial tool targets and issue them in two-step chunks."""

    name, kind, version = "stay", "scripted", "1"

    def reset(self, obs):
        self.target = np.column_stack((obs["tcp_pos"], obs["tcp_quat"], obs["gripper_cmd"])).ravel()

    def act(self, obs):
        return np.stack((self.target, self.target))
