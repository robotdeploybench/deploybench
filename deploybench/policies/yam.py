"""Shared YAM joint target timing and normalized gripper conversion."""

from collections import deque

import numpy as np

from deploybench.core.observations import YAM_CAMERAS
from deploybench.embodiments.catalog import I2RT_YAM_BIMANUAL
from deploybench.policies import InvalidCommand
from deploybench.policies.bimanual import GripperOpenings, render_views


def at_20hz(rows, hz, *, continuous_grippers=False):
    """Interpolate absolute joint targets on control tick boundaries, retaining the endpoint."""
    a = np.asarray(rows, dtype=float)
    if a.ndim != 2 or a.shape[1] != 14 or not len(a) or not np.isfinite(a).all() or not 0 < hz <= 1000:
        raise InvalidCommand("invalid YAM chunk")
    # Local flow matching can overshoot the opening bounds. Server contracts are strict.
    if not continuous_grippers and np.any((a[:, [6, 13]] < -0.01) | (a[:, [6, 13]] > 1.01)):
        raise InvalidCommand("expected normalized gripper openings")
    n = max(1, round(len(a) * 20 / hz))
    times = np.arange(1, n + 1) * len(a) / n
    result = np.stack([np.interp(times, np.arange(1, len(a) + 1), col) for col in a.T], axis=1)
    result[:, [6, 13]] = 1 - 2 * result[:, [6, 13]].clip(0, 1)
    return result


class YamController:
    """Query a local model at chunk boundaries using measured joints and RGB."""

    kind = "learned"
    weights: str
    version: str
    action_hz: int
    optional_wrists = False

    def __init__(self, model, prompt, horizon, preview=None):
        self.model = model
        self.prompt = prompt
        self.horizon = horizon
        self.preview = preview
        self.stop_requested = False
        self.config = dict(
            prompt=prompt,
            checkpoint=self.weights,
            revision=self.version,
            horizon=horizon,
            action_hz=self.action_hz,
            cameras=YAM_CAMERAS,
            control_mode="joint_pos",
        )

    def reset(self, env, obs):
        if (
            env.embodiment.id != I2RT_YAM_BIMANUAL.id
            or env.arm_names != ("left", "right")
            or not np.isclose(env.ik.dt, 0.05)
        ):
            raise ValueError("Controller requires bimanual YAM at 20 Hz")
        missing = set(YAM_CAMERAS.values()).difference(env.scene.cameras)
        if missing and (not self.optional_wrists or YAM_CAMERAS["overhead"] in missing):
            raise ValueError(f"Missing YAM cameras: {sorted(missing)}")
        self.cameras = {role: name for role, name in YAM_CAMERAS.items() if name not in missing}
        self.env = env
        env.set_control_mode("joint_pos")
        self.grippers = GripperOpenings(env)
        self.rows = deque()
        self.stats = {"chunks": 0, "rows": 0}

    @classmethod
    def unpack_actions(cls, actions):
        return at_20hz(actions, cls.action_hz, continuous_grippers=True)

    def act(self, obs):
        if self.stop_requested:
            return None
        if not self.rows:
            actions = self.predict(obs)
            chunk = self.unpack_actions(actions)
            if self.stop_requested:
                return None
            self.rows.extend(chunk[: self.horizon])
            self.stats["chunks"] += 1
        self.stats["rows"] += 1
        return self.rows.popleft()

    def predict(self, obs):
        images = render_views(self.env, self.cameras, (640, 360), self.preview)
        state = np.empty((2, 7), dtype=np.float32)
        for i, side in enumerate(self.env.arm_names):
            state[i, :6] = obs["robot_qpos"][self.env.ik.arm_slices[side]]
        state[:, 6] = self.grippers.read()
        return self.model.predict(images, state.ravel(), self.prompt)
