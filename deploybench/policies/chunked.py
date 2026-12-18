"""Shared inference loop for policies that predict chunks of joint targets."""

from collections import deque

from deploybench.core.observations import render_views
from deploybench.embodiments.control import JointControl


class ChunkedController:
    control: type[JointControl]
    kind = "learned"
    weights: str
    version: str
    action_hz: int
    optional_wrists = False
    image_size = (640, 360)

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
            cameras=self.control.cameras,
            control_mode="joint_pos",
        )

    def reset(self, env, obs):
        self.robot = self.control(env, optional_wrists=self.optional_wrists)
        self.env = env
        self.rows = deque()
        self.stats = {"chunks": 0, "rows": 0}

    @classmethod
    def unpack_actions(cls, actions):
        return cls.control.targets(actions, cls.action_hz)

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
        images = render_views(self.env, self.robot.cameras, self.image_size, self.preview)
        return self.model.predict(images, self.robot.state(obs), self.prompt)
