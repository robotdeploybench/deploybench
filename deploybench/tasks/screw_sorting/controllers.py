"""Reference controllers of ScrewSorting-v0 that need no task knowledge: hold and random actions.

``hold`` is built into the runner. :class:`RandomController` draws a uniform random TCP waypoint per
arm every second (inside the workspace above the bench) and a random gripper command, then moves
towards it through the action space. It never sorts anything on purpose; it checks that arbitrary
actions neither crash the env nor corrupt the event log, and it gives a floor for assisted events.
"""

from __future__ import annotations

import numpy as np

from deploybench import __version__
from deploybench.tasks.screw_sorting.env import CONTROL_DT

_LOW = np.array([0.25, -0.40, 0.03])  # world box the random waypoints are drawn from (m)
_HIGH = np.array([0.90, 0.40, 0.35])


class RandomController:
    """Uniform random waypoints and gripper commands, seeded (``seed`` or the env's reset seed)."""

    name = "random"
    kind = "scripted"
    version = __version__
    state = "random"

    def __init__(self, seed: int = 0, speed: float = 0.3, period_s: float = 1.0) -> None:
        self.config = {"seed": seed, "speed": speed, "period_s": period_s}
        self._seed, self._speed, self._every = seed, speed, max(1, round(period_s / CONTROL_DT))

    def reset(self, env, obs: dict) -> None:
        self._rng = np.random.default_rng(self._seed)
        self._action = env.hold_action().reshape(-1, 8)
        self._goal = self._action[:, :3].copy()
        self._step = 0

    def act(self, obs: dict) -> np.ndarray:
        if self._step % self._every == 0:
            self._goal = self._rng.uniform(_LOW, _HIGH, size=self._goal.shape)
            self._action[:, 7] = self._rng.choice([-1.0, 1.0], size=len(self._action))
        self._step += 1
        d = self._goal - self._action[:, :3]
        n = np.linalg.norm(d, axis=1, keepdims=True)
        self._action[:, :3] += d * np.minimum(1.0, self._speed * CONTROL_DT / np.maximum(n, 1e-9))
        return self._action.reshape(-1).copy()


def make_random() -> RandomController:
    """Factory for ``"deploybench.tasks.screw_sorting.controllers:make_random"``."""
    return RandomController()
