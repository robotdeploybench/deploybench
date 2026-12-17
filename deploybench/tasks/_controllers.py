"""Task-independent reference controllers, registered by name in ``make_controller``.

``"hold"`` (``_runner.HoldController``) keeps the rest pose and is the floor of every task. ``"random"`` is
:class:`RandomController`: it perturbs each arm's TCP target by a bounded random walk around the rest pose and
flips the gripper at random. It uses only the action layout (8 numbers per arm, see ``env`` of each task), so it
runs on every task and every robot card; it exercises the whole action space and any contact it makes, and shows
what the benchmark scores without skill. It is seeded: the same seed gives the same actions.

BoxPacking-v0 and ScrewSorting-v0 also keep their own task-bounded random controllers
(``controllers:make_random``): those draw targets over the workspace of the bench, a different stress test.
"""

from __future__ import annotations

import numpy as np


class RandomController:
    """Bounded random walk of every TCP target around its rest pose, random gripper flips (seeded)."""

    name = "random"
    kind = "scripted"
    version = "0.1"
    state = "random"

    def __init__(self, seed: int = 0, step_m: float = 0.01, span_m: float = 0.25) -> None:
        self.seed, self.step_m, self.span_m = seed, step_m, span_m
        self.config = {"seed": seed, "step_m": step_m, "span_m": span_m}

    def reset(self, env, obs: dict) -> None:
        self._rng = np.random.default_rng(self.seed)
        self._base = np.asarray(env.hold_action(), dtype=float).reshape(-1, 8)
        self._offset = np.zeros((len(self._base), 3))
        self._grip = np.full(len(self._base), -1.0)

    def act(self, obs: dict) -> np.ndarray:
        n = len(self._base)
        self._offset = np.clip(self._offset + self._rng.normal(0.0, self.step_m, (n, 3)), -self.span_m, self.span_m)
        flip = self._rng.random(n) < 0.02
        self._grip = np.where(flip, -self._grip, self._grip)
        a = self._base.copy()
        a[:, :3] += self._offset
        a[:, 7] = self._grip
        return a.reshape(-1)


def make_random() -> RandomController:
    return RandomController()
