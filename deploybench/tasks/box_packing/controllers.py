"""Reference and stress-test controllers of BoxPacking-v0 besides the scripted expert.

``RandomController`` commands random TCP targets and gripper states inside the workspace above the
bench. It never packs anything on purpose; it exists to show that the session runner, the event log
and ``deploybench verify`` survive an uncooperative policy (collisions, dropped boxes, boxes pushed
off the bench). It is seeded, so a run is reproducible.
"""

from __future__ import annotations

import numpy as np

from deploybench import __version__
from deploybench.tasks.box_packing.expert import tool_down_quat


class RandomController:
    """Random walk of each TCP target over the bench (tool down), random gripper toggles."""

    name = "random"
    kind = "scripted"
    version = __version__
    state = "random"

    def __init__(self, seed: int = 0, step_m: float = 0.02) -> None:
        self.seed, self.step = seed, step_m
        self.config = {"seed": seed, "step_m": step_m}
        self._rng = np.random.default_rng(seed)

    def reset(self, env, obs: dict) -> None:
        self._rng = np.random.default_rng(self.seed)
        self._n = len(env.arm_names)
        lay = env.cfg.layout
        self._lo = np.array([lay.bench_front + 0.08, -0.45, 0.02])
        self._hi = np.array([lay.bench_front + lay.bench_depth - 0.2, 0.45, 0.30])
        self._pos = np.array(obs["tcp_pos"], dtype=float)
        self._quat = [
            tool_down_quat(np.array([-1.0, 0.0, 0.0] if k == 0 else [1.0, 0.0, 0.0]), 20.0) for k in range(self._n)
        ]
        self._grip = np.full(self._n, -1.0)

    def act(self, obs: dict) -> np.ndarray:
        out = []
        for k in range(self._n):
            self._pos[k] = np.clip(self._pos[k] + self._rng.normal(0.0, self.step, 3), self._lo, self._hi)
            if self._rng.random() < 0.05:
                self._grip[k] = -self._grip[k]
            out += [*self._pos[k], *self._quat[k], self._grip[k]]
        return np.array(out)


def make_random() -> RandomController:
    return RandomController()
