"""Simulation clock, event handling and object pools shared by task dynamics."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from deploybench.sim.interface import SimBackend

Emit = Callable[[dict[str, Any]], None]
CHECK_DT = 0.05


class TaskProcess:
    """Run task checks and drives before each physics step, then inspect solved contacts if needed."""

    done = False

    def __init__(self, cfg, backend: SimBackend, bindings, emit: Emit, *, check_dt: float = CHECK_DT) -> None:
        self.cfg, self.backend, self.bindings, self.emit = cfg, backend, bindings, emit
        self.dt = float(backend.dt)
        self._check_every = round(check_dt / self.dt)
        if self._check_every < 1 or abs(self._check_every * self.dt - check_dt) > 1e-9:
            raise ValueError(f"check_dt {check_dt} s is not a multiple of the physics step {self.dt} s")

    def _init_state(self, rng: np.random.Generator) -> None:
        self.rng = rng
        self._steps = 0

    @property
    def time(self) -> float:
        """Machine time since reset, in seconds."""
        return round(self._steps * self.dt, 9)

    @property
    def counts(self) -> dict[str, int]:
        return dict(self._stats)

    def physics_step(self) -> None:
        self._before_step()
        self.backend.step(1)
        self._steps += 1
        self._after_step()

    def _before_step(self) -> None:
        raise NotImplementedError

    def _after_step(self) -> None:
        """Optional checks on the solved pose."""

    def finalize(self) -> list[dict[str, Any]]:
        """Return outstanding events at session end."""
        return []


_UP = np.array([1.0, 0.0, 0.0, 0.0])


def grid_slots(
    n: int, floor_z: float, *, x0: float, y0: float, dx: float, dy: float, cols: int, dz: float
) -> tuple[tuple[float, float, float], ...]:
    """Park slots: ``cols`` columns at pitch ``dx`` going to -x from ``x0``, rows at pitch ``dy`` from ``y0``, ``dz`` above the floor."""
    return tuple((x0 - dx * (i % cols), y0 + dy * (i // cols), floor_z + dz) for i in range(n))


class PoolProcess(TaskProcess):
    """Processes with a fixed pool of bodies: park a pool body out of sight, or place it into the scene.

    The process provides ``backend``, ``bindings`` (its tuple of body names under ``_pool_field``), ``_park_pos``
    (park slot per body) and the boolean array ``_parked``; it overrides :meth:`_reset_body`.
    """

    _pool_field = "bodies"  # name of the tuple of pool bodies in ``bindings``

    def __init__(self, cfg, backend: SimBackend, bindings, emit: Emit, *, check_dt: float = CHECK_DT) -> None:
        super().__init__(cfg, backend, bindings, emit, check_dt=check_dt)
        self._n = len(getattr(bindings, self._pool_field))
        self._park_pos = np.asarray(bindings.park_slots, dtype=float).reshape(self._n, 3)

    def _init_state(self, rng: np.random.Generator) -> None:
        super()._init_state(rng)
        self._parked = np.ones(self._n, dtype=bool)

    def _park_all(self) -> None:
        for i in range(self._n):
            self._park(i)

    @property
    def active(self) -> np.ndarray:
        return ~self._parked

    def _pool_name(self, i: int) -> str:
        return getattr(self.bindings, self._pool_field)[i]

    def _reset_body(self, i: int, parked: bool) -> None:
        """Clear the per-body timers and memories of body ``i`` (``parked``: it just went back to the pool)."""

    def _park(self, i: int) -> None:
        """Back to the pool: out of sight, hidden, at rest (the backend zeroes its velocity)."""
        name = self._pool_name(i)
        self.backend.set_body_pose(name, self._park_pos[i], _UP)
        self.backend.set_body_visible(name, False)
        self._parked[i] = True
        self._reset_body(i, True)

    def _place(self, i: int, pos: np.ndarray, quat: np.ndarray) -> None:
        name = self._pool_name(i)
        self.backend.set_body_pose(name, np.asarray(pos, dtype=float), np.asarray(quat, dtype=float))
        self.backend.set_body_visible(name, True)
        self._parked[i] = False
        self._reset_body(i, False)


class BatchProcess(PoolProcess):
    """Judge each boundary once, including the last action of a finite order."""

    def _before_step(self) -> None:
        if self._steps == 0 or (not self.cfg.order_mode and self._steps % self._check_every == 0):
            self._checks()

    def _after_step(self) -> None:
        if self.cfg.order_mode and self._steps % self._check_every == 0:
            self._checks()
