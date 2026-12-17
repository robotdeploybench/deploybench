"""The pool of free bodies every task process draws from: a hidden grid of park slots, ``_park`` and ``_place``.

Every task keeps a fixed pool of free bodies (artichokes, boxes, parts, camshafts). Bodies not in play are parked on
a grid behind the robot station, hidden and at rest; the process moves one into the scene (``_place``) when the
supply asks for it and back (``_park``) when it is judged and removed. What differs is only the per-body bookkeeping
cleared at each move, which a process declares in :meth:`PoolBodies._reset_body`.
"""

from __future__ import annotations

import numpy as np

_UP = np.array([1.0, 0.0, 0.0, 0.0])


def grid_slots(
    n: int, floor_z: float, *, x0: float, y0: float, dx: float, dy: float, cols: int, dz: float
) -> tuple[tuple[float, float, float], ...]:
    """Park slots: ``cols`` columns at pitch ``dx`` going to -x from ``x0``, rows at pitch ``dy`` from ``y0``, ``dz`` above the floor."""
    return tuple((x0 - dx * (i % cols), y0 + dy * (i // cols), floor_z + dz) for i in range(n))


class PoolBodies:
    """Mixin for a task process: park a pool body out of sight, or place it into the scene.

    The process provides ``backend``, ``bindings`` (its tuple of body names under ``_pool_field``), ``_park_pos``
    (park slot per body) and the boolean array ``_parked``; it overrides :meth:`_reset_body`.
    """

    _pool_field = "bodies"  # name of the tuple of pool bodies in ``bindings``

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
