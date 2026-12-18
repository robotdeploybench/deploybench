"""Private prediction world of a batched episode. Needs neither Newton nor CUDA in this process."""

import math

import numpy as np

from deploybench.sim.steel_lane import SOLVED, LanePreview

from .planner import _overlap


class SteelLanePreview(LanePreview):
    """The batched counterpart of :class:`steel_preview.SteelPreview`, with the same strike test."""

    overlap = 0.0

    def __init__(self, source):
        super().__init__(source)
        self._robot = np.array([name.startswith("robot/") for name in self._geom_bodies])

    def restore(self, source):
        super().restore(source)
        self.overlap = 0.0

    def step(self, n=1):
        for _ in range(n):
            super().step(1)
            _ = self.data
            rows = self._port.contacts(SOLVED)
            if not (np.isfinite(rows["depth"]).all() and np.isfinite(rows["force"]).all()):
                raise FloatingPointError("non-finite Steel contact metrics")
            touching = (rows["force"] != 0) | (rows["depth"] != 0)
            rows = self._visible(rows[touching & (self._robot[rows["a"]] | self._robot[rows["b"]])])
            for a, b, depth, _ in rows.tolist():
                self.overlap = max(self.overlap, _overlap(*self._body_pair(a, b), depth))
                if self.overlap == math.inf:
                    break
