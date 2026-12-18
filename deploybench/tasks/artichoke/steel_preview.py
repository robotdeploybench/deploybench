"""Private Steel world for the privileged finite-batch peeler expert."""

import copy
import math

import mujoco
import numpy as np

from deploybench.sim.steel_backend import SteelBackend

from .planner import _overlap


class SteelPreview(SteelBackend):
    mutable_fields = ("geom_group", "geom_contype", "geom_conaffinity", "geom_rgba")

    def __init__(self, source):
        # The recording has already parked unused heads. Include their collision
        # shapes in the new world so that Newton shape indices still agree.
        model = copy.copy(source.model)
        for b, saved in source._hidden.items():
            start = model.body_geomadr[b]
            geoms = slice(start, start + model.body_geomnum[b])
            model.geom_contype[geoms] = saved[:, 0]
            model.geom_conaffinity[geoms] = saved[:, 1]
        super().__init__(model, take_ownership=True)
        self._checkpoint = self.world.state()

    def checkpoint(self):
        self._checkpoint.assign(self._states[self._index])
        self.solver._friction_patches.snapshot_history()

    def restore(self, source):
        for field in self.mutable_fields:
            np.copyto(getattr(self.model, field), getattr(source.model, field))
        self._hidden = source._hidden.copy()
        mujoco.mj_copyData(self.data, self.model, source.data)
        self._kin_stale = self._fwd_stale = True
        self._solved = False
        self._visibility_dirty = True
        self._state_dirty = False
        self._last_ctrl.fill(np.nan)
        self._index = 0
        self._states[0].assign(self._checkpoint if source.solver is self.solver else source._states[source._index])
        # Newton's public State omits static friction anchors. The pinned
        # version carries them in a separate solver buffer, even without
        # warm-started impulses. Never write the live solver's history.
        patches = self.solver._friction_patches
        if source.solver is self.solver:
            patches.restore_history()
        else:
            previous = source.solver._friction_patches
            patches._copy_history(previous.previous, previous.previous_q, patches.previous, patches.previous_q)
        self.overlap = 0.0

    def step(self, n=1):
        for _ in range(n):
            super().step(1)
            for (a, b), depth, force in self.contact_metrics():
                if not force and not depth:
                    continue
                self.overlap = max(self.overlap, _overlap(a, b, depth))
                if self.overlap == math.inf:
                    break
