"""Advance independent copies of one station with a single Steel solver per GPU.

Host buffers hold one row per world in Newton's conventions. Lanes fill rows and
the engine uploads only the rows that changed. All worlds step together, so a
caller must not request a step while a world still needs a decision.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial
from time import perf_counter

import mujoco as mj
import newton
import numpy as np
import warp as wp
from newton._src.solvers.steel.friction_patches import _PatchFrame

from deploybench.sim.steel_backend import measure_contacts
from deploybench.sim.steel_scene import build_steel_worlds, make_solver


@wp.kernel
def _copy_rows(
    mask: wp.array[wp.bool], width: int, source: wp.array[float], target: wp.array[float]
):  # one thread per coordinate
    i = wp.tid()
    if mask[i // width]:
        target[i] = source[i]


_NO_KEY = 0x7FFFFFFFFFFFFFFF


@wp.kernel
def _copy_world_rows(mask: wp.array[wp.bool], source: wp.array2d[int], target: wp.array2d[int]):
    w, i = wp.tid()
    if mask[w]:
        target[w, i] = source[w, i]


@wp.func
def _history_world(frame: _PatchFrame, body_world: wp.array[int], entry: int):
    body = frame.body_a[entry]
    if body < 0:
        body = frame.body_b[entry]
    return body_world[body]


@wp.kernel
def _select_history(
    mask: wp.array[wp.bool],
    selected: wp.bool,
    body_world: wp.array[int],
    frame: _PatchFrame,
    offset: int,
    flags: wp.array[int],
):
    """Flag sorted history rows of worlds inside (or outside) the mask."""
    i = wp.tid()
    flags[offset + i] = 0
    if frame.keys[i] != wp.int64(_NO_KEY):
        flags[offset + i] = int(mask[_history_world(frame, body_world, frame.indices[i])] == selected)


@wp.kernel
def _clear_history(frame: _PatchFrame, remap: wp.array[int]):
    i = wp.tid()
    if i < frame.valid.shape[0]:
        frame.keys[i] = wp.int64(_NO_KEY)
        frame.indices[i] = i
        frame.owner[i] = -1
        frame.valid[i] = 0
        frame.tangent_impulse[i] = wp.vec3(0.0)
    remap[i] = -1


@wp.kernel
def _gather_history(
    flags: wp.array[int],
    slots: wp.array[int],
    offset: int,
    source: _PatchFrame,
    target: _PatchFrame,
    remap: wp.array[int],
):
    i = wp.tid()
    s = slots[offset + i]
    if flags[offset + i] == 0 or s >= target.valid.shape[0]:
        return
    c = source.indices[i]
    remap[offset + c] = s
    target.keys[s] = source.keys[i]
    target.indices[s] = s
    target.normal[s] = source.normal[c]
    target.displacement[s] = source.displacement[c]
    target.mu[s] = source.mu[c]
    target.body_a[s] = source.body_a[c]
    target.body_b[s] = source.body_b[c]
    target.shape_a[s] = source.shape_a[c]
    target.shape_b[s] = source.shape_b[c]
    target.anchor_a[s] = source.anchor_a[c]
    target.anchor_b[s] = source.anchor_b[c]
    target.surface_a[s] = source.surface_a[c]
    target.surface_b[s] = source.surface_b[c]
    target.valid[s] = source.valid[c]
    target.tangent_impulse[s] = source.tangent_impulse[c]


@wp.kernel
def _relink_history(
    flags: wp.array[int],
    slots: wp.array[int],
    offset: int,
    source: _PatchFrame,
    target: _PatchFrame,
    remap: wp.array[int],
):
    """Anchors of one region share an owner entry, which moved with the rest."""
    i = wp.tid()
    s = slots[offset + i]
    if flags[offset + i] == 0 or s >= target.valid.shape[0]:
        return
    owner = source.owner[source.indices[i]]
    if owner >= 0 and owner < source.valid.shape[0]:
        owner = remap[offset + owner]
    target.owner[s] = owner


class WorldStore:
    """Integration state and static-friction history for every world of a batch."""

    def __init__(self, batch):
        self.state = batch.world.state()
        patches = batch.solver._friction_patches
        self.history = patches._frame(patches.capacity, batch.device) if patches.view.enabled else None
        self.poses = wp.zeros_like(patches.previous_q) if patches.view.enabled else None


class SteelBatch:
    def __init__(self, model: mj.MjModel, worlds: int, *, graph=True, contacts_per_world=None, **solver):
        if not wp.get_device().is_cuda:
            raise RuntimeError("Steel needs CUDA for robot joint friction.")
        data = mj.MjData(model)
        mj.mj_forward(model, data)
        self.worlds, self.model = worlds, model
        self.dt = float(model.opt.timestep)
        self.world, self.links, self.geoms, self.drives = build_steel_worlds(model, data, worlds)
        world = self.world
        self.device = world.device
        limit = None if contacts_per_world is None else contacts_per_world * worlds
        self.pipeline = newton.CollisionPipeline(world, broad_phase="nxn", deterministic=True, rigid_contact_max=limit)
        self._contacts = self.pipeline.contacts()
        # A lane can query a freshly written pose while others still read their last solve.
        self._probe = self.pipeline.contacts()
        self.solver = make_solver(world, model, **solver)
        self._observables = self.solver.observables(["contact_f"], contacts=self._contacts)
        self._metrics = wp.empty(self._contacts.rigid_contact_max, dtype=wp.vec2, device=self.device)
        self._states = (world.state(), world.state())
        self._index = 0
        self._graphs = {}
        self._use_graph = graph
        self.control = world.control()
        self._arrays = {
            "target_q": self.control.joint_target_q,
            "target_qd": self.control.joint_target_qd,
            "groups": world.shape_collision_group,
            "gravity": world.body_disable_gravity,
            "lower": world.joint_limit_lower,
            "upper": world.joint_limit_upper,
        }
        # Initial rows double as the reset template for every lane.
        self.host = {k: self._rows(v) for k, v in self._arrays.items()}
        self.host.update(q=self._rows(world.joint_q), qd=self._rows(world.joint_qd))
        self.q, self.qd = self.host["q"].copy(), self.host["qd"].copy()
        self._staging = {k: wp.zeros_like(getattr(world, name)) for k, name in (("q", "joint_q"), ("qd", "joint_qd"))}
        self._mask = wp.zeros(worlds, dtype=wp.bool, device=self.device)
        self._articulation_world = world.articulation_world.numpy()
        self._solved_rows = self._probe_rows = self._merge = None
        self.stats = dict.fromkeys(("steps", "reads", "uploads", "physics_s", "read_s", "upload_s", "contact_s"), 0)

    def _rows(self, array):
        return array.numpy().reshape(self.worlds, -1).copy()

    def _world_mask(self, worlds: Sequence[int]):
        mask = np.zeros(self.worlds, dtype=bool)
        mask[worlds] = True
        return mask

    @property
    def state(self) -> newton.State:
        """Live device arrays after the last step, with each world in one contiguous block."""
        return self._states[self._index]

    def upload(self, name: str) -> None:
        """Send one family of model inputs or servo targets. Rows of other worlds are unchanged."""
        self._arrays[name].assign(self.host[name].ravel())
        self.stats["uploads"] += 1

    def write_states(self, worlds: Sequence[int]) -> None:
        """Teleport the selected worlds to their host rows. Never rewrite a neighbor's coordinates."""
        start = perf_counter()
        mask = self._world_mask(worlds)
        self._mask.assign(mask)
        state = self._states[self._index]
        for name, target in (("q", state.joint_q), ("qd", state.joint_qd)):
            source = self._staging[name]
            source.assign(self.host[name].ravel())
            width = self.host[name].shape[1]
            wp.launch(_copy_rows, dim=len(target), inputs=[self._mask, width, source], outputs=[target])
        selected = wp.array(mask[self._articulation_world], dtype=wp.bool, device=self.device)
        newton.eval_fk(self.world, state.joint_q, state.joint_qd, state, mask=selected)
        self._probe_rows = None
        self.stats["uploads"] += 1
        self.stats["upload_s"] += perf_counter() - start

    def reset_solver(self, worlds: Sequence[int]) -> None:
        """Clear solver history and capacity flags of the selected worlds only."""
        mask = wp.array(np.append(self._world_mask(worlds), False), dtype=wp.bool, device=self.device)
        self.solver.reset(self._states[self._index], world_mask=mask)

    def new_store(self):
        """Buffers that can hold a copy of every world."""
        return WorldStore(self)

    def live_store(self):
        """The running state and history, in the layout of :class:`WorldStore`. Not a copy."""
        patches = self.solver._friction_patches
        store = WorldStore.__new__(WorldStore)
        store.state, store.history, store.poses = self.state, None, None
        if patches.view.enabled:
            store.history, store.poses = patches.previous, patches.previous_q
        return store

    def copy_worlds(self, worlds: Sequence[int], source, target) -> None:
        """Copy some worlds between stores of batches with the same station and world count.

        Newton's public state omits the static friction anchors. The pinned version keeps
        them in solver frames sorted by body pair, shared by all worlds. Merge the selected
        rows and keep their order, so a world continues exactly as it would in the source.
        """
        self._mask.assign(self._world_mask(worlds))
        for name, value in vars(target.state).items():
            if isinstance(value, wp.array) and value.size:
                a, b = (self._world_rows(getattr(store.state, name)) for store in (source, target))
                wp.launch(_copy_world_rows, dim=b.shape, inputs=[self._mask, a], outputs=[b])
        if target.history is not None:
            a, b = self._world_rows(source.poses), self._world_rows(target.poses)
            wp.launch(_copy_world_rows, dim=b.shape, inputs=[self._mask, a], outputs=[b])
            self._merge_history(source.history, target.history)
        self._probe_rows = None

    def _world_rows(self, array):
        words = array.size * wp.types.type_size_in_bytes(array.dtype) // 4
        if words % self.worlds:
            raise ValueError("state array is not divided evenly between worlds")
        return wp.array(ptr=array.ptr, dtype=int, shape=(self.worlds, words // self.worlds), device=array.device)

    def _merge_history(self, source, target):
        patches = self.solver._friction_patches
        n = patches.capacity
        if self._merge is None:
            make = partial(wp.zeros, 2 * n, dtype=int, device=self.device)
            self._merge = patches._frame(n, self.device), make(), make(), make()
        merged, flags, slots, remap = self._merge
        wp.launch(_clear_history, dim=2 * n, inputs=[merged, remap])
        parts = ((target, False, 0), (source, True, n))
        for frame, selected, offset in parts:
            inputs = [self._mask, selected, patches.body_world, frame, offset]
            wp.launch(_select_history, dim=n, inputs=inputs, outputs=[flags])
        wp.utils.array_scan(flags, slots, inclusive=False)
        if int(slots.numpy()[-1]) + int(flags.numpy()[-1]) > n:
            raise RuntimeError("Steel friction history exceeds its capacity")
        for kernel in (_gather_history, _relink_history):
            for frame, _, offset in parts:
                wp.launch(kernel, dim=n, inputs=[flags, slots, offset, frame, merged, remap])
        wp.utils.radix_sort_pairs(merged.keys, merged.indices, n)
        # Poses were merged separately. An empty array leaves them alone here.
        none = wp.zeros(0, dtype=wp.transform, device=self.device)
        patches._copy_history(merged, none, target, none)

    def _advance(self):
        src, dst = self._states[self._index], self._states[1 - self._index]
        c = self._contacts
        self.pipeline.collide(src, c)
        self.solver.step(src, dst, self.control, c, self.dt, observables=self._observables)
        # Contact witnesses are local to the pre-step poses, including for batched steps.
        wp.launch(
            measure_contacts,
            dim=c.rigid_contact_max,
            inputs=[
                c.rigid_contact_count,
                self.world.shape_body,
                src.body_q,
                c.rigid_contact_shape0,
                c.rigid_contact_shape1,
                c.rigid_contact_point0,
                c.rigid_contact_point1,
                c.rigid_contact_margin0,
                c.rigid_contact_margin1,
                c.rigid_contact_normal,
                self._observables.contact_f,
            ],
            outputs=[self._metrics],
            device=self.device,
        )

    def step(self, n: int = 1) -> None:
        """Advance every world by ``n`` physics steps and refresh ``q`` and ``qd``."""
        start = perf_counter()
        for _ in range(n):
            if not self._use_graph:
                self._advance()
            else:
                # Each graph owns one direction of the double buffer.
                if self._index not in self._graphs:
                    with wp.ScopedCapture(device=self.device) as capture:
                        self._advance()
                    self._graphs[self._index] = capture.graph
                wp.capture_launch(self._graphs[self._index])
            self._index = 1 - self._index
        wp.synchronize_device(self.device)
        middle = perf_counter()
        state = self._states[self._index]
        self.q[:] = state.joint_q.numpy().reshape(self.q.shape)
        self.qd[:] = state.joint_qd.numpy().reshape(self.qd.shape)
        self._solved_rows = self._probe_rows = None
        self.stats["steps"] += n
        self.stats["reads"] += 1
        self.stats["physics_s"] += middle - start
        self.stats["read_s"] += perf_counter() - middle

    def overflowed(self) -> np.ndarray:
        """Per-world capacity flags since each world's last reset. A global flag marks every world."""
        flags = self.solver.constraint_overflow.numpy()
        return flags[:-1] | flags[-1]

    def check(self) -> None:
        """Raise on lost contacts, dropped rows or rejected input in any world."""
        self.solver.check_constraint_capacity()

    def _split(self, contacts, metrics):
        """Group contact points by world, keeping the buffer order within each world."""
        n = int(contacts.rigid_contact_count.numpy()[0])
        if n > contacts.rigid_contact_max:
            raise RuntimeError("Steel contact buffer overflow")
        dtype = [("a", np.int32), ("b", np.int32), ("depth", np.float32), ("force", np.float32)]
        rows = np.zeros(n, dtype=dtype)
        if not n:
            return [rows] * self.worlds
        s, t = contacts.rigid_contact_shape0[:n].numpy(), contacts.rigid_contact_shape1[:n].numpy()
        shapes = len(self.geoms)
        owner = s // shapes
        if np.any(owner != t // shapes):
            raise RuntimeError("Steel contact joins two worlds")
        rows["a"], rows["b"] = self.geoms[s % shapes], self.geoms[t % shapes]
        if metrics is not None:
            values = metrics[:n].numpy()
            rows["depth"], rows["force"] = values[:, 0], values[:, 1]
        order = np.argsort(owner, kind="stable")
        return np.split(rows[order], np.cumsum(np.bincount(owner, minlength=self.worlds))[:-1])

    def solved_contacts(self, world: int) -> np.ndarray:
        """Geom pairs, penetration (m) and force (N) of the last completed step."""
        if self._solved_rows is None:
            start = perf_counter()
            self._solved_rows = self._split(self._contacts, self._metrics)
            self.stats["contact_s"] += perf_counter() - start
        return self._solved_rows[world]

    def probe_contacts(self, world: int) -> np.ndarray:
        """Geom pairs at the current poses, without advancing or disturbing the last solve."""
        if self._probe_rows is None:
            start = perf_counter()
            self.pipeline.collide(self._states[self._index], self._probe)
            self._probe_rows = self._split(self._probe, None)
            self.stats["contact_s"] += perf_counter() - start
        return self._probe_rows[world]

    def close(self) -> None:
        self._graphs.clear()
