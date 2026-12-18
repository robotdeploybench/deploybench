"""One task episode on a shared :class:`SteelBatch`, with the unchanged backend interface.

Every lane keeps its own MuJoCo mirror, clock, machine state and expert. Steps
accumulate until the task reads or writes simulator state, then the lane waits
for its world. The engine advances all worlds by the shortest outstanding
request, so each lane sees exactly the physics steps it asked for.
"""

from __future__ import annotations

import copy
import ctypes
import mmap
import struct
import threading
from contextlib import contextmanager
from multiprocessing import connection, shared_memory

import mujoco as mj
import numpy as np

from deploybench.sim.mujoco_backend import MujocoBackend
from deploybench.sim.steel_state import FreeJointMap

START, STEP, SOLVED, PROBE, STOP, SAVE, LOAD_SAVED, LOAD_LIVE = range(8)
LIVE = 0
_REQUEST = struct.Struct("iii")
_OK = b"\0"
# Rows a lane can change before its next request, in upload order.
FAMILIES = ("target_q", "target_qd", "groups", "gravity", "lower", "upper", "state", "reset")
_CONTACT = np.dtype([("a", np.int32), ("b", np.int32), ("depth", np.float32), ("force", np.float32)])
_local = threading.local()


@contextmanager
def lane_factory(factory):
    """Route ``make_backend("steel")`` on this thread to a lane of a shared engine."""
    _local.factory = factory
    try:
        yield
    finally:
        _local.factory = None


def active_factory():
    return getattr(_local, "factory", None)


def release_textures(model: mj.MjModel) -> None:
    """Return the pages of a private model's textures to the system. They read as zeros afterwards.

    A lane never renders, yet textures are most of a compiled station (100 of 140 MB in
    Box Packing). Saved poses are rendered by another process with its own model.
    """
    data = model.tex_data
    page = mmap.PAGESIZE
    start = -(-data.ctypes.data // page) * page
    size = (data.ctypes.data + data.nbytes - start) // page * page
    if size > 0 and hasattr(mmap, "MADV_DONTNEED"):
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.madvise(ctypes.c_void_p(start), ctypes.c_size_t(size), mmap.MADV_DONTNEED):
            raise OSError(ctypes.get_errno(), "could not release texture memory")


class Blueprint(MujocoBackend):
    """The exact Steel station without a solver, to size an engine or replay its poses."""

    name = "steel"


class SharedRows:
    """Named arrays with one row per world, visible to the engine and every worker."""

    def __init__(self, layout, name=None):
        # layout: {key: (shape, dtype string)}
        self.layout = layout
        size = sum(self._bytes(*spec) for spec in layout.values())
        self.block = shared_memory.SharedMemory(name=name, create=name is None, size=0 if name else size)
        self._owner = name is None
        self.arrays = {}
        offset = 0
        for key, (shape, dtype) in layout.items():
            self.arrays[key] = np.ndarray(shape, dtype, self.block.buf, offset)
            offset += self._bytes(shape, dtype)

    @staticmethod
    def _bytes(shape, dtype):
        return -(-int(np.prod(shape)) * np.dtype(dtype).itemsize // 64) * 64

    def close(self):
        self.arrays.clear()
        try:
            self.block.close()
        except BufferError:
            pass  # A lane still holds a view. The mapping ends with its process.
        if self._owner:
            self.block.unlink()


class Port:
    """Lane side of one world. ``rows`` maps each family to this world's row.

    A planner can own a second world for predictions. Both ports then share one
    connection, since a lane only ever waits for one of them.
    """

    def __init__(self, conn, rows, template, group=LIVE):
        self.conn, self.rows, self.template, self.group = conn, rows, template, group

    def request(self, op, n=0):
        self.conn.send_bytes(_REQUEST.pack(op, self.group, n))
        reply = self.conn.recv_bytes()
        if reply[:1] != _OK:
            raise RuntimeError(reply[1:].decode())
        return reply[1:]

    def contacts(self, op):
        return np.frombuffer(self.request(op), dtype=_CONTACT)


class SteelLane(MujocoBackend):
    """Steel dynamics of one world. ``data`` is the mirror and completes pending steps when read."""

    name = "steel"

    preview_port: Port | None = None

    def __init__(self, model: mj.MjModel, port: Port, links, geoms, drives, *, take_ownership=False):
        self._pending = 0
        self._data = None
        super().__init__(model, take_ownership=take_ownership)
        model = self.model
        release_textures(model)
        self._port, self._links, self._geoms, self._drives = port, links, geoms, drives
        self._shape_bodies = model.geom_bodyid[geoms]
        self._free = FreeJointMap(model)
        self._locks = np.flatnonzero(model.eq_obj2id < 0)
        self._kp = -model.actuator_biasprm[:, 1]
        self._kd = -model.actuator_biasprm[:, 2]
        self._position = self._kp > 0
        self._target_q = model.jnt_qposadr[drives[self._position]]
        self._target_qd = model.jnt_dofadr[drives[~self._position]]
        self.reset()

    @property
    def data(self):
        if self._pending:
            self._flush()
        return self._data

    @data.setter
    def data(self, value):
        self._data = value

    def reset(self):
        self._pending = 0  # Discard steps no one observed.
        super().reset()
        for name, row in self._port.template.items():
            if name in self._port.rows:
                self._port.rows[name][:] = row
        self._write_limits()
        self._mark("target_q", "target_qd", "groups", "gravity", "state", "reset")
        self._last_ctrl = np.full(self.model.nu, np.nan)
        self._solved = False
        self._fwd_stale = True

    def _mark(self, *names):
        for name in names:
            self._port.rows["dirty"][FAMILIES.index(name)] = 1

    def _touched(self):
        super()._touched()
        self._solved = False
        self._mark("state")

    def set_body_visible(self, body, visible):
        if self.body_visible(body) == visible:
            return
        _ = self.data  # Complete steps taken with the previous collision mask.
        super().set_body_visible(body, visible)
        self._write_visibility()
        self._mark("state")

    def _write_visibility(self):
        rows, template = self._port.rows, self._port.template
        rows["groups"][:] = template["groups"]
        rows["gravity"][:] = template["gravity"]
        for b in self._hidden:
            rows["groups"][self._shape_bodies == b] = 0
            if self._links[b] >= 0:
                rows["gravity"][self._links[b]] = True
        self._mark("groups", "gravity")

    def set_equality_active(self, name, active):
        if self.model.eq_obj2id[self._eqid(name)] >= 0:
            raise NotImplementedError("Steel's gripper mimic is fixed at compilation")
        super().set_equality_active(name, active)
        self._write_limits()

    def _write_limits(self):
        rows, template = self._port.rows, self._port.template
        rows["lower"][:], rows["upper"][:] = template["lower"], template["upper"]
        # An engaged fold latch constrains the crease to a single angle.
        for i in self._locks:
            if self.data.eq_active[i]:
                d = self.model.jnt_dofadr[self.model.eq_obj1id[i]]
                rows["lower"][d] = rows["upper"][d] = self.model.eq_data[i, 0]
        self._mark("lower", "upper")

    def _write_rows(self):
        """Convert pending edits and servo commands to Newton rows, as the single-world backend does."""
        m, d, rows = self.model, self._data, self._port.rows
        if rows["dirty"][FAMILIES.index("state")]:
            q, v = self._port.template["q"].copy(), self._port.template["qd"].copy()
            q[: m.nq], v[: m.nv] = d.qpos, d.qvel
            self._free.convert(q, v, m.body_ipos, to_steel=True)
            rows["q"][:], rows["qd"][:] = q, v
        if not np.array_equal(self._last_ctrl, d.ctrl):
            self._last_ctrl[:] = d.ctrl
            ctrl = np.where(m.actuator_ctrllimited, np.clip(d.ctrl, *m.actuator_ctrlrange.T), d.ctrl)
            drive = m.actuator_gainprm[:, 0] * ctrl
            pos = self._position
            rows["target_q"][self._target_q] = drive[pos] / self._kp[pos]
            self._mark("target_q")
            if len(self._target_qd):
                rows["target_qd"][self._target_qd] = drive[~pos] / self._kd[~pos]
                self._mark("target_qd")

    def step(self, n=1):
        if n <= 0:
            return
        if not self._pending:
            self._write_rows()
        self._pending += n

    def _flush(self):
        n, self._pending = self._pending, 0
        self._port.request(STEP, n)
        d, m, rows = self._data, self.model, self._port.rows
        d.qpos[:] = rows["q_out"][: m.nq]
        d.qvel[:] = rows["qd_out"][: m.nv]
        if not (np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()):
            raise FloatingPointError("non-finite Steel state")
        self._free.convert(d.qpos, d.qvel, m.body_ipos, to_steel=False)
        d.time += n * self.dt
        self._kin_stale, self._fwd_stale = True, False
        self._solved = True

    def _sync_kinematics(self):
        _ = self.data
        super()._sync_kinematics()

    def render(self, camera, width=640, height=480):
        raise RuntimeError("Batched episodes have no textures. Replay their trajectory to render it")

    def integration_state(self):
        """Coordinates and mutable model inputs of this world for reset checks."""
        if not self._pending:
            self._write_rows()
        _ = self.data
        rows = self._port.rows
        stale = rows["dirty"][FAMILIES.index("state")]
        out = {"q": rows["q" if stale else "q_out"].copy(), "qd": rows["qd" if stale else "qd_out"].copy()}
        names = {"collision": "groups", "gravity": "gravity", "lower": "lower", "upper": "upper"}
        return out | {key: rows[name].copy() for key, name in names.items()}

    def _visible(self, rows):
        hidden = list(self._hidden)
        if not hidden:
            return rows
        bodies = self.model.geom_bodyid
        return rows[~(np.isin(bodies[rows["a"]], hidden) | np.isin(bodies[rows["b"]], hidden))]

    def geom_contact_metrics(self):
        """Yield geom IDs, solver penetration (m) and force magnitude (N) per solved point."""
        _ = self.data
        if not self._solved or self._fwd_stale:
            raise RuntimeError("contact metrics require a solved Steel step")
        rows = self._port.contacts(SOLVED)
        if not (np.isfinite(rows["depth"]).all() and np.isfinite(rows["force"]).all()):
            raise FloatingPointError("non-finite Steel contact metrics")
        yield from self._visible(rows).tolist()

    def _body_pair(self, a, b):
        first, second = self._geom_bodies[a], self._geom_bodies[b]
        return (first, second) if first <= second else (second, first)

    def contact_metrics(self):
        for a, b, depth, force in self.geom_contact_metrics():
            yield self._body_pair(a, b), depth, force

    def contacts(self):
        _ = self.data
        # A probe after an explicit edit needs the new poses on the device first.
        probe = self._fwd_stale
        if probe:
            self._write_rows()
        rows = self._port.contacts(PROBE if probe else SOLVED)
        return sorted({self._body_pair(a, b) for a, b, _, _ in self._visible(rows).tolist()})


class LanePreview(SteelLane):
    """A private world for predictions, restored from the live episode or a saved branch."""

    def __init__(self, source: SteelLane):
        if source.preview_port is None:
            raise RuntimeError("this engine has no preview worlds")
        model = copy.copy(source.model)
        for b, saved in source._hidden.items():
            start = model.body_geomadr[b]
            geoms = slice(start, start + model.body_geomnum[b])
            model.geom_contype[geoms], model.geom_conaffinity[geoms] = saved[:, 0], saved[:, 1]
            model.geom_group[geoms], model.geom_rgba[geoms, 3] = saved[:, 2], saved[:, 3]
        super().__init__(model, source.preview_port, source._links, source._geoms, source._drives, take_ownership=True)

    def checkpoint(self):
        """Save this world. Later branches load it with :meth:`restore`."""
        _ = self.data
        self._port.request(SAVE)

    def restore(self, source):
        """Continue from the live lane, or from the last checkpoint if ``source`` is a copy of this one."""
        data = source.data  # Completes the steps of a live source first.
        saved = source._port is self._port
        if not saved and not source._pending:
            source._write_rows()
        for field in self.mutable_fields:
            np.copyto(getattr(self.model, field), getattr(source.model, field))
        self._hidden = source._hidden.copy()
        self._pending = 0
        mj.mj_copyData(self._data, self.model, data)
        self._write_visibility()
        self._port.rows["dirty"][FAMILIES.index("state")] = 0
        self._port.request(LOAD_SAVED if saved else LOAD_LIVE)
        self._last_ctrl.fill(np.nan)
        self._kin_stale = self._fwd_stale = True
        self._solved = False

    mutable_fields = ("geom_group", "geom_contype", "geom_conaffinity", "geom_rgba")


class _Group:
    """One batch and the lanes that wait for it."""

    def __init__(self, batch, rows):
        self.batch, self.rows = batch, rows
        self.waiting = {}  # lane -> outstanding steps
        self.ticks = 0

    def upload(self, lanes):
        """Apply edits of ``lanes``. Other worlds may still be writing their rows."""
        dirty = self.rows["dirty"]
        for k, name in enumerate(FAMILIES[:6]):
            changed = [i for i in lanes if dirty[i, k]]
            if changed:
                self.batch.host[name][changed] = self.rows[name][changed]
                self.batch.upload(name)
        state, reset = ([i for i in lanes if dirty[i, FAMILIES.index(k)]] for k in ("state", "reset"))
        if state:
            for name in ("q", "qd"):
                self.batch.host[name][state] = self.rows[name][state]
            self.batch.write_states(state)
        if reset:
            self.batch.reset_solver(reset)
        dirty[lanes] = 0

    def retire(self, lane):
        """Leave an idle world without contacts so that it cannot consume capacity or overflow."""
        host = self.batch.host
        host["groups"][lane] = 0
        host["gravity"][lane] = True
        host["qd"][lane] = 0
        self.batch.upload("groups")
        self.batch.upload("gravity")
        self.batch.write_states([lane])
        self.batch.reset_solver([lane])


class Engine:
    """Serve lane requests for one GPU. Runs in the thread that owns the CUDA context.

    A live world must not advance while its lane plans. The engine parks a copy of that
    world and restores it for the next live step. Live and preview batches therefore
    progress independently, each as soon as its own lanes wait.
    """

    def __init__(self, batch, conns, rows, *, align=20, preview=None):
        self.live = _Group(batch, rows)
        self.preview = _Group(*preview) if preview else None
        self.groups = [g for g in (self.live, self.preview) if g]
        self.saved, self.parked = (self.preview.batch.new_store() if preview else None for _ in range(2))
        self.kept = {}  # lane -> live contacts of the last step before planning
        self.batch, self.conns, self.rows, self.align = batch, conns, rows, align
        self.starting = []
        self.active = set()
        self.planning = set()  # Lanes whose preview world holds a prediction.
        self.rounds = 0
        self.lane_steps = 0
        self.preview_steps = 0

    def _reply(self, lane, data=b"", error=None):
        try:
            self.conns[lane].send_bytes(b"\1" + error.encode() if error else _OK + data)
        except (BrokenPipeError, ConnectionResetError):
            self._drop(lane)

    def _drop(self, lane):
        self.active.discard(lane)
        for group in self.groups:
            group.waiting.pop(lane, None)

    def _retire(self, lane):
        for group in self.groups:
            group.retire(lane)
        self.planning.discard(lane)
        self.kept.pop(lane, None)

    def _handle(self, lane):
        try:
            op, which, n = _REQUEST.unpack(self.conns[lane].recv_bytes())
        except (EOFError, ConnectionResetError):
            self.open.discard(lane)
            if lane in self.active:
                self._drop(lane)
                self._retire(lane)
            return
        group = self.groups[which]
        if op == STEP:
            if group is self.live and lane in self.planning:
                self._resume(lane)
            group.waiting[lane] = n
        elif op == START:
            self.starting.append(lane)
        elif op == STOP:
            # Never accept an episode before the solver confirms that it kept every row.
            error = None
            try:
                self.batch.check()
            except RuntimeError as exc:
                flags = self.batch.overflowed()
                if not flags.any():
                    raise
                error = str(exc) if flags[lane] else None
            self._drop(lane)
            self._retire(lane)
            self._reply(lane, error=error)
        elif op == SAVE:
            group.batch.copy_worlds([lane], group.batch.live_store(), self.saved)
            self._reply(lane)
        elif op in (LOAD_SAVED, LOAD_LIVE):
            if lane not in self.planning:
                self._park(lane)
            group.upload([lane])
            group.batch.reset_solver([lane])  # A branch must not inherit another branch's flags.
            source = self.saved if op == LOAD_SAVED else self.parked
            group.batch.copy_worlds([lane], source, group.batch.live_store())
            self._reply(lane)
        elif group is self.live and lane in self.planning:
            if op == PROBE:
                self._reply(lane, error="a lane cannot probe its live world while it plans")
            else:
                self._reply(lane, self.kept[lane].tobytes())
        else:
            if op == PROBE:
                group.upload([lane])
                contacts = group.batch.probe_contacts(lane)
            else:
                contacts = group.batch.solved_contacts(lane)
            self._reply(lane, contacts.tobytes())

    def _park(self, lane):
        """Set the live world aside, then idle it so that its neighbors can continue."""
        live = self.live
        live.upload([lane])
        self.kept[lane] = live.batch.solved_contacts(lane)
        live.batch.copy_worlds([lane], live.batch.live_store(), self.parked)
        live.retire(lane)
        self.planning.add(lane)

    def _resume(self, lane):
        """Return the live world exactly as it was before planning."""
        live = self.live
        live.batch.reset_solver([lane])
        live.batch.copy_worlds([lane], self.parked, live.batch.live_store())
        for name in ("groups", "gravity"):
            live.rows["dirty"][lane, FAMILIES.index(name)] = 1
        self.preview.retire(lane)
        self.planning.discard(lane)
        self.kept.pop(lane)

    def _start(self):
        """Start episodes on a shared control and judge boundary. Phases then
        coincide and fewer, longer batches cover the same physics."""
        if self.starting and (not self.active or self.live.ticks % self.align == 0):
            for lane in self.starting:
                self.active.add(lane)
                self._reply(lane)
            self.starting.clear()
            return True
        return False

    def _next(self):
        """A group to step, once none of its own lanes can make progress without it."""
        for group in self.groups:
            members = self.planning if group is self.preview else self.active - self.planning
            if members and len(group.waiting) == len(members):
                return group
        return None

    def run(self):
        self.open = set(range(len(self.conns)))
        for group in self.groups:
            for world in range(group.batch.worlds):  # Includes padding without a lane.
                group.retire(world)
        lanes = {conn: lane for lane, conn in enumerate(self.conns)}
        while self.open:
            self._start()
            ready = self._next() is not None
            busy = {lane for g in self.groups for lane in g.waiting}
            thinking = [self.conns[i] for i in self.open if i not in busy]
            # Serve lanes that are already waiting for a reply before a long batch of steps.
            messages = connection.wait(thinking, timeout=0 if ready else None) if thinking else []
            for conn in messages:
                self._handle(lanes[conn])
            # A message can move a lane between groups, so choose only now.
            group = self._next()
            if group is not None:
                self._round(group)

    def _round(self, group):
        lanes = sorted(group.waiting)
        group.upload([i for i in lanes if group.rows["dirty"][i].any()])
        n = min(group.waiting.values())
        if group is self.live and self.starting:
            n = min(n, self.align - group.ticks % self.align)
        group.batch.step(n)
        group.ticks += n
        self.rounds += 1
        if group is self.live:
            self.lane_steps += n * len(lanes)
        else:
            self.preview_steps += n * len(lanes)
        flags = group.batch.overflowed()
        done = [i for i in lanes if group.waiting[i] == n or flags[i]]
        group.rows["q_out"][done] = group.batch.q[done]
        group.rows["qd_out"][done] = group.batch.qd[done]
        for i in lanes:
            group.waiting[i] -= n
        for i in done:
            del group.waiting[i]
            self._reply(i, error="Steel dropped contacts or constraint rows in this world" if flags[i] else None)


def make_steel(model, *, take_ownership=False):
    """A batched worker needs neither Newton nor a CUDA context of its own."""
    factory = active_factory()
    if factory is None:
        from deploybench.sim.steel_backend import SteelBackend

        factory = SteelBackend
    return factory(model, take_ownership=take_ownership)
