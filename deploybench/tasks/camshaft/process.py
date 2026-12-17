"""Line process of CamshaftTending-v0 on any simulation backend (numpy only, no simulator).

The robot takes camshafts out of two racks, where they stand on end, and lays them across the
pockets of a moving slat conveyor. The conveyor sets the pace and never waits: its slats move
continuously, one pitch every ``line.period_s``, and every slat that leaves the robot's reach
without a camshaft is lost capacity. :class:`TendingProcess` owns the clock and the bookkeeping and
touches physics only through :class:`deploybench.sim.interface.SimBackend`:

- chain drive: every slat has a slide position ``q`` (distance travelled from the upstream end); its
  servo target is set before every physics step. A slat that reaches the downstream end (``q = loop``)
  wraps to ``q = 0`` under the upstream cover and comes back empty: what it still carries is taken off
  by the next station (off-scene);
- judging: when a slat crosses the judging line (``line.judge_x``, after the robot's reach) its pocket
  is judged ``loaded`` (exactly one camshaft seated: centred within the ``seat`` tolerances, axis across
  the line, collar end towards the robot, released), ``misseated`` (a camshaft on it that is not seated
  so; someone has to put it right before the next station: an assist) or ``missed`` (empty);
- supply: at reset every socket of both racks holds a standing camshaft; a part that leaves its
  socket is ``picked``. A rack holding fewer than ``supply.refill_below`` standing parts is low: its
  empty sockets are refilled ``supply.restock_s`` after it went low, as soon as no robot body is within
  ``supply.clearance_m`` of its footprint and no stray part lies in it (the stock is replenished
  off-scene, like the supplies of the other tasks);
- assists at the 20 Hz control cadence (``check_dt``): a part resting loose (not on the line, not
  standing in a socket, not held, not on the floor) for ``loose_recycle_s`` is cleared as ``spilled``;
  one on the floor for ``drop_recycle_s`` as ``dropped``, as a human would have to.

Events follow ``docs/guide/development.md``; their times are line time, 0 at the end of
:meth:`TendingProcess.reset`. There is no termination and no implicit reset. Every clock is an
integer step count.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from deploybench.models.objects.camshaft import JOURNAL_PITCH, LOBE_COLLISION_R, CamshaftShape
from deploybench.sim.interface import SimBackend
from deploybench.tasks._control_utils import axis_angle_quat, mat_to_quat, quat_matrix, quat_mul
from deploybench.tasks._pool import PoolBodies, grid_slots
from deploybench.tasks.camshaft.config import SIM_DT, CamshaftTaskConfig

__all__ = ["CHECK_DT", "ProcessBindings", "Snapshot", "TendingProcess", "park_grid", "shape_bindings"]

Emit = Callable[[dict[str, Any]], None]

CHECK_DT = 0.05
SPAWN_GAP = 0.0005  # m: a standing part is spawned this far above its socket floor
FLOOR_BAND = 0.30  # m: below the floor plus this the part is "on the floor"
LINE_BAND = (-0.01, 0.065)  # m: a part's axis this far above the slat tops (lo, hi) is on the line
LEAN_JITTER_DEG = 0.5
COMB_CLEARANCE_DEG = 0.1  # release just in front of the rack supports
_EPS = 1e-9


def park_grid(n: int, floor_z: float) -> tuple[tuple[float, float, float], ...]:
    """Park slots of the hidden pool: a grid on the floor behind the robot station."""
    return grid_slots(n, floor_z, x0=-0.60, y0=-0.70, dx=0.25, dy=0.20, cols=4, dz=0.05)


def _axis_x(q: np.ndarray) -> np.ndarray:
    """World direction of the body x axis (the part axis, towards the collar) for wxyz quaternions, shape (..., 3)."""
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)], axis=-1)


def _rz(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


# --------------------------------------------------------------------------- bindings


@dataclass(frozen=True)
class ProcessBindings:
    """What the scene builder resolves for the process: names in the compiled scene and world poses."""

    carrier_joints: tuple[str, ...]  # slide joint of each slat (positive q = downstream)
    parts: tuple[str, ...]  # free bodies of the pool (origin: middle journal, axis +x towards the collar)
    journal_r: tuple[float, ...]  # per part, m
    end_pos: tuple[float, ...]  # per part: body origin to the collar end face along +x (m)
    end_neg: tuple[float, ...]  # per part: body origin to the other end face along -x (m)
    conveyor_pos: tuple[float, float, float]  # world position of the conveyor frame origin
    conveyor_yaw: float  # rad: turn of the conveyor frame about world z
    rack_pos: tuple[tuple[float, float, float], ...]  # world floor position of each rack frame
    rack_yaw: tuple[float, ...]
    park_slots: tuple[tuple[float, float, float], ...]  # one world position per part, out of sight
    carrier_bodies: tuple[str, ...] = ()
    robot_bodies: tuple[str, ...] = ()
    station_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)  # the robot side of the line

    def __post_init__(self) -> None:
        n = len(self.parts)
        if n and len(self.carrier_bodies) != len(self.carrier_joints):
            raise ValueError("supply one carrier body per slat to verify support")
        for name in ("journal_r", "end_pos", "end_neg", "park_slots"):
            if len(getattr(self, name)) != n:
                raise ValueError(f"ProcessBindings.{name} has {len(getattr(self, name))} entries for {n} parts")


@dataclass(frozen=True)
class Snapshot:
    """Where every part is at one instant (rows follow ``ProcessBindings.parts``)."""

    pos: np.ndarray  # (N, 3) world, body origin = middle journal
    quat: np.ndarray  # (N, 4) wxyz
    local: np.ndarray  # (N, 3) conveyor-frame position (x' upstream, y' along the pocket, z world)
    on_line: np.ndarray  # (N,) resting on the slats, inside the trough (not held)
    slat_of: np.ndarray  # (N,) slat the part lies on (-1: not on the line)
    seated: np.ndarray  # (N,) on the line and seated in its slat's pocket as the judging requires
    socket_of: np.ndarray  # (N, 2) rack and socket the part stands in, -1 if none
    ground: np.ndarray  # (N,) on the floor
    held: np.ndarray  # (N,) touched by the robot
    loose: np.ndarray  # (N,) somewhere it should not be (not on the line, standing, held or on the floor)
    active: np.ndarray  # (N,) in play


# --------------------------------------------------------------------------- process


class TendingProcess(PoolBodies):
    """Chain drive, supply racks, judging and assists of one camshaft line, on a :class:`SimBackend`."""

    _pool_field = "parts"

    def __init__(
        self,
        cfg: CamshaftTaskConfig,
        backend: SimBackend,
        bindings: ProcessBindings,
        emit: Emit,
        *,
        check_dt: float = CHECK_DT,
        journal_support: Callable[[int, int], bool] | None = None,
    ) -> None:
        self.cfg, self.backend, self.bindings, self.emit = cfg, backend, bindings, emit
        if cfg.require_end_journals and journal_support is None:
            raise ValueError("the closed order requires end-journal contact evidence")
        self._journal_support = journal_support
        self.dt = float(backend.dt)
        self._check_every = round(check_dt / self.dt)
        if self._check_every < 1 or abs(self._check_every * self.dt - check_dt) > 1e-9:
            raise ValueError(f"check_dt {check_dt} s is not a multiple of the physics step {self.dt} s")
        self._settle_steps = round(cfg.line.settle_steps * SIM_DT / self.dt)
        c = cfg.conveyor
        self._n = len(bindings.parts)
        self._nc = len(bindings.carrier_joints)
        if self._nc != c.n_carriers:
            raise ValueError("carrier joints do not match the conveyor geometry")
        self._loop, self._pitch, self._v = c.loop, c.pitch, cfg.speed
        self._slat_offsets = np.arange(self._nc) * self._pitch
        self._part_ids = np.arange(self._n)
        self._origin = np.asarray(bindings.conveyor_pos, dtype=float)
        self._crot = _rz(bindings.conveyor_yaw)
        self._pocket_dir = self._crot[:, 1].copy()  # world direction of the pocket axis (conveyor y')
        to_robot = np.asarray(bindings.station_pos, dtype=float)[:2] - self._origin[:2]
        self._robot_dir = self._pocket_dir * (1.0 if float(to_robot @ self._pocket_dir[:2]) > 0 else -1.0)
        self._park_pos = np.asarray(bindings.park_slots, dtype=float).reshape(self._n, 3)
        self._journal_r = np.asarray(bindings.journal_r, dtype=float)
        self._end_pos = np.asarray(bindings.end_pos, dtype=float)
        self._end_neg = np.asarray(bindings.end_neg, dtype=float)
        # per rack: +1 the collar stands at the bottom (body +x down), -1 at the top
        self._down = np.array([-1.0 if up else 1.0 for up in cfg.supply.collar_up])
        self._robot = set(bindings.robot_bodies)
        self._rack_pos = np.asarray(bindings.rack_pos, dtype=float).reshape(-1, 3)
        self._rack_rot = [_rz(y) for y in bindings.rack_yaw]
        rk = cfg.rack
        self._nr, self._ns = len(self._rack_pos), rk.n_slots
        # world foot point and up direction of every socket
        self._foot = np.array(
            [
                [pos + rot @ rk.foot(k) for k in range(self._ns)]
                for pos, rot in zip(self._rack_pos, self._rack_rot, strict=True)
            ]
        )
        self._up = np.array([rot @ rk.up for rot in self._rack_rot])
        self._row = np.array([rot[:, 0] for rot in self._rack_rot])  # world direction of each rack's row
        self._init_state(np.random.default_rng(0))

    # ----------------------------------------------------------------- geometry

    @property
    def slat_world_z(self) -> float:
        return float(self._origin[2] + self.cfg.conveyor.slat_top)

    @property
    def pocket_dir(self) -> np.ndarray:
        """World direction of the pocket axis (across the line)."""
        return self._pocket_dir.copy()

    @property
    def robot_dir(self) -> np.ndarray:
        """World direction along the pocket axis towards the robot: where a seated part's collar must point."""
        return self._robot_dir.copy()

    @property
    def line_dir(self) -> np.ndarray:
        """World direction in which the slats travel."""
        return -self._crot[:, 0]

    def seat_z(self, part: int | np.ndarray) -> np.ndarray:
        """World z of a part's axis when seated in a slat's pockets."""
        c = self.cfg.conveyor
        return self.slat_world_z + c.groove_above_slat + np.sqrt(2.0) * self._journal_r[part]

    def socket_foot(self, rack: int, socket: int) -> np.ndarray:
        """World centre of the lower end face of a part standing in a socket."""
        return self._foot[rack, socket].copy()

    def rack_up(self, rack: int) -> np.ndarray:
        """World direction from the foot of a standing part to its upper end (the rack's lean)."""
        return self._up[rack].copy()

    def rack_row(self, rack: int) -> np.ndarray:
        """World direction along a rack's row of sockets."""
        return self._row[rack].copy()

    def rack_down_sign(self, rack: int) -> float:
        """+1 if parts of this rack stand collar down (body +x points down), -1 if collar up."""
        return float(self._down[rack])

    def foot_dist(self, part: int, rack: int) -> float:
        """Body origin of a part to its lower end face when it stands in ``rack`` (m)."""
        return float(self._end_pos[part] if self._down[rack] > 0 else self._end_neg[part])

    def _travel(self, t: float) -> np.ndarray:
        """Unwrapped travel of every slat at time t; the nanometre keeps exact multiples of the loop on one side."""
        return self._slat_offsets + self._v * max(t, 0.0) + 1e-9

    def carrier_q(self, t: float | None = None) -> np.ndarray:
        """Slide position of every slat at line time t (m, wrapped into [0, loop))."""
        t = self.time if t is None else t
        return self._travel(t) % self._loop

    def to_local(self, p_world: np.ndarray) -> np.ndarray:
        """World points (..., 3) to the conveyor frame (x' upstream, y' along the pocket, z world)."""
        out = (np.asarray(p_world, dtype=float) - self._origin) @ self._crot
        out[..., 2] = np.asarray(p_world, dtype=float)[..., 2]
        return out

    def carrier_xy(self, t: float | None = None) -> np.ndarray:
        """(n, 2) world positions of the slat centres (the middle of their pockets)."""
        xl = self._loop - self._pitch / 2 - self.carrier_q(t)
        return self._origin[:2] + np.stack([xl, np.zeros_like(xl)], axis=1) @ self._crot[:2, :2].T

    @property
    def judge_xy(self) -> np.ndarray:
        """World (x, y) where the judging line crosses the middle of the pockets."""
        return self._origin[:2] + self._crot[:2, 0] * self.cfg.line.judge_x

    def carrier_velocity(self) -> np.ndarray:
        """World velocity of every slat (m/s), the same for all."""
        return self.line_dir * self._v

    # ----------------------------------------------------------------- read-only state

    @property
    def time(self) -> float:
        return round(self._steps * self.dt, 9)

    @property
    def counts(self) -> dict[str, int]:
        return dict(self._stats)

    @property
    def pending(self) -> np.ndarray:
        """Uncredited units still in play, excluding accepted units in transit."""
        return self.active & ~self._credited

    @property
    def active(self) -> np.ndarray:
        return ~self._parked

    @property
    def judged(self) -> int:
        """Slat judgements so far."""
        return int(self._stats["loaded"] + self._stats["missed"] + self._stats["misseated"])

    @property
    def rack_stock(self) -> np.ndarray:
        """(n_racks, n_sockets) part index standing in each socket, -1 if empty (as of the last check)."""
        return self._stock.copy()

    @property
    def time_to_next_judgement(self) -> float:
        """Time until the next slat crosses the judging line (s)."""
        ahead = (self.cfg.judge_q - (self._slat_offsets + self._v * self.time)) % self._loop
        return float(ahead.min() / self._v)

    def slat_parts(self, snap: Snapshot | None = None) -> np.ndarray:
        """(n_carriers,) a part index lying on each slat (the lowest one if several), -1 if none."""
        snap = snap or self.snapshot()
        out = np.full(self._nc, -1, dtype=int)
        for i in np.flatnonzero(snap.on_line)[::-1]:
            out[snap.slat_of[i]] = i
        return out

    def snapshot(self) -> Snapshot:
        pos, quat = self.backend.body_poses(self.bindings.parts)
        return self._classify(np.asarray(pos, dtype=float), np.asarray(quat, dtype=float))

    # ----------------------------------------------------------------- session

    def reset(self, rng: np.random.Generator | int) -> None:
        """Explicit reset: every rack socket stocked and settled, all slats empty, clock at 0."""
        be = self.backend
        self._init_state(np.random.default_rng(rng))
        for i in range(self._n):
            self._park(i)
        q0 = self.carrier_q(0.0)
        for k, joint in enumerate(self.bindings.carrier_joints):
            be.set_joint_state(joint, float(q0[k]), 0.0)
            be.drive_joint(joint, float(q0[k]), 0.0)
        order = list(self.rng.permutation(self._n))
        for r in range(self._nr):
            for s in range(self._ns):
                self._stand(int(order.pop()), r, s)
        if self._settle_steps > 0:
            be.step(self._settle_steps)
        snap = self.snapshot()
        for i in np.flatnonzero(snap.active & (snap.socket_of[:, 0] < 0)):  # a part that did not settle in its socket
            self._park(int(i))
        self._update_stock(snap, 0.0, emit=False)
        for k, joint in enumerate(self.bindings.carrier_joints):
            be.set_joint_state(joint, float(q0[k]), self._v)
            be.drive_joint(joint, float(q0[k]), self._v)

    def physics_step(self) -> None:
        """Advance one physics step: wraps, judging, periodic checks, chain drive, physics."""
        t = self.time
        check = self._steps % self._check_every == 0
        travel = self._travel(t)
        wraps = np.floor(travel / self._loop).astype(int)
        crosses = np.floor((travel - self.cfg.judge_q) / self._loop).astype(int) + 1
        due_judge = (crosses > self._cross_seen).nonzero()[0]
        due_wrap = (wraps > self._wrap_seen).nonzero()[0]
        if check or len(due_judge) or len(due_wrap):
            snap = self.snapshot()
            for k in due_judge:
                self._judge(snap, int(k), t)
            self._cross_seen[due_judge] = crosses[due_judge]
            for k in due_wrap:
                self._wrap(snap, int(k), t)
            self._wrap_seen[due_wrap] = wraps[due_wrap]
            if check:
                self._assists(snap, t)
                self._update_stock(snap, t)
                self._refill(snap, t)
        q = travel % self._loop
        for joint, target in zip(self.bindings.carrier_joints, q.tolist(), strict=True):
            self.backend.drive_joint(joint, target, self._v)
        self.backend.step(1)
        self._steps += 1

    # ----------------------------------------------------------------- internals

    def _init_state(self, rng: np.random.Generator) -> None:
        self.rng = rng
        self._steps = 0
        self._parked = np.ones(self._n, dtype=bool)
        self._credited = np.zeros(self._n, dtype=bool)
        self._source_rack = np.full(self._n, -1)
        self.loaded_by_rack = [0] * self._nr
        self._cross_seen = np.floor((self._travel(0.0) - self.cfg.judge_q) / self._loop).astype(int) + 1
        self._wrap_seen = np.zeros(self._nc, dtype=int)
        self._loose_since = np.full(self._n, np.nan)
        self._ground_since = np.full(self._n, np.nan)
        self._stock = np.full((self._nr, self._ns), -1, dtype=int)
        self._low_since = [math.nan] * self._nr
        self._stats = dict.fromkeys(
            ("loaded", "missed", "misseated", "picked", "refills", "supplied", "spilled", "dropped", "delivered"), 0
        )

    def _stand(self, i: int, r: int, s: int) -> None:
        """Place part ``i`` standing in socket ``s`` of rack ``r``, leaning back with the rack, collar down or up."""
        # The socket's nominal axis is tangent to the rear rods. Preserve the
        # full degree of lean variation on the free side of that tangent.
        lean = math.radians(COMB_CLEARANCE_DEG + self.rng.uniform(0.0, 2.0) * LEAN_JITTER_DEG)
        up = self._up[r]
        row = self._row[r]
        up = quat_matrix(axis_angle_quat(row, lean)) @ up  # lean jitter about the row
        x_b = -up * self._down[r]  # body +x points to the collar
        y_b = np.cross(up, np.cross(row, up))  # the row direction, made perpendicular to the axis
        y_b /= np.linalg.norm(y_b)
        quat = mat_to_quat(np.stack([x_b, y_b, np.cross(x_b, y_b)], axis=1))
        quat = quat_mul(axis_angle_quat(x_b, self.rng.uniform(0.0, 2.0 * math.pi)), quat)  # cam phasing
        pos = self._foot[r, s] + self.foot_dist(i, r) * up + np.array([0.0, 0.0, SPAWN_GAP])
        self._place(i, pos, quat)
        self._stock[r, s] = i
        self._source_rack[i] = r
        self._stats["supplied"] += 1

    def _classify(self, pos: np.ndarray, quat: np.ndarray) -> Snapshot:
        act = ~self._parked
        c, st, sp = self.cfg.conveyor, self.cfg.seat, self.cfg.supply
        local = self.to_local(pos)
        axis = _axis_x(quat)  # towards the collar
        held = np.zeros(self._n, dtype=bool)
        if self._robot:
            touching = {
                a if b in self._robot else b
                for a, b in self.backend.contacts()
                if (a in self._robot) != (b in self._robot)
            }
            names = self.bindings.parts
            held = np.array([names[i] in touching for i in range(self._n)]) & act
        # on the line: inside the trough over the open chain, at slat height, released
        dz = pos[:, 2] - self.slat_world_z
        on_line = (
            act
            & ~held
            & (local[:, 0] > -self._pitch)
            & (local[:, 0] < self._loop)
            & (np.abs(local[:, 1]) < c.slat_len / 2 + 0.02)
            & (dz > LINE_BAND[0])
            & (dz < LINE_BAND[1])
        )
        slat_x = self._loop - self._pitch / 2 - self.carrier_q()  # conveyor-frame x' of every slat centre
        gap = local[:, 0][:, None] - slat_x[None, :]
        nearest = np.argmin(np.abs(gap), axis=1)
        slat_of = np.where(on_line, nearest, -1)
        off_line = np.abs(gap[self._part_ids, nearest])
        aligned = (axis @ self._robot_dir) >= math.cos(math.radians(st.tol_deg))
        if not st.collar_to_robot:
            aligned = np.abs(axis @ self._robot_dir) >= math.cos(math.radians(st.tol_deg))
        seated = (
            on_line
            & (off_line <= st.tol_line)
            & (np.abs(local[:, 1]) <= st.tol_axis)
            & (np.abs(pos[:, 2] - self.seat_z(self._part_ids)) <= st.tol_z)
            & aligned
        )
        # standing in a rack socket: its lower end at the socket's foot, the axis along the rack's lean
        socket_of = np.full((self._n, 2), -1, dtype=int)
        cos_tol = math.cos(math.radians(sp.stand_tol_deg))
        for r in range(self._nr):
            down = self._down[r]
            lower = pos + down * axis * (self._end_pos if down > 0 else self._end_neg)[:, None]
            upright = (-down * axis @ self._up[r]) >= cos_tol
            d = np.linalg.norm(lower[:, None, :] - self._foot[r][None], axis=2)  # (N, sockets)
            best = np.argmin(d, axis=1)
            hit = act & upright & (d[self._part_ids, best] <= sp.stand_tol)
            socket_of[hit, 0] = r
            socket_of[hit, 1] = best[hit]
        floor = self.cfg.floor_z
        ground = act & (pos[:, 2] < floor + FLOOR_BAND)
        standing = socket_of[:, 0] >= 0
        loose = act & ~on_line & ~standing & ~ground & ~held
        return Snapshot(pos, quat, local, on_line, slat_of, seated, socket_of, ground, held, loose, act)

    def _judge(self, snap: Snapshot, k: int, t: float) -> None:
        """Judge slat ``k`` at the judging line: loaded, misseated or missed."""
        on = np.flatnonzero(snap.on_line & (snap.slat_of == k))
        if len(on) == 0:
            result, part = "missed", -1
        else:
            part = int(on[0])
            result = "misseated"
            if len(on) == 1 and snap.seated[part] and not self._credited[part]:
                # A shaft in free fall can momentarily pass every pose tolerance.
                # Require actual support by this carrier, once per stocked part.
                carrier = self.bindings.carrier_bodies[k]
                name = self.bindings.parts[part]
                contacts = self.backend.contacts()
                supported = (carrier, name) in contacts or (name, carrier) in contacts
                rack = int(self._source_rack[part])
                if supported and (self._journal_support is None or (rack >= 0 and self._journal_support(part, k))):
                    result = "loaded"
                    if rack >= 0:
                        self.loaded_by_rack[rack] += 1
                    self._credited[part] = True
        self._stats[result] += 1
        period = self.cfg.line.period_s
        event = {"type": "slot", "t": t, "carrier": k, "n": len(on), "result": result, "part": part, "period_s": period}
        if self.cfg.require_end_journals and part >= 0:
            event["rack"] = int(self._source_rack[part])
        self.emit(event)

    def _wrap(self, snap: Snapshot, k: int, t: float) -> None:
        """Slat ``k`` reached the downstream end: the next station takes what it carries; it returns empty.

        The slat's position has already wrapped to the upstream end at this time, so what it carries is found by
        position: anything on the line past the end of the chain (x' < 0; the next slat sits at x' = pitch / 2).
        """
        for i in np.flatnonzero(snap.on_line & (snap.local[:, 0] < 0.0)):
            self._park(int(i))
            self._stats["delivered"] += 1
        q_new = float(self.carrier_q(t)[k])
        self.backend.set_joint_state(self.bindings.carrier_joints[k], q_new, self._v)

    def _update_stock(self, snap: Snapshot, t: float, emit: bool = True) -> None:
        """Sockets whose part left them are empty (``picked``); a part standing in a socket is its stock."""
        for r in range(self._nr):
            for s in range(self._ns):
                i = self._stock[r, s]
                if i >= 0 and not (snap.socket_of[i, 0] == r and snap.socket_of[i, 1] == s):
                    self._stock[r, s] = -1
                    if emit and not self._parked[i]:
                        self._stats["picked"] += 1
                        self.emit({"type": "picked", "t": t, "part": int(i), "rack": r, "slot": s})
            for i in np.flatnonzero(snap.socket_of[:, 0] == r):
                s = int(snap.socket_of[i, 1])
                if self._stock[r, s] < 0 and i not in self._stock[r]:
                    self._stock[r, s] = int(i)  # a part set back into a free socket is stock again
            if (self._stock[r] >= 0).sum() < self.cfg.supply.refill_below:
                if math.isnan(self._low_since[r]):
                    self._low_since[r] = t
            else:
                self._low_since[r] = math.nan

    def _rack_clear(self, snap: Snapshot, r: int) -> bool:
        """No robot body near the rack's footprint and no stray part in it (the refill waits for both)."""
        rk, margin = self.cfg.rack, self.cfg.supply.clearance_m
        half = np.array([rk.length / 2, rk.depth / 2])

        def inside(points: np.ndarray, pad: float) -> np.ndarray:
            loc = (np.asarray(points)[:, :2] - self._rack_pos[r][:2]) @ self._rack_rot[r][:2, :2]
            return np.all(np.abs(loc) <= half + pad, axis=1)

        if self.bindings.robot_bodies:
            robot_pos, _ = self.backend.body_poses(self.bindings.robot_bodies)
            if inside(np.asarray(robot_pos, dtype=float), margin).any():
                return False
        stray = snap.active & (snap.socket_of[:, 0] < 0)
        if not stray.any():
            return True
        # A fallen shaft can bridge the rack edge with its centre outside.
        # Conservatively intersect its full bounds with the rack footprint.
        rot = self._rack_rot[r][:2, :2]
        centre = (snap.pos[stray, :2] - self._rack_pos[r][:2]) @ rot
        axis = _axis_x(snap.quat[stray])[:, :2] @ rot
        a = centre - self._end_neg[stray, None] * axis
        b = centre + self._end_pos[stray, None] * axis
        extent = half + LOBE_COLLISION_R
        overlaps = (np.minimum(a, b) <= extent) & (np.maximum(a, b) >= -extent)
        return not overlaps.all(axis=1).any()

    def _refill(self, snap: Snapshot, t: float) -> None:
        sp = self.cfg.supply
        for r in range(self._nr):
            if math.isnan(self._low_since[r]) or t - self._low_since[r] < sp.restock_s - _EPS:
                continue
            empty = [s for s in range(self._ns) if self._stock[r, s] < 0]
            free = list(np.flatnonzero(self._parked))
            if not empty or len(free) < len(empty) or not self._rack_clear(snap, r):
                continue
            picks = self.rng.choice(free, size=len(empty), replace=False)
            for s, i in zip(empty, picks, strict=True):
                self._stand(int(i), r, s)
            self._low_since[r] = math.nan
            self._stats["refills"] += 1
            self.emit({"type": "refill", "t": t, "rack": r, "n": len(empty)})

    def _assists(self, snap: Snapshot, t: float) -> None:
        ln = self.cfg.line
        for i in range(self._n):
            if self._parked[i]:
                continue
            for flag, since, delay, kind in (
                (snap.loose[i], self._loose_since, ln.loose_recycle_s, "spilled"),
                (snap.ground[i], self._ground_since, ln.drop_recycle_s, "dropped"),
            ):
                if not flag:
                    since[i] = np.nan
                elif np.isnan(since[i]):
                    since[i] = t
                elif t - since[i] >= delay - _EPS:
                    self._stats[kind] += 1
                    self.emit({"type": kind, "t": t, "part": i})
                    self._park(i)
                    break

    def _reset_body(self, i: int, parked: bool) -> None:
        self._credited[i] = False
        self._loose_since[i] = np.nan
        self._ground_since[i] = np.nan
        if parked:
            self._stock[self._stock == i] = -1


def shape_bindings(shapes: Sequence[CamshaftShape]) -> dict[str, tuple[float, ...]]:
    """Per-part values for :class:`ProcessBindings` from the sampled shapes."""
    return {
        "journal_r": tuple(float(s.journal_r) for s in shapes),
        "end_pos": tuple(float(2 * JOURNAL_PITCH + s.tail_pos) for s in shapes),
        "end_neg": tuple(float(2 * JOURNAL_PITCH + s.tail_neg) for s in shapes),
    }
