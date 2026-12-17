"""Packing process of BoxPacking-v0 on any simulation backend (numpy only, no simulator).

The station is pull-driven: nothing moves unless the robot moves it. The process owns the task
bookkeeping and touches physics only through :class:`deploybench.sim.interface.SimBackend`, so the
same rules run on MuJoCo or a mock:

- two supplies (one per arm) of boxes laid flat on the bench, half a carton each: that is the whole batch.
  Nothing new arrives, except the boxes a human removed (see the assists), put back in their supply once it
  is empty for ``restock_s``;
- one open carton; a box counts as *packed* when it rests inside the carton, flat (thin axis
  vertical), with its long axis along the carton's (x), within the carton's layers, for ``pack_hold_s``;
  contact with the robot or loss of placement withdraws that credit (*unpacked*);
- the carton must stay full at ``capacity`` for ``finish_s`` before ``carton_complete`` and the task is
  done (:attr:`PackingProcess.done`). The carton stays where it is;
- assists (what a human would have to do): a box at rest inside the carton but not packed for
  ``rework_s`` (*rework*), a box resting on the bench or station outside supply and carton for
  ``loose_recycle_s`` (*spilled*), a box on the floor for ``drop_recycle_s`` (*dropped*). The box goes back
  to the pool.

Events follow ``docs/guide/development.md``; their times are machine time, 0 at the end of
:meth:`PackingProcess.reset`. There is no implicit reset: the caller drives the session and stops it when the task is done.
Every clock is an integer step count.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from deploybench.sim.interface import SimBackend
from deploybench.tasks._control_utils import yaw_quat
from deploybench.tasks._pool import PoolBodies, grid_slots
from deploybench.tasks.box_packing.config import SIM_DT, BoxPackingTaskConfig, supply_pitch

__all__ = ["CHECK_DT", "PackingProcess", "ProcessBindings", "Snapshot", "park_grid"]

Emit = Callable[[dict[str, Any]], None]

CHECK_DT = 0.05  # s: judging and assist checks run at the env's 20 Hz control step
SUPPLY_HIGH = 0.19  # m: a box resting on the bench below this height inside the supply footprint is "in supply"
FLOOR_BELOW = -0.15  # m: lower than this (bench top is z = 0) is the floor
LOOSE_HIGH = 0.10  # m: a box at rest below this height outside supply and carton is loose
SUPPLY_MARGIN = 0.035  # m: supply footprint margin around the outer boxes
_EPS = 1e-9


def park_grid(n: int, floor_z: float) -> tuple[tuple[float, float, float], ...]:
    """Park slots of the hidden pool: a 6-column grid on the floor behind the robot station (world origin)."""
    return grid_slots(n, floor_z, x0=-0.35, y0=-0.40, dx=0.11, dy=0.11, cols=6, dz=0.06)


def _axes(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """World directions of the body's local y (long) and z (thin) axes for wxyz quaternions (..., 4)."""
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    long_axis = np.stack([2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)], axis=-1)
    thin_axis = np.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], axis=-1)
    return long_axis, thin_axis


@dataclass(frozen=True)
class ProcessBindings:
    """What the scene builder resolves for the process: names in the compiled scene and world poses."""

    boxes: tuple[str, ...]  # free body of every pool box
    carton_body: str  # the static carton body (hidden while it is away)
    carton_pos: tuple[float, float, float]  # world position of the carton frame
    park_slots: tuple[tuple[float, float, float], ...]  # one world position per box, out of sight

    robot_bodies: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if len(self.park_slots) != len(self.boxes):
            raise ValueError(
                f"ProcessBindings.park_slots has {len(self.park_slots)} entries for {len(self.boxes)} boxes"
            )


@dataclass(frozen=True)
class Snapshot:
    """Where every box is at one instant (rows follow ``ProcessBindings.boxes``)."""

    pos: np.ndarray  # (N, 3) world
    quat: np.ndarray  # (N, 4) wxyz
    active: np.ndarray  # (N,) in play (not parked)
    at_rest: np.ndarray  # moved less than ``rest_mm`` since the previous check
    supply_side: np.ndarray  # (N,) 0 = left supply, 1 = right supply, -1 = not in a supply
    in_carton: np.ndarray  # centre inside the carton, below its rim
    placed_ok: np.ndarray  # in the carton, flat, aligned, within its layers (at rest or not)
    valid: np.ndarray  # placed_ok and at rest
    loose: np.ndarray  # at rest on the bench/station outside supply and carton
    ground: np.ndarray  # on the floor
    air: np.ndarray  # active and none of the above (held, moving, falling)
    layer: np.ndarray  # (N,) layer inside the carton by height (0 = bottom), else -1


class PackingProcess(PoolBodies):
    """Supplies, judging, end of the batch and assists of one packing station, on a :class:`SimBackend`.

    The caller applies the robot command, then calls :meth:`physics_step` once per physics step, in
    blocks of ``check_dt / backend.dt`` steps that start at reset (the env's control step).
    Native runs sample at the start of each step. Finite orders also sample the terminal boundary.
    """

    _pool_field = "boxes"

    def __init__(
        self,
        cfg: BoxPackingTaskConfig,
        backend: SimBackend,
        bindings: ProcessBindings,
        emit: Emit,
        *,
        check_dt: float = CHECK_DT,
    ) -> None:
        self.cfg, self.backend, self.bindings, self.emit = cfg, backend, bindings, emit
        self.dt = float(backend.dt)
        self._check_every = round(check_dt / self.dt)
        if self._check_every < 1 or abs(self._check_every * self.dt - check_dt) > 1e-9:
            raise ValueError(f"check_dt {check_dt} s is not a multiple of the physics step {self.dt} s")
        self._settle_steps = round(cfg.judge.settle_steps * SIM_DT / self.dt)
        self._n = len(bindings.boxes)
        self._box_index = {name: i for i, name in enumerate(bindings.boxes)}
        self._park_pos = np.asarray(bindings.park_slots, dtype=float).reshape(self._n, 3)
        self._carton = np.asarray(bindings.carton_pos, dtype=float)
        self._init_state(np.random.default_rng(0))

    # ----------------------------------------------------------------- read-only state

    @property
    def time(self) -> float:
        """Machine time since the end of reset (s); event times use this clock."""
        return round(self._steps * self.dt, 9)

    @property
    def counts(self) -> dict[str, int]:
        return dict(self._stats)

    @property
    def active(self) -> np.ndarray:
        return ~self._parked

    @property
    def carton_present(self) -> bool:
        return self._carton_present

    @property
    def done(self) -> bool:
        """True once the carton has been full for ``finish_s``: the batch is packed."""
        return self._stats["cartons"] > 0

    @property
    def awaiting_finish(self) -> bool:
        """Only the final retention interval remains."""
        return not self.done and math.isfinite(self._full_at)

    @property
    def carton_count(self) -> int:
        """Boxes currently packed in the carton."""
        return int(self._packed.sum())

    def snapshot(self) -> Snapshot:
        pos, quat = self.backend.body_poses(self.bindings.boxes)
        return self._classify(np.asarray(pos, dtype=float), np.asarray(quat, dtype=float))

    # ----------------------------------------------------------------- session

    def reset(self, rng: np.random.Generator | int) -> None:
        """Explicit reset: pool parked, carton present, both supplies full, settled, clock at 0."""
        be = self.backend
        self._init_state(np.random.default_rng(rng))
        be.set_body_visible(self.bindings.carton_body, True)
        for i in range(self._n):
            self._park(i)
        for side in (0, 1):
            self._fill_supply(side)
        if self._settle_steps > 0:
            be.step(self._settle_steps)
            pos, quat = be.body_poses(self.bindings.boxes)
            snap = self._classify(np.asarray(pos, dtype=float), np.asarray(quat, dtype=float))
            for i in np.flatnonzero(self.active & (snap.supply_side < 0)):  # anything that left its supply
                self._park(int(i))

    def physics_step(self) -> None:
        """Judge each 20 Hz boundary once, including the last action of a finite order."""
        if self._steps == 0 or (not self.cfg.order_mode and self._steps % self._check_every == 0):
            self._checks(self.snapshot(), self.time)
        self.backend.step(1)
        self._steps += 1
        if self.cfg.order_mode and self._steps % self._check_every == 0:
            self._checks(self.snapshot(), self.time)

    def finalize(self) -> list[dict[str, Any]]:
        """Events still open at the end of the session (none: every judgment is immediate)."""
        return []

    # ----------------------------------------------------------------- internals

    def _init_state(self, rng: np.random.Generator) -> None:
        self.rng = rng
        self._steps = 0
        self._parked = np.ones(self._n, dtype=bool)
        self._prev_pos: np.ndarray | None = None
        self._prev_side = np.full(self._n, -1)
        self._valid_since = np.full(self._n, np.nan)
        self._invalid_since = np.full(self._n, np.nan)
        self._loose_since = np.full(self._n, np.nan)
        self._ground_since = np.full(self._n, np.nan)
        self._packed = np.zeros(self._n, dtype=bool)
        self._supply_empty_since = [-math.inf, -math.inf]
        self._owed = [0, 0]  # boxes a human removed, per supply they came from
        self._home = np.zeros(self._n, dtype=int)
        self._carton_present = True
        self._full_at = math.inf
        self._stats = dict.fromkeys(
            ("packed", "unpacked", "cartons", "rework", "spilled", "dropped", "supplied", "picked"), 0
        )

    def _supply_half_extent(self) -> tuple[float, float]:
        """Half extent (x, y) of a supply block's footprint around its centre."""
        c = self.cfg
        return (
            c.box.length / 2 + SUPPLY_MARGIN,
            (c.supply.cols - 1) / 2 * supply_pitch(c.supply) + c.box.width / 2 + SUPPLY_MARGIN,
        )

    def _classify(self, pos: np.ndarray, quat: np.ndarray) -> Snapshot:
        c, j = self.cfg, self.cfg.judge
        act = ~self._parked
        long_axis, thin_axis = _axes(quat)
        if self._prev_pos is None:
            at_rest = np.zeros(self._n, dtype=bool)
        else:
            at_rest = np.linalg.norm(pos - self._prev_pos, axis=1) <= j.rest_mm * 1e-3
        x, y, z = pos[:, 0], pos[:, 1], pos[:, 2]
        cx, cy = self._carton[0], self._carton[1]
        floor = c.inner_floor_z
        rim = floor + c.carton.wall_h
        in_carton = (
            act
            & self._carton_present
            & (np.abs(x - cx) < c.carton.inner_x / 2)
            & (np.abs(y - cy) < c.carton.inner_y / 2)
            & (z > floor - 0.01)
            & (z < rim)
        )
        flat = np.abs(thin_axis[:, 2]) >= math.cos(math.radians(j.flat_tol_deg))
        horiz = np.linalg.norm(long_axis[:, :2], axis=1)
        aligned = (horiz > 1e-9) & (np.abs(long_axis[:, 0]) >= horiz * math.cos(math.radians(j.yaw_tol_deg)))
        low_enough = z < floor + c.box.thickness * c.carton.layers
        placed_ok = in_carton & flat & aligned & low_enough
        valid = placed_ok & at_rest
        level = np.clip((z - floor) // c.box.thickness, 0, c.carton.layers - 1).astype(int)
        layer = np.where(in_carton, level, -1)
        side = np.full(self._n, -1)
        hx, hy = self._supply_half_extent()
        for s in (0, 1):
            sy = c.layout.carton_y + (1.0 if s == 0 else -1.0) * c.layout.supply_y
            inside = (
                act & (np.abs(x - c.layout.carton_x) < hx) & (np.abs(y - sy) < hy) & (z < SUPPLY_HIGH) & (z > -0.02)
            )
            side[inside & (side < 0)] = s
        ground = act & (z < FLOOR_BELOW)
        loose = act & at_rest & ~in_carton & (side < 0) & ~ground & (z > -0.02) & (z < LOOSE_HIGH)
        air = act & ~in_carton & (side < 0) & ~ground & ~loose
        return Snapshot(pos, quat, act, at_rest, side, in_carton, placed_ok, valid, loose, ground, air, layer)

    def _checks(self, snap: Snapshot, t: float) -> None:
        j = self.cfg.judge
        # A held box cannot earn credit or be taken out of a gripper by a simulated assist.
        # Check previously accepted boxes too, including the final retention interval.
        touched = set()
        if self.bindings.robot_bodies and np.any(snap.in_carton | snap.loose | snap.ground):
            for a, b in self.backend.contacts():
                for box, other in ((a, b), (b, a)):
                    if other in self.bindings.robot_bodies and box in self._box_index:
                        touched.add(self._box_index[box])
        for i in np.flatnonzero(self.active):
            self._judge_box(int(i), snap, t, j, i in touched)
        self._prev_pos = snap.pos.copy()
        # a supply leaves "full" when its boxes are picked: log the pick when a box first leaves it
        for i in np.flatnonzero(self.active & (snap.supply_side < 0) & (self._prev_side >= 0)):
            self._stats["picked"] += 1
            self.emit({"type": "picked", "t": t, "art": int(i), "side": int(self._prev_side[i])})
        self._prev_side = np.where(self.active, snap.supply_side, -1)
        self._carton_full(t, snap)
        self._restock(snap, t)

    def _judge_box(self, i: int, snap: Snapshot, t: float, j, touched: bool) -> None:
        # assists first: they remove the box
        for flag, since, delay, kind in (
            (snap.loose[i], self._loose_since, j.loose_recycle_s, "spilled"),
            (snap.ground[i], self._ground_since, j.drop_recycle_s, "dropped"),
            (
                snap.in_carton[i] and snap.at_rest[i] and not snap.placed_ok[i],
                self._invalid_since,
                j.rework_s,
                "rework",
            ),
        ):
            if touched or not flag:
                since[i] = np.nan
            elif np.isnan(since[i]):
                since[i] = t
            elif t - since[i] >= delay - _EPS:
                self._stats[kind] += 1
                self.emit({"type": kind, "t": t, "art": i})
                self._owed[self._home[i]] += 1
                self._park(i)
                return
        if snap.valid[i] and not touched:
            if np.isnan(self._valid_since[i]):
                self._valid_since[i] = t
            if not self._packed[i] and t - self._valid_since[i] >= j.pack_hold_s - _EPS:
                self._packed[i] = True
                self._stats["packed"] += 1
                half = 0 if snap.pos[i, 1] >= self._carton[1] else 1
                self.emit({"type": "packed", "t": t, "art": i, "layer": int(snap.layer[i]), "half": half})
        else:
            self._valid_since[i] = np.nan
        if self._packed[i] and (touched or not snap.placed_ok[i]):
            self._packed[i] = False
            self._stats["unpacked"] += 1
            self.emit({"type": "unpacked", "t": t, "art": i})

    def _carton_full(self, t: float, snap: Snapshot) -> None:
        if self.done:
            return
        # Stacking another box can shift a lower one without unpacking it.
        # A full carton must nevertheless be at rest for the entire finish window.
        if self.carton_count < self.cfg.carton.capacity or not snap.valid[self._packed].all():
            self._full_at = math.inf
            return
        self._full_at = min(self._full_at, t)
        if t - self._full_at >= self.cfg.carton.finish_s - _EPS:
            self._stats["cartons"] += 1
            self.emit({"type": "carton_complete", "t": t, "n": self.carton_count, "duration_s": round(t, 9)})

    def _restock(self, snap: Snapshot, t: float) -> None:
        c = self.cfg
        for side in (0, 1):
            if self._owed[side] == 0 or int((snap.supply_side == side).sum()) > 0:
                self._supply_empty_since[side] = -math.inf
                continue
            if self._supply_empty_since[side] == -math.inf:
                self._supply_empty_since[side] = t
            if t - self._supply_empty_since[side] < c.supply.restock_s - _EPS:
                continue
            if int(self._parked.sum()) < self._owed[side]:
                continue
            sy = c.layout.carton_y + (1.0 if side == 0 else -1.0) * c.layout.supply_y
            others = snap.pos[snap.active]
            near = (np.abs(others[:, 0] - c.layout.carton_x) < c.supply.clearance_m) & (
                np.abs(others[:, 1] - sy) < c.supply.clearance_m
            )
            if len(others) and np.any(near & (others[:, 2] < 0.30) & (others[:, 2] > -0.02)):
                continue  # a box is over the supply (held, or stranded in the way): retry at the next check
            n = self._fill_supply(side, self._owed[side])
            self._owed[side] = 0
            self._supply_empty_since[side] = -math.inf
            self._stats["supplied"] += n
            self.emit({"type": "supplied", "t": t, "side": side, "n": n})

    def _fill_supply(self, side: int, count: int | None = None) -> int:
        """Place ``count`` boxes (default: a full block), bottom layer first; returns how many were placed."""
        c, s = self.cfg, self.cfg.supply
        parked = list(np.flatnonzero(self._parked))
        n = 0
        for layer in range(s.layers):
            for col in range(s.cols):
                if not parked or n == count:
                    return n
                x, y, z = c.supply_slot(side, col, layer)
                dx, dy = self.rng.uniform(-s.jitter_xy, s.jitter_xy, 2)
                yaw = -math.pi / 2 + math.radians(
                    self.rng.uniform(-s.jitter_yaw_deg, s.jitter_yaw_deg)
                )  # length along +x, tray end towards the operator
                i = int(parked.pop(0))
                self._home[i] = side
                self._place(i, np.array([x + dx, y + dy, z + 0.0005 + 0.001 * layer]), yaw_quat(yaw))
                n += 1
        return n

    def _reset_body(self, i: int, parked: bool) -> None:
        if parked:
            self._packed[i] = False
        for since in (self._valid_since, self._invalid_since, self._loose_since, self._ground_since):
            since[i] = np.nan
        self._prev_side[i] = -1
