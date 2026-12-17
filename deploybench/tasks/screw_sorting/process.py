"""Sorting process of ScrewSorting-v0 on any simulation backend (numpy only, no simulator).

At reset a box holds a closed batch of loose screws (``batch_per_type`` of each of three types) and
the bin, one compartment per type, is empty. The robot takes parts out of the box and puts each into
the compartment of its type. :class:`SortingProcess` owns the batch and the bookkeeping and touches
physics only through :class:`deploybench.sim.interface.SimBackend`:

- batch: put into the box at reset without overlap; nothing is added afterwards;
- picks: a part that leaves the box is logged (``picked``);
- judging: a part that lies still in a compartment, not touched by the robot, for ``rest_s`` is
  judged ``correct`` (its compartment holds its type) or ``wrong``. If it leaves, is lifted or is touched
  by the robot again, the judgement is withdrawn (``removed``);
- assists (what the operator would have to clear): a part at rest outside box and compartments and
  not touched by the robot for ``loose_s`` (on the bench, on a wall), or fallen off the bench, is
  ``dropped`` and taken out of the batch;
- end: once every part of the batch is judged or dropped, ``batch_done`` is logged, once.

All checks run at the env's 20 Hz control cadence (``check_dt``). Finite orders include the terminal
boundary and let the robot correct misplacements after sorting the last screw.
Events follow ``docs/guide/development.md``; their times are machine time, 0 at the end of
:meth:`SortingProcess.reset`. There is no implicit reset: the caller drives the session. Every clock
is an integer step count; all randomness comes from the reset's generator, so the same seed and
actions give the same events.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from deploybench.sim.interface import SimBackend
from deploybench.tasks._control_utils import quat_mul
from deploybench.tasks._pool import PoolBodies, grid_slots
from deploybench.tasks.screw_sorting.config import ScrewSortingConfig

__all__ = [
    "CHECK_DT",
    "REGION_AIR",
    "REGION_BENCH",
    "REGION_BOX",
    "REGION_COMPARTMENT",
    "REGION_GROUND",
    "ProcessBindings",
    "Snapshot",
    "SortingProcess",
    "park_grid",
]

Emit = Callable[[dict[str, Any]], None]

CHECK_DT = 0.05  # s: checks run at the env's 20 Hz control step
REGION_PARKED, REGION_BOX, REGION_COMPARTMENT, REGION_BENCH, REGION_AIR, REGION_GROUND = -1, 0, 1, 2, 3, 4
_EPS = 1e-9
_WALL_MARGIN = 0.025  # m: a part's centre is put at least this far from the box walls
_RIM_MARGIN = 0.01  # m: a part is "in" the box or a compartment below its rim plus this


def park_grid(n: int, floor_z: float) -> tuple[tuple[float, float, float], ...]:
    """Park slots of the hidden pool: a grid on the floor behind the robot station (world origin)."""
    return grid_slots(n, floor_z, x0=-0.35, y0=-0.40, dx=0.04, dy=0.04, cols=6, dz=0.06)


def _flat_quat(rng: np.random.Generator) -> np.ndarray:
    """A part lying with its axis horizontal, random heading (a few degrees of tilt)."""
    yaw = rng.uniform(-math.pi, math.pi)
    tilt = math.radians(rng.uniform(-6.0, 6.0))
    q_axis = np.array([math.cos(math.pi / 4 + tilt / 2), 0.0, math.sin(math.pi / 4 + tilt / 2), 0.0])  # z -> x
    return quat_mul(np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]), q_axis)


@dataclass(frozen=True)
class ProcessBindings:
    """What the scene builder resolves for the process: body names and per-body dimensions."""

    bodies: tuple[str, ...]  # free bodies of the pool
    kinds: tuple[int, ...]  # type of each body
    radius: tuple[float, ...]  # largest radius (m)
    half_length: tuple[float, ...]  # half of the overall length (m)
    park_slots: tuple[tuple[float, float, float], ...]  # one world position per body, out of sight
    robot_bodies: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        n = len(self.bodies)
        for name in ("kinds", "radius", "half_length", "park_slots"):
            if len(getattr(self, name)) != n:
                raise ValueError(f"ProcessBindings.{name} has {len(getattr(self, name))} entries for {n} bodies")


@dataclass(frozen=True)
class Snapshot:
    """Where every part is at one instant (rows follow ``ProcessBindings.bodies``)."""

    pos: np.ndarray  # (N, 3) world positions of the body frames (the centres of mass)
    quat: np.ndarray  # (N, 4) wxyz
    active: np.ndarray  # (N,) in play (not parked)
    region: np.ndarray  # (N,) REGION_* (parked parts: REGION_PARKED)
    compartment: np.ndarray  # (N,) compartment index (from -y) for REGION_COMPARTMENT, else -1

    def axis(self) -> np.ndarray:
        """World direction of each body's +z axis (the part's axis), shape (N, 3)."""
        w, x, y, z = (self.quat[:, i] for i in range(4))
        return np.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], axis=-1)


class SortingProcess(PoolBodies):
    """Batch, judging and assists of one sorting station, on a :class:`SimBackend`.

    The caller applies the robot command, then calls :meth:`physics_step` once per physics step,
    in blocks of ``check_dt / backend.dt`` steps that start at reset (the env's control step).
    """

    _pool_field = "bodies"

    def __init__(
        self,
        cfg: ScrewSortingConfig,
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
        self.check_dt = check_dt
        self._n = len(bindings.bodies)
        self._kind = np.asarray(bindings.kinds, dtype=int)
        self._radius = np.asarray(bindings.radius, dtype=float)
        self._half_length = np.asarray(bindings.half_length, dtype=float)
        self._park_pos = np.asarray(bindings.park_slots, dtype=float).reshape(self._n, 3)
        self._robot = set(bindings.robot_bodies)
        self._body_index = {b: i for i, b in enumerate(bindings.bodies)}
        g, lay, sc = cfg.bin, cfg.layout, cfg.screws
        # compartments (world): centre x, y of each (from -y), half extents, stock surface, rim
        self._comp_xy = np.array([[lay.bin_x, lay.bin_y + g.compartment_y(j)] for j in range(g.n_compartments)])
        self._comp_half = np.array([g.inner_depth / 2, g.inner_w / 2])
        self._comp_kind = np.asarray(g.kinds, dtype=int)
        self._stock_z = g.fill_h
        self._comp_rim = g.h_back
        self._box_xy = np.array([lay.box_x, lay.box_y])
        self._box_half = np.array([cfg.box.inner_x / 2, cfg.box.inner_y / 2])
        self._box_floor = cfg.box.floor_h
        self._box_rim = cfg.box.height
        self._settle_steps = round(sc.settle_s / self.dt)
        if not 0 < sc.batch_per_type <= min(int((self._kind == k).sum()) for k in range(len(sc.types))):
            raise ValueError(f"batch_per_type {sc.batch_per_type} does not fit the pool")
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
        """Parts in play (not parked in the pool), in pool order."""
        return ~self._parked

    @property
    def done(self) -> bool:
        """Every part of the batch is judged or dropped."""
        return self._done

    @property
    def compartment_xy(self) -> np.ndarray:
        """World (x, y) of each compartment's middle, counted from -y, shape (n, 2)."""
        return self._comp_xy.copy()

    @property
    def compartment_kind(self) -> np.ndarray:
        return self._comp_kind.copy()

    @property
    def box_xy(self) -> np.ndarray:
        return self._box_xy.copy()

    def snapshot(self) -> Snapshot:
        pos, quat = self.backend.body_poses(self.bindings.bodies)
        return self._classify(np.asarray(pos, dtype=float), np.asarray(quat, dtype=float))

    # ----------------------------------------------------------------- session

    def reset(self, rng: np.random.Generator | int) -> None:
        """Explicit reset: pool parked, the batch put into the box and settled, clock at 0."""
        sc = self.cfg.screws
        self._init_state(np.random.default_rng(rng))
        for i in range(self._n):
            self._park(i)
        batch = []
        for k in range(len(sc.types)):
            pool = np.flatnonzero(self._kind == k)
            batch += [int(i) for i in self.rng.choice(pool, size=sc.batch_per_type, replace=False)]
        self._fill_box(batch)
        if self._settle_steps > 0:
            self.backend.step(self._settle_steps)
            snap = self.snapshot()
            out = [i for i in batch if snap.region[i] != REGION_BOX]
            if out:
                raise RuntimeError(f"{len(out)} parts left the box while settling")

    def physics_step(self) -> None:
        """Judge each 20 Hz boundary once, including the last action of a finite order."""
        if self._steps == 0 or (not self.cfg.order_mode and self._steps % self._check_every == 0):
            self._checks()
        self.backend.step(1)
        self._steps += 1
        if self.cfg.order_mode and self._steps % self._check_every == 0:
            self._checks()

    def _checks(self) -> None:
        t = self.time
        if self._steps == 0:
            n = int(self._batch.sum())
            self.emit({"type": "batch", "t": t, "n": n, "per_type": self.cfg.screws.batch_per_type})
        snap = self.snapshot()
        self._picks(snap, t)
        self._judge_and_assist(snap, t)
        self._prev_pos = snap.pos.copy()
        self._prev_region = snap.region.copy()

    def finalize(self) -> list[dict[str, Any]]:
        """Events still open when the session ends: none (every judged part is final at once)."""
        return []

    # ----------------------------------------------------------------- internals

    def _init_state(self, rng: np.random.Generator) -> None:
        self.rng = rng
        self._steps = 0
        self._parked = np.ones(self._n, dtype=bool)
        self._judged_in = np.full(self._n, -1)  # compartment a part was judged in; -1: not judged
        self._rest_since = np.full(self._n, np.nan)  # at rest in a compartment since
        self._loose_since = np.full(self._n, np.nan)  # at rest outside box and compartments since
        self._prev_pos = np.full((self._n, 3), np.nan)
        self._prev_region = np.full(self._n, REGION_PARKED)
        self._done = False
        self._batch = np.zeros(self._n, dtype=bool)
        self._dropped = np.zeros(self._n, dtype=bool)
        self._stats = dict.fromkeys(("picked", "correct", "wrong", "removed", "dropped"), 0)

    def _classify(self, pos: np.ndarray, quat: np.ndarray) -> Snapshot:
        act = ~self._parked
        z = pos[:, 2]
        in_box = (
            act
            & (np.abs(pos[:, :2] - self._box_xy) <= self._box_half + 0.004).all(axis=1)
            & (z > self._box_floor - 0.01)
            & (z < self._box_rim + _RIM_MARGIN)
        )
        d = np.abs(pos[:, None, :2] - self._comp_xy[None]) - self._comp_half  # (N, n, 2)
        inside = (
            (d <= 0.0).all(axis=2) & (z[:, None] > self._stock_z - 0.01) & (z[:, None] < self._comp_rim + _RIM_MARGIN)
        )
        in_comp = act & ~in_box & inside.any(axis=1)
        ground = act & (z < self.cfg.judge.fall_z) & ~in_box & ~in_comp
        bench = act & ~in_box & ~in_comp & ~ground & (z < 0.05)
        region = np.full(self._n, REGION_PARKED)
        region[act] = REGION_AIR
        region[bench] = REGION_BENCH
        region[ground] = REGION_GROUND
        region[in_comp] = REGION_COMPARTMENT
        region[in_box] = REGION_BOX
        comp = np.where(in_comp, np.argmax(inside, axis=1), -1)
        return Snapshot(pos, quat, act, region, comp)

    def _touched_by_robot(self, indices: Sequence[int]) -> set[int]:
        """Which of the parts are in contact with a robot body now (one contact scan for all)."""
        if not len(indices):
            return set()
        wanted = {self.bindings.bodies[i] for i in indices}
        hit = set()
        for a, b in self.backend.contacts():
            for part, other in ((a, b), (b, a)):
                if part in wanted and other in self._robot:
                    hit.add(self._body_index[part])
        return hit

    def _picks(self, snap: Snapshot, t: float) -> None:
        """A part that was in the box and no longer is has been taken out."""
        left = np.flatnonzero((self._prev_region == REGION_BOX) & (snap.region != REGION_BOX) & snap.active)
        for i in left:
            self._stats["picked"] += 1
            self.emit({"type": "picked", "t": t, "screw": int(i), "kind": int(self._kind[i])})

    def _judge_and_assist(self, snap: Snapshot, t: float) -> None:
        jc = self.cfg.judge
        speed = np.linalg.norm(snap.pos - self._prev_pos, axis=1) / self.check_dt  # nan for a fresh part
        slow = np.nan_to_num(speed, nan=np.inf) < jc.rest_speed
        seated = (snap.region == REGION_COMPARTMENT) & (snap.pos[:, 2] < self._stock_z + 0.016)
        loose = ((snap.region == REGION_BENCH) | (snap.region == REGION_AIR)) & slow
        # A held screw cannot accrue any of the free-rest or loose-part dwell time.
        for i in self._touched_by_robot(np.flatnonzero(seated | loose).tolist()):
            seated[i] = loose[i] = False
        self._withdraw(snap, t, seated)
        resting = seated & slow & (self._judged_in < 0)
        fallen = snap.region == REGION_GROUND
        for i in np.flatnonzero(snap.active):
            for flag, since in ((resting[i], self._rest_since), (loose[i], self._loose_since)):
                if not flag:
                    since[i] = np.nan
                elif np.isnan(since[i]):
                    since[i] = t
        due_rest = [int(i) for i in np.flatnonzero(resting) if t - self._rest_since[i] >= jc.rest_s - _EPS]
        due_loose = [int(i) for i in np.flatnonzero(loose) if t - self._loose_since[i] >= jc.loose_s - _EPS]
        for i in due_rest:
            k = int(snap.compartment[i])
            ok = int(self._comp_kind[k]) == int(self._kind[i])
            self._stats["correct" if ok else "wrong"] += 1
            self._judged_in[i] = k
            self.emit(
                {
                    "type": "sorted", "t": t, "screw": i, "kind": int(self._kind[i]), "compartment": k,
                    "compartment_kind": int(self._comp_kind[k]), "result": "correct" if ok else "wrong",
                }
            )  # fmt: skip
        for i in due_loose:
            self._drop(i, t, "bench" if snap.region[i] == REGION_BENCH else "fixture")
        for i in np.flatnonzero(fallen):
            self._drop(int(i), t, "fallen")
        # A later screw can set its neighbours rolling inside the same bin.
        # Keep their credit, but wait for them to settle before closing the batch.
        if slow[self._judged_in >= 0].all():
            self._finish(t)

    def _drop(self, i: int, t: float, where: str) -> None:
        self._stats["dropped"] += 1
        self.emit({"type": "dropped", "t": t, "screw": i, "kind": int(self._kind[i]), "where": where})
        self._dropped[i] = True
        self._park(i)

    def _withdraw(self, snap: Snapshot, t: float, seated: np.ndarray) -> None:
        """Re-grasping a sorted part invalidates it even inside the same compartment."""
        gone = np.flatnonzero((self._judged_in >= 0) & (~seated | (snap.compartment != self._judged_in)))
        for i in gone:
            ok = int(self._comp_kind[self._judged_in[i]]) == int(self._kind[i])
            self._stats["correct" if ok else "wrong"] -= 1
            self._stats["removed"] += 1
            self._judged_in[i] = -1
            self._rest_since[i] = np.nan
            self.emit(
                {
                    "type": "removed",
                    "t": t,
                    "screw": int(i),
                    "kind": int(self._kind[i]),
                    "result": "correct" if ok else "wrong",
                }
            )

    def _finish(self, t: float) -> None:
        if self._done or not ((self._judged_in >= 0) | self._dropped)[self._batch].all():
            return
        if self.cfg.order_mode and self._stats["wrong"]:
            return  # A policy may retrieve a misplaced screw before the order deadline.
        self._done = True
        self.emit({"type": "batch_done", "t": t})

    def _fill_box(self, batch: list[int]) -> None:
        """Lay the batch flat in the box with ``spawn_gap`` between the parts' bodies, longest first."""
        order = sorted(batch, key=lambda i: (-self._half_length[i], self.rng.random()))
        for _ in range(50):  # a layout that jams is drawn again
            placed: list[tuple[np.ndarray, float]] = []  # (points along the axis, radius)
            poses = []
            for i in order:
                pose = self._free_pose(i, placed)
                if pose is None:
                    break
                poses.append(pose)
            if len(poses) == len(order):
                for i, (p, quat) in zip(order, poses, strict=True):
                    self._place(i, p, quat)
                    self._batch[i] = True
                return
        raise RuntimeError(f"{len(batch)} parts do not fit flat in the box with {self.cfg.screws.spawn_gap} m gaps")

    def _free_pose(self, i: int, placed: list) -> tuple[np.ndarray, np.ndarray] | None:
        half, radius = self._half_length[i], self._radius[i]
        for _ in range(200):
            xy = self._box_xy + self.rng.uniform(-1, 1, 2) * (self._box_half - _WALL_MARGIN)
            quat = _flat_quat(self.rng)
            w, x, y, z = quat
            axis = np.array([2 * (x * z + w * y), 2 * (y * z - w * x)])
            axis /= np.linalg.norm(axis)
            points = xy + axis * np.linspace(-half, half, 9)[:, None]
            if (np.abs(points - self._box_xy) > self._box_half - radius - 0.002).any():
                continue
            gap = self.cfg.screws.spawn_gap
            if any(
                np.linalg.norm(points[:, None] - other[None], axis=2).min() < radius + r + gap for other, r in placed
            ):
                continue
            placed.append((points, radius))
            return np.array([xy[0], xy[1], self._box_floor + radius + 0.012]), quat
        return None

    def _reset_body(self, i: int, parked: bool) -> None:
        self._rest_since[i] = self._loose_since[i] = np.nan
        self._judged_in[i] = -1
        self._prev_pos[i] = np.nan
        self._prev_region[i] = REGION_PARKED
