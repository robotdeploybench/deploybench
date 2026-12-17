"""Machine process of ArtichokeLoading-v0 on any simulation backend (numpy only, no simulator).

The peeler sets the pace and never waits: its 16-hole plate rotates continuously by default,
one hole per ``index_period_s``. Optional indexed motion retains the video-derived cycloidal
law and dwell. :class:`PeelerProcess` owns that
clock and the task bookkeeping and touches physics only through
:class:`deploybench.sim.interface.SimBackend`, so the same rules run on MuJoCo or a mock:

- index drive: the plate servo target is updated before every physics step;
- judging: when a hole leaves the loading sector (or an indexed motion starts), it is judged
  ``loaded`` / ``missed`` / ``wrong_orientation`` (``n > 1`` marks a double); its content is
  final after that deadline;
- discharge: ``discharge_steps`` holes later (under the housing) the content is processed, then
  parked and hidden;
- at the 20 Hz control cadence (``check_dt``), before the physics step: an
  artichoke loose on the plate/deck for ``loose_recycle_s`` (spill) or below the plate for
  ``drop_recycle_s`` (drop) is cleared, as a human would have to; the chute drops a parked
  artichoke into the housing at ``supply_rate_per_s`` while the heap is short; newly seated
  artichokes are logged.

Events follow ``docs/guide/development.md``; their times are machine time, 0 at the end of
:meth:`PeelerProcess.reset`. There is no termination and no implicit reset: the caller drives
the session.

Timing is exact: holes are judged at the physics step where their loading deadline is reached, and every
clock is an integer step count (accumulated float time would drift the supply interval).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from deploybench.sim.interface import SimBackend
from deploybench.tasks._control_utils import quat_matrix, quat_mul
from deploybench.tasks._pool import PoolBodies, grid_slots
from deploybench.tasks.artichoke.config import SIM_DT, ArtichokeTaskConfig, MachineConfig, cycloid

__all__ = [
    "CHECK_DT",
    "ReleaseGate",
    "PeelerProcess",
    "ProcessBindings",
    "Snapshot",
    "index_drive",
    "index_starts",
    "park_grid",
    "shape_bindings",
]

Emit = Callable[[dict[str, Any]], None]

CHECK_DT = 0.05  # s: assist/supply/placement checks run at the env's 20 Hz control step
HEAD_CENTRE_FRAC = 0.42  # head centre above the receptacle base, as a fraction of head height
SUPPLY_DROP_H = 0.12  # m above the access-slot top: the chute drop height (machine-local)
SUPPLY_JITTER = 0.04  # m: uniform x'/y' scatter of each chute drop
SUPPLY_CLEARANCE = 0.09  # m: no drop while an artichoke head is this close to the drop point
PILE_SPACING = 0.078  # m: minimum centre distance of the initial heap slots in one layer
PILE_LAYER_H = 0.085  # m: height step between initial heap layers
SPAWN_GAP = 0.004  # m: initial heap artichokes start this far above the tray floor
_EPS = 1e-9  # tolerance of the time comparisons (s or periods)


# --------------------------------------------------------------------------- pure helpers


def index_starts(mc: MachineConfig, t: float) -> int:
    """Loading deadlines reached at or before machine time t (one per hole pitch).

    Same law as ``MachineConfig.index_count_at``, but tolerant to float error: ``floor`` on
    ``(t - t0) / period`` alone puts some exact start times one step late.
    """
    k = (t - mc.t0) / mc.index_period_s
    return 0 if k < -_EPS else math.floor(k + _EPS) + 1


def index_drive(mc: MachineConfig, n_holes: int, t: float) -> tuple[float, float]:
    """Plate target (angle, angular velocity): continuous rotation or optional cycloidal indexing."""
    pitch = 2.0 * math.pi / n_holes
    if mc.plate_motion == "continuous":
        omega = pitch / mc.index_period_s
        return max(t, 0.0) * omega, omega
    k = (t - mc.t0) / mc.index_period_s
    if k < -_EPS:
        return 0.0, 0.0
    n = math.floor(k + _EPS)
    u = max(k - n, 0.0) * mc.index_period_s / mc.index_move_s
    p, v = cycloid(u)
    return (n + p) * pitch, (v * pitch / mc.index_move_s if 0.0 < u < 1.0 else 0.0)


def shape_bindings(shapes: Sequence[Any]) -> dict[str, tuple[float, ...]]:
    """Per-body dimensions for :class:`ProcessBindings` from ``mesh.ArtichokeShape``-like objects.

    The process needs the head centre (judging, assists) and the axial extent (spawning the
    heap) in the body frame of ``mesh.make_artichoke``: origin at the stem cut, +z along the head.
    """
    return {
        "head_offset": tuple(float(s.stem_len + HEAD_CENTRE_FRAC * s.height) for s in shapes),
        "head_radius": tuple(float(s.diameter / 2.0) for s in shapes),
        "length": tuple(float(s.stem_len + s.height) for s in shapes),
    }


def park_grid(n: int, floor_z: float) -> tuple[tuple[float, float, float], ...]:
    """Park slots of the hidden pool: a 6-column grid on the floor behind the robot station (world origin)."""
    return grid_slots(n, floor_z, x0=-0.35, y0=-0.40, dx=0.11, dy=0.11, cols=6, dz=0.06)


def _quat_z_axis(q: np.ndarray) -> np.ndarray:
    """World direction of the body z axis for wxyz quaternions, shape (..., 3)."""
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], axis=-1)


def _random_quat(rng: np.random.Generator, max_tilt_deg: float) -> np.ndarray:
    """Uniform yaw, then a tilt of up to ``max_tilt_deg`` about a random horizontal axis."""
    yaw = rng.uniform(-math.pi, math.pi)
    tilt = math.radians(rng.uniform(0.0, max_tilt_deg))
    ax = rng.uniform(-math.pi, math.pi)
    qz = np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
    qt = np.array([math.cos(tilt / 2), math.sin(tilt / 2) * math.cos(ax), math.sin(tilt / 2) * math.sin(ax), 0.0])
    return quat_mul(qt, qz)


# --------------------------------------------------------------------------- release gate


@dataclass(frozen=True)
class ReleaseGate:
    """The release-gate judge rule (RTB-2.8.26), on by default (``ArtichokeConfig.release_untouched_s``).

    A head seated in the judged hole counts only if no robot body has touched it for ``untouched_s`` before the
    deadline, so a head hovered over the moving hole and never released earns nothing. A head that is seated but
    still touched makes the hole ``missed`` and the event carries ``"held": <number of such heads>``. Contacts are
    sampled at every physics step from ``untouched_s`` before each deadline up to the deadline step itself, so a
    one-step flicker of contact cannot slip through.
    """

    untouched_s: float
    robot_bodies: frozenset[str]

    def __post_init__(self) -> None:
        if self.untouched_s <= 0:
            raise ValueError("untouched_s must be positive")


_FROM_CONFIG: Any = object()  # sentinel: take the gate interval from the task configuration


# --------------------------------------------------------------------------- bindings


@dataclass(frozen=True)
class ProcessBindings:
    """What the scene builder resolves for the process: names in the compiled scene and world poses.

    Artichoke bodies use the frame of ``mesh.make_artichoke`` (origin at the stem cut, +z along the
    head axis); ``head_offset``, ``head_radius`` and ``length`` are per body, in pool order
    (:func:`shape_bindings` computes them from the sampled shapes).

    The machine pose maps machine-local coordinates (``geometry``: origin on the floor on the plate
    axis, +x' towards the loading front) to the world. The task layout, robot station at the world
    origin facing the loading front, is ``machine_pos = (layout.station_x_local, layout.station_y_local,
    cfg.floor_z)`` and ``machine_yaw = pi``. Plate, tray, deck and floor heights all come from
    ``PeelerGeom`` in that frame, so they need no binding.
    """

    plate_joint: str  # hinge of the indexing plate (machine-local +z axis, angle 0 at reset)
    bodies: tuple[str, ...]  # free artichoke bodies of the pool
    head_offset: tuple[float, ...]  # m: stem cut -> head centre along body +z
    head_radius: tuple[float, ...]  # m: half the head caliber
    length: tuple[float, ...]  # m: stem cut -> head tip along body +z
    machine_pos: tuple[float, float, float]  # world position of the machine-local origin
    machine_yaw: float  # rad: rotation of the machine frame about world +z
    park_slots: tuple[tuple[float, float, float], ...]  # one world position per body, out of sight
    supply_points: tuple[tuple[float, float, float], ...] = ()  # world chute drop points; () = inlet_xy

    hulls: tuple[np.ndarray, ...] = ()  # body-frame collision vertices, absent on kinematic mocks

    def __post_init__(self) -> None:
        n = len(self.bodies)
        if self.hulls and len(self.hulls) != n:
            raise ValueError("supply one collision hull per body")
        for name in ("head_offset", "head_radius", "length", "park_slots"):
            if len(getattr(self, name)) != n:
                raise ValueError(f"ProcessBindings.{name} has {len(getattr(self, name))} entries for {n} bodies")


@dataclass(frozen=True)
class Snapshot:
    """Where every artichoke is at one instant (rows follow ``ProcessBindings.bodies``)."""

    head: np.ndarray  # (N, 3) world head centres
    local: np.ndarray  # (N, 3) machine-local head centres
    quat: np.ndarray  # (N, 4) world body orientations (wxyz)
    hole_of: np.ndarray  # (N,) hole index the head is seated in, -1 if none
    in_pile: np.ndarray  # (N,) on the tray / in the housing
    loose: np.ndarray  # (N,) at plate/deck level, not in a hole (spill candidate)
    ground: np.ndarray  # (N,) below the plate (drop candidate)
    air: np.ndarray  # (N,) active and none of the above (held, falling)

    def occupancy(self, n_holes: int) -> np.ndarray:
        """Artichokes seated in each hole."""
        return np.bincount(self.hole_of[self.hole_of >= 0], minlength=n_holes)


# --------------------------------------------------------------------------- process


class PeelerProcess(PoolBodies):
    """Index schedule, judging, discharge, supply and assists of one peeler, on a :class:`SimBackend`.

    The caller applies the robot command, then calls :meth:`physics_step` once per physics step,
    in blocks of ``check_dt / backend.dt`` steps that start at reset (the env's control step), so
    the checks run before the physics of each control step.
    """

    _pool_field = "bodies"

    def __init__(
        self,
        cfg: ArtichokeTaskConfig,
        backend: SimBackend,
        bindings: ProcessBindings,
        emit: Emit,
        *,
        check_dt: float = CHECK_DT,
        robot_bodies: frozenset[str] = frozenset(),
        release_gate_s: Any = _FROM_CONFIG,
        seat_contact: Callable[[int, int], bool] | None = None,
    ) -> None:
        """``robot_bodies`` are the bodies whose contact with a head the release gate counts as touching.

        ``release_gate_s`` overrides ``cfg.artichoke.release_untouched_s``: None or 0 turns the gate off, a positive
        interval turns it on; left out, the configuration decides.
        """
        if cfg.geom.tray_mode == "continuous":
            # needs a velocity drive; SimBackend only has a position servo
            raise NotImplementedError("tray_mode='continuous' is not supported by PeelerProcess")
        self.cfg, self.backend, self.bindings, self.emit = cfg, backend, bindings, emit
        if cfg.seat_radius_m is not None and seat_contact is None:
            raise ValueError("strict seating requires funnel contacts")
        self._seat_contact = seat_contact
        gate_s = cfg.artichoke.release_untouched_s if release_gate_s is _FROM_CONFIG else release_gate_s
        self.release_gate = ReleaseGate(float(gate_s), frozenset(robot_bodies)) if gate_s else None
        self.dt = float(backend.dt)
        self._check_every = round(check_dt / self.dt)
        if self._check_every < 1 or abs(self._check_every * self.dt - check_dt) > 1e-9:
            raise ValueError(f"check_dt {check_dt} s is not a multiple of the physics step {self.dt} s")
        self._settle_steps = round(cfg.artichoke.settle_steps * SIM_DT / self.dt)  # defined at SIM_DT
        scale = SIM_DT / self.dt
        self._settle_max = round(cfg.artichoke.settle_max_steps * scale)
        self._settle_check = max(1, round(cfg.artichoke.settle_check_steps * scale))
        self._n = len(bindings.bodies)
        self._offset = np.asarray(bindings.head_offset, dtype=float)
        self._radius = np.asarray(bindings.head_radius, dtype=float)
        self._park_pos = np.asarray(bindings.park_slots, dtype=float).reshape(self._n, 3)
        self._m_pos = np.asarray(bindings.machine_pos, dtype=float)
        c, s = math.cos(bindings.machine_yaw), math.sin(bindings.machine_yaw)
        self._rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        self._q_yaw = np.array([math.cos(bindings.machine_yaw / 2), 0.0, 0.0, math.sin(bindings.machine_yaw / 2)])
        g = cfg.geom
        if bindings.supply_points:
            self._supply = np.asarray(bindings.supply_points, dtype=float).reshape(-1, 3)
        else:
            x = g.inlet_xy[0] if cfg.artichoke.supply_x is None else cfg.artichoke.supply_x
            self._supply = self.to_world(np.array([[x, g.inlet_xy[1], g.slot_top + SUPPLY_DROP_H]]))
        self._init_state(np.random.default_rng(0))

    # ----------------------------------------------------------------- frames

    def to_world(self, p_local: np.ndarray) -> np.ndarray:
        """Machine-local points (..., 3) to world."""
        return np.asarray(p_local, dtype=float) @ self._rot.T + self._m_pos

    def to_local(self, p_world: np.ndarray) -> np.ndarray:
        """World points (..., 3) to machine-local."""
        return (np.asarray(p_world, dtype=float) - self._m_pos) @ self._rot

    def _world_quat(self, q_local: np.ndarray) -> np.ndarray:
        return quat_mul(self._q_yaw, q_local)

    # ----------------------------------------------------------------- read-only state

    @property
    def time(self) -> float:
        """Machine time since the end of reset (s); event times use this clock."""
        return round(self._steps * self.dt, 9)

    @property
    def plate_angle(self) -> float:
        return float(self.backend.joint_position(self.bindings.plate_joint))

    @property
    def plate_omega(self) -> float:
        return float(self.backend.joint_velocity(self.bindings.plate_joint))

    @property
    def index_count(self) -> int:
        """Hole deadlines judged so far (index starts in indexed mode)."""
        return self._index_count

    @property
    def loading_hole(self) -> int:
        """Hole in the loading sector; in indexed mode, the hole arriving at the station."""
        return int((-self._index_count) % self.cfg.geom.n_holes)

    @property
    def plate_moving(self) -> bool:
        mc = self.cfg.machine
        if mc.plate_motion == "continuous":
            return True
        k = (self.time - mc.t0) / mc.index_period_s
        return k >= -_EPS and max(k - math.floor(k + _EPS), 0.0) * mc.index_period_s < mc.index_move_s - _EPS

    @property
    def time_to_next_index(self) -> float:
        """Time to the next loading deadline (0 during an indexed move)."""
        if self.cfg.machine.plate_motion == "indexed" and self.plate_moving:
            return 0.0
        mc, t = self.cfg.machine, self.time
        return max(0.0, mc.t0 + self._index_count * mc.index_period_s - t)

    @property
    def counts(self) -> dict[str, int]:
        return dict(self._stats)

    @property
    def pending(self) -> np.ndarray:
        """Uncredited units still in play, excluding accepted units in transit."""
        return self.active & ~self._credited

    @property
    def active(self) -> np.ndarray:
        """Bodies in play (not parked in the pool), in pool order."""
        return ~self._parked

    def hole_positions(self, theta: float | None = None) -> np.ndarray:
        """World centres (16, 3) of the hole openings on the plate top, at plate angle theta."""
        return self.to_world(self._hole_positions_local(self.plate_angle if theta is None else theta))

    def loading_station(self) -> np.ndarray:
        """World centre of the loading station opening."""
        return self.to_world(self._hole_positions_local(0.0)[0])

    def snapshot(self) -> Snapshot:
        pos, quat = self.backend.body_poses(self.bindings.bodies)
        return self._classify(np.asarray(pos, dtype=float), np.asarray(quat, dtype=float), self.plate_angle)

    # ----------------------------------------------------------------- session

    def reset(self, rng: np.random.Generator | int) -> None:
        """Explicit reset: plate at 0, pool parked, initial heap spawned and settled, clock at 0."""
        g, ac = self.cfg.geom, self.cfg.artichoke
        be, joint = self.backend, self.bindings.plate_joint
        self._init_state(np.random.default_rng(rng))
        be.set_joint_state(joint, 0.0, 0.0)
        be.drive_joint(joint, 0.0, 0.0)
        for i in range(self._n):
            self._park(i)
        slots = self._pile_slots(min(ac.pile_init, self._n))
        placed = []
        for i, p in enumerate(slots):
            self._spawn(i, p, placed)
        # the heap settles with the plate held still, before the session clock starts; anything
        # that rolled out of the tray goes back to the pool
        if self._settle_steps > 0 and slots:
            be.step(self._settle_steps)
            self._settle_until_quiet(ac)
            self._redrop_out_of_reach(ac, len(slots))
            pos, quat = be.body_poses(self.bindings.bodies)
            snap = self._classify(np.asarray(pos, dtype=float), np.asarray(quat, dtype=float), 0.0)
            if ac.pile_target == 0 and ac.pile_min_front_x is not None:
                reachable = snap.in_pile & (snap.local[:, 0] >= ac.pile_min_front_x)
                if reachable.sum() != ac.pile_init:
                    raise RuntimeError(
                        f"reset yielded {reachable.sum()} of {ac.pile_init} reachable heads after "
                        f"{ac.pile_redrops} redrop rounds"
                    )
            for i in np.flatnonzero(~self._parked & ~snap.in_pile):
                self._park(int(i))
            be.set_joint_state(joint, 0.0, 0.0)

        if ac.pile_target == 0:  # closed batch: what the session has to load, for the metrics
            self.emit({"type": "batch", "t": 0.0, "n": int((~self._parked).sum())})

        # Settling is outside machine time. Start the live continuous plate at its
        # steady speed so the reset observation and first physics step agree.
        q, qd = index_drive(self.cfg.machine, g.n_holes, 0.0)
        be.set_joint_state(joint, q, qd)
        be.drive_joint(joint, q, qd)

    def _redrop_out_of_reach(self, ac, n: int) -> None:
        """Drop again, from above, each of the ``n`` spawned heads that settled out of the arms' reach."""
        if ac.pile_min_front_x is None:
            return
        for _ in range(ac.pile_redrops):
            snap = self.snapshot()
            bad = np.flatnonzero(~(snap.in_pile[:n] & (snap.local[:n, 0] >= ac.pile_min_front_x)))
            if not len(bad):
                return
            placed = []
            if self.bindings.hulls:
                for i in np.setdiff1d(np.arange(n), bad):
                    hull = self.bindings.hulls[i] - [0, 0, self._offset[i]]
                    vertices = hull @ quat_matrix(snap.quat[i]).T @ self._rot + snap.local[i]
                    placed.append((snap.local[i, :2], vertices))
            for i in bad:
                p = self._pile_slots(1)[0]
                p[2] = 2  # start above the settled heap, below the lid
                self._spawn(int(i), p, placed)
            self.backend.step(self._settle_steps)
            self._settle_until_quiet(ac)

    def _settle_until_quiet(self, ac) -> None:
        """Keep stepping, with a higher sleep tolerance, until every body of the heap is quiet or the cap is reached.

        Deterministic (fixed check interval, fixed thresholds) and free when the heap is already quiet: a heap that
        is asleep after ``settle_steps`` costs one check.
        """
        be, bodies = self.backend, self.bindings.bodies
        prev = be.set_sleep_tolerance(ac.settle_sleep_tolerance)
        try:
            done = self._settle_steps
            while True:
                pos, quat = be.body_poses(bodies)
                in_pile = self._classify(np.asarray(pos, dtype=float), np.asarray(quat, dtype=float), 0.0).in_pile
                if not in_pile.any() or be.body_speeds(bodies)[in_pile].max() < ac.settle_quiet_speed:
                    return
                if done >= self._settle_max:
                    return
                n = min(self._settle_check, self._settle_max - done)
                be.step(n)
                done += n
        finally:
            be.set_sleep_tolerance(prev)

    def physics_step(self) -> None:
        """Advance one physics step: index judging/discharge, periodic checks, plate drive, physics."""
        mc = self.cfg.machine
        t = self.time
        check = self._steps % self._check_every == 0
        due = index_starts(mc, t) > self._index_count
        if self.release_gate is not None and self._gate_watching(t):
            self._note_robot_contacts(t)
        if check or due:
            snap = self.snapshot()
            if due:
                self._index_events(snap, t)
            if check:
                self._assists(snap, t)
                self._supply_step(snap, t)
                self._placements(snap, t)
        q, qd = index_drive(mc, self.cfg.geom.n_holes, t)
        self.backend.drive_joint(self.bindings.plate_joint, q, qd)
        self.backend.step(1)
        self._steps += 1

    # ----------------------------------------------------------------- internals

    def _init_state(self, rng: np.random.Generator) -> None:
        self.rng = rng
        self._steps = 0
        self._index_count = 0
        self._parked = np.ones(self._n, dtype=bool)
        self._credited = np.zeros(self._n, dtype=bool)
        self._loose_since = np.full(self._n, np.nan)
        self._ground_since = np.full(self._n, np.nan)
        self._last_supply = -math.inf
        self._touched_at = np.full(self._n, -math.inf)  # last time a robot body touched each head (release gate only)
        self._hole_prev: np.ndarray | None = None
        self._stats = dict.fromkeys(
            (
                "loaded",
                "loaded_upright",
                "missed",
                "double",
                "wrong_orientation",
                "held_refused",
                "held_heads",
                "processed",
                "spilled",
                "dropped",
                "supplied",
                "index_steps",
            ),
            0,
        )

    def _hole_positions_local(self, theta: float) -> np.ndarray:
        g = self.cfg.geom
        a = math.radians(g.loading_angle_deg) + theta + 2.0 * math.pi * np.arange(g.n_holes) / g.n_holes
        r = g.hole_ring_radius
        return np.stack([r * np.cos(a), r * np.sin(a), np.full_like(a, g.plate_top)], axis=-1)

    def _classify(self, pos: np.ndarray, quat: np.ndarray, theta: float) -> Snapshot:
        """Pile / hole k / loose on plate or deck / ground / air, from head centres."""
        g = self.cfg.geom
        head = pos + _quat_z_axis(quat) * self._offset[:, None]
        c = self.to_local(head)
        r = np.linalg.norm(c[:, :2], axis=1)
        z = c[:, 2]
        act = ~self._parked
        in_pile = act & (r < g.tray_radius + 0.01) & (z > g.tray_floor - 0.01) & (z < g.slot_top + 0.6)
        # a seated head centre is at most ~0.04 m above the plate: a head held higher is not "in" the hole
        # Deeper inserts must not expand the original 45 mm + 30 mm scoring window.
        lower = g.plate_top - min(g.funnel_depth, 0.045) - 0.03
        # Only active heads within the scoring window need distances to the ring.
        candidates = np.flatnonzero(act & (z > lower) & (z < g.plate_top + 0.05))
        hole_of = np.full(len(z), -1, dtype=int)
        if candidates.size:
            holes = self._hole_positions_local(theta)
            d = np.linalg.norm(c[candidates, None, :2] - holes[None, :, :2], axis=2)
            near = d < (g.funnel_top_d / 2 + 0.012)
            hole_of[candidates] = np.where(near.any(axis=1), np.argmin(d, axis=1), -1)
        on_plate_lvl = (
            act
            & (z > g.plate_top - 0.01)
            & (z < g.plate_top + 0.12)
            & (r > g.drum_radius - 0.01)
            & (r < g.cabinet_half * 1.42)
        )
        loose = on_plate_lvl & (hole_of < 0)
        ground = act & (z < g.plate_top - 0.15) & ~in_pile & (hole_of < 0)
        air = act & ~in_pile & (hole_of < 0) & ~loose & ~ground
        return Snapshot(head, c, quat, hole_of, in_pile, loose, ground, air)

    def _index_events(self, snap: Snapshot, t: float) -> None:
        """Judge due loading deadlines, then discharge the hole at the discharge station."""
        mc, n_holes = self.cfg.machine, self.cfg.geom.n_holes
        while self._index_count < index_starts(mc, t):
            self._judge(snap, t)
            self._index_count += 1
            self._stats["index_steps"] += 1
            # Continuous deadlines mark sector exits: discharge the opposite
            # sector's departing hole, exactly discharge_steps periods after judging.
            # Indexed mode retains discharge at the start of its final movement.
            offset = int(mc.plate_motion == "continuous")
            k_dis = int((mc.discharge_steps + offset - self._index_count) % n_holes)
            for i in np.flatnonzero(snap.hole_of == k_dis):
                self._stats["processed"] += 1
                self.emit({"type": "processed", "t": t, "art": int(i), "hole": k_dis})
                self._park(int(i))

    def _judge(self, snap: Snapshot, t: float) -> None:
        ac = self.cfg.artichoke
        k = self.loading_hole
        members = np.flatnonzero((snap.hole_of == k) & ~self._credited)
        held = 0
        if self.release_gate is not None and len(members):
            kept = members[t - self._touched_at[members] >= self.release_gate.untouched_s - _EPS]
            held, members = len(members) - len(kept), kept
        # Filter only at the exit. Keep physical occupancy and discharge unchanged.
        if self.cfg.seat_radius_m is not None and len(members):
            assert self._seat_contact is not None
            center = self._hole_positions_local(self.plate_angle)[k, :2]
            radius = np.linalg.norm(snap.local[members, :2] - center, axis=1)
            members = members[radius <= self.cfg.seat_radius_m]
            members = np.array([i for i in members if self._seat_contact(int(i), k)], dtype=int)
        tilt_ok = _quat_z_axis(snap.quat[members])[:, 2] >= math.cos(math.radians(ac.upright_tol_deg))
        upright = bool(tilt_ok.any())  # head up, stem down (machine yaw does not change the tilt)
        if len(members) == 0:
            result = "missed"
        elif ac.require_upright and not upright:
            result = "wrong_orientation"
        else:
            result = "loaded"
            self._credited[members] = True  # moving these heads to another hole cannot earn more credit
            self._stats["loaded_upright"] += int(upright)
        self._stats[result] += 1
        self._stats["double"] += int(len(members) > 1)
        event = {"type": "hole", "t": t, "hole": k, "n": int(len(members)), "result": result, "upright": upright}
        event["period_s"] = self.cfg.machine.index_period_s
        if held:
            event["held"] = held
            self._stats["held_heads"] += held
            self._stats["held_refused"] += int(result == "missed")
        self.emit(event)

    def _gate_watching(self, t: float) -> bool:
        """Release gate: is ``t`` within ``untouched_s`` (one step of margin) of the next loading deadline?"""
        if not self.release_gate.robot_bodies:
            return False
        mc = self.cfg.machine
        deadline = mc.t0 + self._index_count * mc.index_period_s
        return t >= deadline - self.release_gate.untouched_s - self.dt - _EPS

    def _note_robot_contacts(self, t: float) -> None:
        """Release gate: remember when each head was last in contact with a robot body."""
        index = {name: i for i, name in enumerate(self.bindings.bodies)}
        robot = self.release_gate.robot_bodies
        for a, b in self.backend.contacts():
            for part, other in ((a, b), (b, a)):
                if part in index and other in robot:
                    self._touched_at[index[part]] = t

    def _assists(self, snap: Snapshot, t: float) -> None:
        """Clear artichokes loose on the plate/deck or on the floor for too long (a human would)."""
        ac = self.cfg.artichoke
        for i in range(self._n):
            if self._parked[i]:
                continue
            for flag, since, delay, kind in (
                (snap.loose[i], self._loose_since, ac.loose_recycle_s, "spilled"),
                (snap.ground[i], self._ground_since, ac.drop_recycle_s, "dropped"),
            ):
                if not flag:
                    since[i] = np.nan
                elif np.isnan(since[i]):
                    since[i] = t
                elif t - since[i] >= delay - _EPS:
                    self._stats[kind] += 1
                    self.emit({"type": kind, "t": t, "art": i})
                    self._park(i)
                    break

    def _supply_step(self, snap: Snapshot, t: float) -> None:
        """Chute feed: one parked artichoke into the housing per supply interval while the heap is short."""
        g, ac = self.cfg.geom, self.cfg.artichoke
        in_pile = snap.in_pile
        if ac.pile_min_front_x is not None:
            # only heads within reach count: those that end up deep in the tray would otherwise stop the chute
            in_pile = in_pile & (snap.local[:, 0] >= ac.pile_min_front_x)
        n_pile = int((in_pile | (snap.air & (snap.local[:, 2] > g.tray_floor))).sum())
        if n_pile >= ac.pile_target or not self._parked.any():
            return
        if t - self._last_supply < 1.0 / ac.supply_rate_per_s - _EPS:
            return
        parked = np.flatnonzero(self._parked)
        i = int(parked[self.rng.integers(0, len(parked))])
        base = self._supply[self.rng.integers(0, len(self._supply))] if len(self._supply) > 1 else self._supply[0]
        jitter = np.array(
            [self.rng.uniform(-SUPPLY_JITTER, SUPPLY_JITTER), self.rng.uniform(-SUPPLY_JITTER, SUPPLY_JITTER), 0.0]
        )
        p = base + self._rot @ jitter  # scattered in the machine frame
        others = snap.head[~self._parked]
        if len(others) and np.min(np.linalg.norm(others - p, axis=1)) <= SUPPLY_CLEARANCE:
            return  # the drop point is occupied; retry at the next check
        q = self._world_quat(_random_quat(self.rng, 180.0))
        # Test and place the same point. An upright stem origin here can put the tip through the lid.
        self._place(i, p - _quat_z_axis(q) * self._offset[i], q)
        self._last_supply = t
        self._stats["supplied"] += 1
        self.emit({"type": "supplied", "t": t, "art": i})

    def _placements(self, snap: Snapshot, t: float) -> None:
        """Log artichokes newly seated in a hole since the previous check (immediate throughput signal)."""
        if self._hole_prev is not None:
            for i in np.flatnonzero((snap.hole_of >= 0) & (self._hole_prev < 0)):
                self.emit({"type": "placed", "t": t, "art": int(i), "hole": int(snap.hole_of[i])})
        self._hole_prev = snap.hole_of.copy()

    def _reset_body(self, i: int, parked: bool) -> None:
        self._credited[i] = False
        self._touched_at[i] = -math.inf
        self._loose_since[i] = np.nan
        self._ground_since[i] = np.nan

    def _spawn(self, i: int, slot: np.ndarray, placed: list[tuple[np.ndarray, np.ndarray]]) -> None:
        """Drop the oriented head clear of the conical tray, lip and earlier heads.

        The slot locates the head centre. Using it as the cut-stem position instead can put
        two tilted heads almost on top of each other despite the minimum slot spacing.
        """
        g = self.cfg.geom
        q = _random_quat(self.rng, 90.0)
        xy, layer = slot[:2], slot[2]
        axis = _quat_z_axis(q)
        pos = np.array([*xy, 0.0]) - axis * self._offset[i]
        if self.bindings.hulls:
            vertices = self.bindings.hulls[i] @ quat_matrix(q).T + pos
            # The cone lies below its tangent plane at the chosen radius.
            radial = vertices[:, :2] @ (xy / np.linalg.norm(xy))
            support = g.tray_floor + g.tray_cone_h * (1.0 - radial / g.tray_radius)
            height = float(np.max(support - vertices[:, 2])) + PILE_LAYER_H * layer
            if np.max(np.linalg.norm(vertices[:, :2], axis=1)) >= min(g.tray_radius - 0.006, g.housing_front_x - 0.004):
                height = max(height, g.tray_floor + g.tray_lip_h - vertices[:, 2].min())
            for other_xy, other in placed:
                # A separating plane between the hulls permits side-by-side placement.
                # Otherwise release the new head above its neighbour and let gravity settle it.
                d = xy - other_xy
                if (vertices[:, :2] @ d).min() <= (other[:, :2] @ d).max():
                    height = max(height, other[:, 2].max() - vertices[:, 2].min())
            pos[2] += height + SPAWN_GAP
            vertices[:, 2] += height + SPAWN_GAP
            placed.append((xy, vertices))
        else:
            # Kinematic backends without collision meshes.
            pos[2] += g.tray_floor_at(float(np.linalg.norm(xy))) + self._radius[i] + PILE_LAYER_H * layer + SPAWN_GAP
        self._place(i, self.to_world(pos), self._world_quat(q))

    def _pile_slots(self, n: int) -> list[np.ndarray]:
        """Random non-overlapping (x', y', layer) slots on the front sector of the tray, in layers if needed."""
        g = self.cfg.geom
        ac = self.cfg.artichoke
        r0, r1 = max(g.pile_guide_radius + 0.045, ac.pile_r_min), g.tray_radius - 0.06
        front, half = math.radians(g.loading_angle_deg), math.radians(ac.pile_sector_deg)
        slots: list[np.ndarray] = []
        layer = 0
        while len(slots) < n and layer < 6:
            placed: list[tuple[float, float]] = []
            max_r2 = max((r1 - 0.035 * layer) ** 2, r0**2 + 1e-4)
            tries = 0
            while len(slots) + len(placed) < n and tries < 3000:
                tries += 1
                rr = math.sqrt(self.rng.uniform(r0**2, max_r2))
                aa = front + self.rng.uniform(-half, half)
                x, y = rr * math.cos(aa), rr * math.sin(aa)
                for u, v in placed:
                    dx, dy = x - u, y - v
                    distance = math.hypot(dx, dy)
                    if math.isclose(distance, PILE_SPACING):
                        # Preserve NumPy's rounding at the exact acceptance boundary.
                        distance = np.linalg.norm((dx, dy))
                    if distance < PILE_SPACING:
                        break
                else:
                    placed.append((x, y))
            slots.extend(np.array([x, y, layer]) for x, y in placed)
            layer += 1
        return slots
