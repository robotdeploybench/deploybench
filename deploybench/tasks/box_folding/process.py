"""Process of BoxFolding-v0 on any simulation backend (numpy only, no simulator).

The station is pull-driven: nothing moves unless the robot moves it. The process owns the task bookkeeping and
touches physics only through :class:`deploybench.sim.interface.SimBackend`, so the same rules run on MuJoCo or a
mock:

- one flat die-cut blank (the articulated box of ``models/objects/folding_box.py``: a free floor panel with six
  creases) lies on the bench. At reset, and again ``blank.gap_s`` after every blank left the bench, it is placed flat
  with a seeded jitter of position, yaw and of the resting angle of every crease (cardboard memory);
- the box generator's snap locks (an approximation of tabs and slots) are engaged by this process after every physics
  step through the backend (``folding_box.lock_rule``, latched; reset releases them);
- *folded*: the four walls (end_pos, end_neg, front, back) are within ``box.judge_tol`` of 90 degrees (the generator's
  pure judge, ``folding_box.judge_fold``), the floor lies on the bench (normal within ``floor_tilt_deg`` of vertical,
  centre within ``floor_z_tol`` of the bench top) and no robot body touches the box, held ``hold_s``. ``judge.target =
  "closed"`` also needs the lid horizontal and the tuck in (the video never closes the lid, so the default is
  ``"open"``). Only a locked, released box earns credit. Renewed contact or loss of the pose before
  operator removal withdraws that credit (``fold_lost``);
- assists, what a human would have to do (each ends the blank and brings a new one after ``gap_s``): *dropped* (on the
  floor for ``drop_recycle_s``), *strayed* (the centre outside the work area for ``stray_s``) and *timeout* (not folded
  within ``blank.timeout_s``).

Events follow ``docs/guide/development.md``; their times are machine time, 0 at the end of :meth:`reset`. ``n`` is the
index of the blank (0 for the first). Types: ``blank_new``, ``touch`` (a new robot contact episode, per arm),
``fold_started``, ``side_up`` / ``side_down`` (per wall), ``locked`` (a snap lock engaged), ``tucked``, ``folded``, ``closed``, ``fold_lost``,
``dropped``, ``strayed``, ``timeout``, ``blank_removed`` (``result``: folded, closed, dropped, strayed, timeout).
There is no termination and no implicit reset: the caller drives the session. Every clock is an integer step count.

Tool-assisted setup (``cfg.jig.enabled``): a new blank lies flat on the feeder's forks (every wall flat, a small
seeded scatter), ``jig.feed_s`` after the last box was taken away. *Folded* then also needs the box out of the jig:
its floor centre beyond the jig's base plate by ``jig.out_margin``, on the bench. Three more events mark the stages
of a blank: ``picked`` (the blank left the forks), ``seated`` (its floor lies on the jig's base plate, inside the
opening) and ``extracted`` (a seated box left the jig).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from deploybench.models.fixtures.box_folding_jig import DEFAULTS as JIG_DEFAULTS
from deploybench.models.objects.folding_box import FOLDED, HINGES, PANELS, WALLS, judge_fold, lock_rule, sample_pose
from deploybench.sim.interface import SimBackend
from deploybench.tasks.box_folding.config import BoxFoldingConfig

__all__ = ["CHECK_DT", "BoxFoldingProcess", "ProcessBindings", "Snapshot"]

Emit = Callable[[dict[str, Any]], None]

TUCK_ANGLE = 1.35  # rad: the ridge turned this far has the tab at the floor slot
CHECK_DT = 0.05  # s: judging and assist checks run at the env's 20 Hz control step
FLOOR_BELOW = -0.15  # m: lower than this (the bench top is z = 0) is the floor
_EPS = 1e-9
_UP = np.array([1.0, 0.0, 0.0, 0.0])


@dataclass(frozen=True)
class ProcessBindings:
    """What the scene builder resolves for the process: names in the compiled scene and world poses."""

    box: str  # the floor body of the box (free joint ``{box}_free``)
    panels: tuple[str, ...]  # body of every panel in ``PANELS`` order (floor first)
    creases: tuple[str, ...]  # hinge joint of every crease in ``HINGES`` order
    locks: tuple[str, ...]  # snap-lock equality of every crease in ``HINGES`` order
    blank: tuple[float, float, float]  # world centre of the blank at reset (on the bench top)
    park: tuple[float, float, float]  # where a removed box waits, hidden
    arm_of_body: dict[str, str]  # robot body name -> arm name or "robot" for the base
    leaves: tuple[str, ...] = ()  # bodies of the automatic leaves, hidden with the box
    # per side wall: (crease index, ridge body, inner body, ridge joint, inner joint, flat equality, rolled equality)
    sides: tuple[tuple[int, str, str, str, str, str, str], ...] = ()
    corners: tuple[tuple[str, int], ...] = ()  # corner joint and the index of its driving wall


@dataclass(frozen=True)
class Snapshot:
    """The box now (privileged state)."""

    pos: np.ndarray  # (3,) floor panel centre
    quat: np.ndarray  # (4,) floor panel orientation, wxyz
    panel_pos: np.ndarray  # (7, 3) centre of every panel (``PANELS`` order)
    panel_quat: np.ndarray  # (7, 4)
    angles: np.ndarray  # (6,) crease angles in ``HINGES`` order (rad)
    locked: np.ndarray  # (6,) snap locks engaged
    active: bool  # a blank is on the bench (False while waiting for the next one)
    tilt_deg: float  # angle between the floor's normal and +z
    on_bench: bool  # floor within ``floor_z_tol`` of the bench top and within ``floor_tilt_deg`` of flat
    walls_up: np.ndarray  # (4,) end_pos, end_neg, front, back within the judge tolerance of 90 degrees
    folded: bool
    closed: bool
    progress: float  # 0 (flat) .. 1 (closed), the generator's mean clipped crease angle
    touching: bool  # a robot body touches the box now


def _tilt_deg(quat: np.ndarray) -> float:
    w, x, y, z = quat
    nz = 1.0 - 2.0 * (x * x + y * y)  # z component of the floor's +z axis
    return math.degrees(math.acos(max(-1.0, min(1.0, nz))))


class BoxFoldingProcess:
    """Blank supply, locks, judging and assists of one station, on a :class:`SimBackend`.

    The caller applies the robot command, then calls :meth:`physics_step` once per physics step, in blocks of
    ``check_dt / backend.dt`` steps that start at reset (the env's control step), so the checks run before the
    physics of each control step. During release and retention, checks run before every physics step.
    """

    def __init__(
        self,
        cfg: BoxFoldingConfig,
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
        b = bindings
        if not (len(b.panels) == len(PANELS) and len(b.creases) == len(HINGES) and len(b.locks) == len(HINGES)):
            raise ValueError("bindings must name every panel, crease and lock of the folding box")
        self._panels = frozenset((*b.panels, *b.leaves)).union(body for side in b.sides for body in side[1:3])
        self._blank = np.asarray(b.blank, dtype=float)
        self._park = np.asarray(b.park, dtype=float)
        self._jig = bool(cfg.jig.enabled)
        lay = cfg.layout
        self._jig_xy = np.array([lay.jig_x, lay.jig_y])
        self._jig_half = np.array([cfg.box.floor_l, cfg.box.floor_w]) / 2  # half size of the jig's opening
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
    def failed_blanks(self) -> int:
        """Blanks that required operator intervention."""
        return sum(self._stats[key] for key in ("dropped", "strayed", "timeout"))

    @property
    def retained_folds(self) -> int:
        """Completed folds after removal. A fold still on the bench can lose credit."""
        return self._stats["blanks"] - int(self._present) - self.failed_blanks

    @property
    def active(self) -> bool:
        """A blank is on the bench (False while the operator is bringing the next one)."""
        return self._present

    def snapshot(self) -> Snapshot:
        return self._snapshot()

    # ----------------------------------------------------------------- session

    def reset(self, rng: np.random.Generator | int) -> None:
        """Explicit reset: locks released, one blank placed flat with seeded jitter, settled, clock at 0."""
        self._init_state(np.random.default_rng(rng))
        self._release_all()
        self._new_blank(0.0)
        if self.cfg.blank.settle_steps > 0:
            self.backend.step(self.cfg.blank.settle_steps)

    def physics_step(self) -> None:
        """Advance one physics step: locks and periodic checks, then physics."""
        if self._present:
            self._update_locks()
        # A brief regrasp between control samples breaks the continuous release requirement.
        if self._steps % self._check_every == 0 or (self._present and not math.isnan(self._folded_since)):
            self._checks(self.time)
        self.backend.step(1)
        self._steps += 1
        if self._present and not self._pierced and self.backend.name == "steel":
            self._check_penetration()
        # A session can stop at this boundary without calling physics_step again.
        # Check any outstanding credit against the last solved contact and pose.
        if self._steps % self._check_every == 0 and self._present and not math.isnan(self._done_at):
            self._judge(self._snapshot(), self.time)

    def finalize(self) -> list[dict[str, Any]]:
        """Events still open at the end of the session (none: every judgment is immediate)."""
        return []

    # ----------------------------------------------------------------- internals

    def _init_state(self, rng: np.random.Generator) -> None:
        self.rng = rng
        self._steps = 0
        self._present = False
        self._n = -1  # index of the current blank
        self._next_at = 0.0  # time the next blank arrives while none is present
        self._locked = dict.fromkeys(HINGES, False)
        self._refresh_lock_candidates()
        self._reset_blank_state()
        self._stats = dict.fromkeys(
            ("blanks", "touches", "folded", "closed", "dropped", "strayed", "timeout", "locked", "side_up"), 0
        )

    def _reset_blank_state(self) -> None:
        self._milestones: set[str] = set()
        self._pierced = False
        self._born = 0.0
        self._started = False
        self._init = np.zeros(len(HINGES))  # crease angles when the blank was put down
        self._up = dict.fromkeys(WALLS, False)
        self._folded_since = math.nan
        self._done_at = math.nan  # time the folded box is taken away
        self._done_result = ""
        self._floor_since = math.nan
        self._stray_since = math.nan
        self._last_touch = {}  # arm -> time of its last contact
        self._touches = 0  # touch episodes on this blank
        self._stages: set[str] = set()  # jig setup: picked / seated / extracted already reported for this blank

    def _release_all(self) -> None:
        for name in self.bindings.locks:
            self.backend.set_equality_active(name, False)
        self._locked = dict.fromkeys(HINGES, False)
        self._refresh_lock_candidates()

    def _hide(self, hidden: bool) -> None:
        for body in (*self.bindings.panels, *self.bindings.leaves):
            self.backend.set_body_visible(body, not hidden)

    def _new_blank(self, t: float, *, announce: bool = True) -> None:
        """Place a flat blank with a seeded jitter (position, yaw, resting crease angles) and release the locks."""
        c, p, j = self.cfg.blank, self.cfg.box, self.cfg.jig
        self._n += 1
        pose = sample_pose(
            int(self.rng.integers(0, 2**31 - 1)),
            p,
            xy_range=j.feed_jitter_xy if self._jig else c.jitter_xy,
            yaw_range=math.radians(j.feed_jitter_yaw_deg if self._jig else c.jitter_yaw_deg),
            video_start=c.video_start and not self._jig,  # the feeder presents a flat blank
        )
        self._release_all()
        self._flatten_sides()
        be, b = self.backend, self.bindings
        be.set_body_pose(
            b.box,
            [self._blank[0] + pose.x, self._blank[1] + pose.y, self._blank[2] + p.board_t / 2 + 0.0005],
            [math.cos(pose.yaw / 2), 0.0, 0.0, math.sin(pose.yaw / 2)],
        )
        for joint, angle in zip(b.creases, pose.angles, strict=True):
            be.set_joint_state(joint, angle, 0.0)
        # Coupled corner joints carry real board inertia. Initializing a pre-creased
        # blank with flat followers would kick both standing walls open on the first step.
        for joint, wall in b.corners:
            be.set_joint_state(joint, pose.angles[wall], 0.0)
        self._hide(False)
        self._present = True
        self._reset_blank_state()
        self._init = np.array(pose.angles)
        self._up = {
            w: abs(pose.angles[HINGES.index(w)] - math.pi / 2) <= p.judge_tol for w in WALLS
        }  # up from the start
        self._born = t
        self._stats["blanks"] += 1
        if announce:
            self.emit({"type": "blank_new", "t": t, "n": self._n, "x": pose.x, "y": pose.y, "yaw": pose.yaw})

    def _remove_blank(self, t: float, result: str) -> None:
        """The operator takes the box away: park it hidden, flat and unlocked; the next one comes ``gap_s`` later."""
        be, b = self.backend, self.bindings
        self.emit({"type": "blank_removed", "t": t, "n": self._n, "result": result})
        self._release_all()
        be.set_body_pose(b.box, self._park, _UP)
        for joint in b.creases:
            be.set_joint_state(joint, 0.0, 0.0)
        for joint, _ in b.corners:
            be.set_joint_state(joint, 0.0, 0.0)
        self._flatten_sides()
        self._hide(True)
        self._present = False
        self._next_at = t + (self.cfg.jig.feed_s if self._jig else self.cfg.blank.gap_s)

    def _flatten_sides(self) -> None:
        """A new blank: ridge and inner leaf of both side walls flat and held, their locks open."""
        self._released: set[int] = set()
        self._tucked: set[int] = set()
        for _, _, _, ridge, inner, flat, rolled in self.bindings.sides:
            self.backend.set_equality_active(rolled, False)
            self.backend.set_equality_active(flat, True)
            self.backend.set_joint_state(ridge, 0.0, 0.0)
            self.backend.set_joint_state(inner, 0.0, 0.0)

    def _side_leaves(self) -> None:
        """A side wall locked up and released frees its inner leaf; a gripper must push that leaf over; its lock (the
        tab in the floor slot) engages once it is far enough."""
        for crease, ridge_body, inner_body, ridge, _, flat, rolled in self.bindings.sides:
            if crease in self._tucked or not self._locked[HINGES[crease]]:
                continue
            if crease not in self._released:
                robot = set(self.bindings.arm_of_body)
                mine = {ridge_body, inner_body, self.bindings.panels[PANELS.index(HINGES[crease])]}
                if any((a in mine and b in robot) or (b in mine and a in robot) for a, b in self.backend.contacts()):
                    continue
                self.backend.set_equality_active(flat, False)
                self._released.add(crease)
            elif self.backend.joint_position(ridge) >= TUCK_ANGLE:
                self.backend.set_equality_active(rolled, True)
                self._tucked.add(crease)
                self.emit({"type": "tucked", "t": self.time, "n": self._n, "panel": HINGES[crease]})

    def _read(self) -> tuple[np.ndarray, np.ndarray]:
        angles = np.array([self.backend.joint_position(j) for j in self.bindings.creases])
        locked = np.array([self.backend.equality_active(name) for name in self.bindings.locks])
        return angles, locked

    def _refresh_lock_candidates(self) -> None:
        """Creases that can trigger a cascade with the current latches.

        Every rule needs its own crease near FOLDED. Asking the rule with all
        creases folded gives a superset of possible triggers until a latch changes.
        """
        possible = lock_rule(dict.fromkeys(HINGES, FOLDED), self._locked, 0.0)
        self._lock_candidates = tuple(
            joint for h, joint in zip(HINGES, self.bindings.creases, strict=True) if possible[h] and not self._locked[h]
        )

    def _update_locks(self) -> None:
        """Engage (latch) every snap lock whose rule is met (``folding_box.lock_rule``); cascades in one call."""
        tol = self.cfg.box.lock_tol
        for joint in self._lock_candidates:
            if abs(self.backend.joint_position(joint) - FOLDED) <= tol:
                break
        else:
            return
        angles = {h: self.backend.joint_position(j) for h, j in zip(HINGES, self.bindings.creases, strict=True)}
        for _ in range(3):
            changed = False
            for h, ok in lock_rule(angles, self._locked, tol).items():
                if ok and not self._locked[h]:
                    self.backend.set_equality_active(self.bindings.locks[HINGES.index(h)], True)
                    self._locked[h] = True
                    changed = True
                    self._stats["locked"] += 1
                    self.emit({"type": "locked", "t": self.time, "n": self._n, "panel": h})
            if not changed:
                break
            self._refresh_lock_candidates()

    def _touching_arms(self) -> set[str]:
        """Arms whose bodies touch a panel of the box now."""
        panels = self._panels
        arms = self.bindings.arm_of_body
        out = set()
        for a, b in self.backend.contacts():
            if a in panels and b in arms:
                out.add(arms[b])
            elif b in panels and a in arms:
                out.add(arms[a])
        return out

    def _snapshot(self, touching: bool | None = None) -> Snapshot:
        b, j = self.bindings, self.cfg.judge
        pos, quat = self.backend.body_poses(b.panels)
        angles, locked = self._read()
        verdict = judge_fold(angles, self.cfg.box.judge_tol)
        tilt = _tilt_deg(quat[0])
        on_bench = bool(
            self._present
            and abs(pos[0, 0]) <= j.stray_half_x
            and abs(pos[0, 1]) <= j.stray_half_y
            and tilt <= j.floor_tilt_deg
            and abs(float(pos[0][2]) - self.cfg.box.board_t / 2) <= j.floor_z_tol
        )
        if touching is None:
            touching = self._present and bool(self._touching_arms())
        return Snapshot(
            pos[0].copy(),
            quat[0].copy(),
            pos.copy(),
            quat.copy(),
            angles,
            locked,
            self._present,
            tilt,
            on_bench,
            np.array(verdict.walls_up),
            verdict.folded,
            verdict.closed,
            verdict.progress,
            touching,
        )

    def _checks(self, t: float) -> None:
        if not self._present:
            if t >= self._next_at - _EPS:
                self._new_blank(t)
            return
        self._side_leaves()
        arms = self._touching_arms()
        snap = self._snapshot(touching=bool(arms))
        self._touch(arms, t)
        self._progress(snap, t)
        if self._jig:
            self._jig_stages(snap, t)
            self._record_milestones(snap)
        if self._assist(snap, t):
            return
        self._judge(snap, t)

    def _touch(self, arms: set[str], t: float) -> None:
        gap = self.cfg.judge.touch_gap_s
        for arm in sorted(arms):
            last = self._last_touch.get(arm)
            if last is None or t - last > gap + _EPS:
                self._stats["touches"] += 1
                self._touches += 1
                self.emit({"type": "touch", "t": t, "n": self._n, "arm": arm})
            self._last_touch[arm] = t

    def _progress(self, snap: Snapshot, t: float) -> None:
        j = self.cfg.judge
        if not self._started and float((snap.angles - self._init).max()) >= j.start_rad:
            self._started = True
            self.emit({"type": "fold_started", "t": t, "n": self._n})
        for k, wall in enumerate(WALLS):
            angle = float(snap.angles[HINGES.index(wall)])
            if not self._up[wall] and snap.walls_up[k]:
                self._up[wall] = True
                self._stats["side_up"] += 1
                self.emit({"type": "side_up", "t": t, "n": self._n, "panel": wall})
            elif self._up[wall] and angle < j.down_rad:
                self._up[wall] = False
                self.emit({"type": "side_down", "t": t, "n": self._n, "panel": wall})

    def _in_jig(self, pos: np.ndarray, margin: float) -> bool:
        """The floor centre is over the jig's opening grown by ``margin`` (m) all round."""
        return bool(np.all(np.abs(pos[:2] - self._jig_xy) <= self._jig_half + margin))

    def _out_of_jig(self, pos: np.ndarray) -> bool:
        return not self._in_jig(pos, JIG_DEFAULTS["base_margin"] + self.cfg.jig.out_margin)

    def _jig_stages(self, snap: Snapshot, t: float) -> None:
        """Jig setup: report once per blank that it left the feeder, sat down in the jig and came out of it."""
        j, pos = self.cfg.jig, snap.pos
        seat = j.base_h + self.cfg.box.board_t / 2
        for stage, ok in (
            ("picked", float(np.linalg.norm(pos - (self._blank + [0, 0, self.cfg.box.board_t / 2]))) > 0.04),
            (
                "seated",
                "picked" in self._stages
                and np.all(np.abs(pos[:2] - self._jig_xy) <= j.clearance + j.seat_tol)
                and snap.locked[: len(WALLS)].all()
                and abs(float(pos[2]) - seat) <= j.seat_tol
                and snap.tilt_deg <= self.cfg.judge.floor_tilt_deg,
            ),
            ("extracted", "seated" in self._stages and self._out_of_jig(pos)),
        ):
            if ok and stage not in self._stages:
                self._stages.add(stage)
                self.emit({"type": stage, "t": t, "n": self._n, "after_s": round(t - self._born, 3)})

    def _record_milestones(self, snap: Snapshot) -> None:
        """One credit per physical milestone, retained even after a failed extraction."""
        seen = self._milestones
        # The native picked event also fires for a blank knocked off the feeder.
        if snap.touching and snap.pos[2] >= self._blank[2] + self.cfg.box.board_t / 2 + 0.010:
            seen.add("pickup")
        if "seated" in self._stages:
            seen.update(("pickup", "seat"))
        if "extracted" in self._stages:
            seen.add("extract")
        for i, wall in enumerate(WALLS):
            if snap.locked[i]:
                seen.add(f"wall/{wall}")
        for crease, _, _, ridge, inner, _, rolled in self.bindings.sides:
            if crease in self._tucked and self.backend.equality_active(rolled) and self._at_fold(ridge, inner):
                seen.add(f"tuck/{crease}")
        for joint, wall in self.bindings.corners:
            if snap.locked[wall] and self._at_fold(joint):
                seen.add(f"corner/{joint}")

    def _at_fold(self, *joints: str) -> bool:
        return all(abs(self.backend.joint_position(j) - FOLDED) <= self.cfg.box.judge_tol for j in joints)

    @property
    def milestones(self) -> list[str]:
        return sorted(self._milestones)

    def _assist(self, snap: Snapshot, t: float) -> bool:
        """Dropped, strayed, timeout: end the blank (the operator resets it). True when it ended."""
        j, c = self.cfg.judge, self.cfg.blank
        x, y, z = (float(v) for v in snap.pos)
        for flag, attr, delay, kind in (
            (z < FLOOR_BELOW, "_floor_since", j.drop_recycle_s, "dropped"),
            (
                abs(x - 0.0) > j.stray_half_x or abs(y - 0.0) > j.stray_half_y,
                "_stray_since",
                j.stray_s,
                "strayed",
            ),
        ):
            since = getattr(self, attr)
            if not flag:
                setattr(self, attr, math.nan)
            elif math.isnan(since):
                setattr(self, attr, t)
            elif t - since >= delay - _EPS:
                return self._end(t, kind)
        if math.isnan(self._done_at) and t - self._born >= c.timeout_s - _EPS:
            return self._end(t, "timeout")
        return False

    def _end(self, t: float, kind: str) -> bool:
        self._stats[kind] += 1
        self.emit({"type": kind, "t": t, "n": self._n, "after_s": round(t - self._born, 3)})
        self._remove_blank(t, kind)
        return True

    def _check_penetration(self) -> None:
        """Disqualify a blank if a robot crosses the full board thickness, even briefly."""
        arms = self.bindings.arm_of_body
        for (a, b), depth, _ in self.backend.contact_metrics():
            if depth < self.cfg.box.board_t:
                continue
            if (a in arms and b in self._panels) or (b in arms and a in self._panels):
                self._pierced = True
                self.emit(dict(type="board_penetration", n=self._n, t=self.time, bodies=[a, b], depth_m=depth))
                return

    def _eligible(self, snap: Snapshot) -> bool:
        """Test live geometry as well as the historical latch events."""
        if (
            self._pierced
            or not snap.on_bench
            or snap.touching
            or not snap.folded
            or not snap.locked[: len(WALLS)].all()
        ):
            return False
        if self._jig and ("extracted" not in self._stages or not self._out_of_jig(snap.pos)):
            return False
        if self.cfg.judge.target == "closed" and not (snap.closed and snap.locked.all()):
            return False
        for crease, _, _, ridge, inner, _, rolled in self.bindings.sides:
            if crease not in self._tucked or not self.backend.equality_active(rolled):
                return False
            if not self._at_fold(ridge, inner):
                return False
        return all(
            abs(self.backend.joint_position(joint) - FOLDED) <= self.cfg.box.judge_tol
            for joint, _ in self.bindings.corners
        )

    def _judge(self, snap: Snapshot, t: float) -> None:
        j = self.cfg.judge
        if not self._eligible(snap):
            self._folded_since = math.nan
            if not math.isnan(self._done_at):
                self.emit({"type": "fold_lost", "t": t, "n": self._n, "result": self._done_result})
                self._stats["folded"] -= 1
                if self._done_result == "closed":
                    self._stats["closed"] -= 1
                self._done_at = math.nan
                self._done_result = ""
            return
        if not math.isnan(self._done_at):
            if t >= self._done_at - _EPS:
                self._remove_blank(t, self._done_result)
            return
        if math.isnan(self._folded_since):
            self._folded_since = t
        if t - self._folded_since >= j.hold_s - _EPS:
            kinds = ("folded", "closed") if j.target == "closed" else ("folded",)
            for kind in kinds:
                self._stats[kind] += 1
                self.emit(
                    {"type": kind, "t": t, "n": self._n, "after_s": round(t - self._born, 3), "touches": self._touches}
                )
            self._done_at, self._done_result = t + j.remove_s, kinds[-1]
