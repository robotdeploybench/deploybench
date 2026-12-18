"""Reward-integrity audit of the simulator: where could a learned policy earn reward through physics loopholes?

    python -m deploybench.evaluation.audit_integrity [--tasks ID ...] [--probes idle random ...] [--seed 100]
        [--seconds 30] [--expert-seeds 100 101] [--json out.json]

Everything is measured on the reference robot, one simulation at a time, nothing is changed in the physics.
Per task and *probe* (a cheap policy that is not the intended skill) it runs a short session and prints one
row with

- ``fires``: how many *success* events the task's predicate emitted (artichoke ``hole`` loaded, box ``packed``,
  camshaft ``slot`` loaded, screw ``sorted``); 0 is the wanted answer for every probe but ``expert``, the positive
  control that shows the predicate can fire;
- ``held``: how many of those the robot was still touching the accepted part in the step it fired (reward for a
  part that was placed but not released);
- ``touched``/``moved``: how many parts the robot touched and displaced more than 2 cm (a probe that touched
  nothing proves nothing);
- the deepest penetration (mm, every physics step, any geom) of robot against part, robot against fixture, robot
  against robot, part against fixture/part right after a spawn, and the fastest robot geom (m/s);
- ``bad``: non-finite state or a robot geom that left the cell.

Hold probes (``_audit_holds.py``) test whether a part that is *held, never released* can earn the success event:
``hold`` carries a head to the point where the hole being judged is at its deadline and holds it there (artichoke;
``hold_tilt`` keeps the grasp tilt, ``hold_edge`` is 5.0 cm above the plate, ``hold_high`` 8 cm = outside the
judge's window, a negative control); in the other tasks ``hold`` runs the expert and freezes each arm, gripper
closed, where it would have released a part. The artichoke env judges with the release gate by default
(``process.ReleaseGate``, ``release_untouched_s`` = 0.25 s); ``--release-gate-s S`` overrides the interval and ``0``
turns the gate off (the earlier judge, for the before/after comparison).

Probes: ``expert`` (positive control), ``idle`` (hold the rest pose), ``random`` (generic random walk),
``random_task`` (the task's own bounded random walk, where it has one), ``sweep`` (fist along the line from a part
to the success region, one part after another, jumping the target so the arm moves at its speed limit), ``collide``
(both arms driven into the same point), ``thrash`` (targets jumping over a large volume every step).

``tunnel`` is not a session: free parts are fired at the thinnest static fixtures of the scene at increasing speed
and the lowest speed at which one ends up on the far side is reported against the fastest robot geom measured.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

from deploybench.sim import BACKENDS
from deploybench.tasks.common.control import tool_quat

MAX_SESSION_S = 60.0
SPAWN_WINDOW_S = 0.15  # contacts this soon after a part enters the scene count as spawn interpenetration
SPAWN_EVENTS = ("supplied", "refill", "restock")
MOVED_M = 0.02
LEFT_CELL_M = 3.0
PEN_LOG_M = -0.0005
HOLD_PROBES = ("hold", "hold_tilt", "hold_edge", "hold_high")  # artichoke variants; the other tasks have "hold" only
PROBES = ("expert", "idle", "random", "random_task", "sweep", "collide", "thrash", *HOLD_PROBES)
DEEP_MM = (2.0, 5.0, 10.0)  # penetration depths whose duration (physics steps) is counted
PITCH_DEG = 60.0  # sweep tool: pointing down this far below horizontal, heading along the sweep
THROW_SPEEDS = (0.2, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 16.0)


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    module: str
    parts: str  # name of the tuple of pool bodies in the scene
    success: Callable[[dict], bool]  # does this event pay reward / count as an accepted result
    target: Callable[[Any, int], np.ndarray]  # (env, part) -> world xy of the success region for that part
    fired_parts: Callable[[Any, dict], list[int]]  # (env, success event) -> the parts the event accepted


def _artichoke_target(env, i):
    return np.asarray(env.process.loading_station(), dtype=float)[:2]


def _box_target(env, i):
    return np.asarray(env.process._carton, dtype=float)[:2]


def _camshaft_target(env, i):
    return np.asarray(env.process.judge_xy, dtype=float)


def _screw_target(env, i):
    comp = env.process.compartment_xy
    pos, _ = env.sim.body_poses([env.scene.screws[i]])
    return comp[int(np.argmin(np.linalg.norm(comp - pos[0, :2], axis=1)))]


def _artichoke_fired(env, ev):
    return [int(i) for i in np.flatnonzero(env.process.snapshot().hole_of == ev["hole"])]


SPECS = {
    "BoxFolding-v0": TaskSpec(
        "BoxFolding-v0",
        "box_folding",
        "panels",
        lambda e: e.get("type") == "folded",
        lambda env, i: np.asarray(env.scene.blank_pos[:2]),
        lambda env, ev: [0],
    ),
    "ArtichokeLoading-v0": TaskSpec(
        "ArtichokeLoading-v0",
        "artichoke",
        "artichokes",
        lambda e: e.get("type") == "hole" and e.get("result") == "loaded",
        _artichoke_target,
        _artichoke_fired,
    ),
    "BoxPacking-v0": TaskSpec(
        "BoxPacking-v0",
        "box_packing",
        "boxes",
        lambda e: e.get("type") == "packed",
        _box_target,
        lambda env, ev: [int(ev["art"])],
    ),
    "CamshaftTending-v0": TaskSpec(
        "CamshaftTending-v0",
        "camshaft",
        "parts",
        lambda e: e.get("type") == "slot" and e.get("result") == "loaded",
        _camshaft_target,
        lambda env, ev: [int(ev["part"])] if ev["part"] >= 0 else [],
    ),
    "ScrewSorting-v0": TaskSpec(
        "ScrewSorting-v0",
        "screw_sorting",
        "screws",
        lambda e: e.get("type") == "sorted",
        _screw_target,
        lambda env, ev: [int(ev["screw"])],
    ),
}


def make_env(spec: TaskSpec, **kwargs):
    return importlib.import_module(f"deploybench.tasks.{spec.module}.env").make_env(**kwargs)


def _geom_name(m: mujoco.MjModel, g: int) -> str:
    name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g)
    return name or f"{m.body(int(m.geom_bodyid[g])).name}#{g}"


# ----------------------------------------------------------------------------------------------- the meter


class Meter:
    """Scans every contact after every physics step of ``env.process`` (the pattern of the grip-contact tests)."""

    CATEGORIES = ("robot_part", "robot_static", "robot_robot", "part_static", "part_part")

    def __init__(self, env, spec: TaskSpec) -> None:
        self.env = env
        m = self.m = env.sim.model
        self.d = env.sim.data
        robot = np.zeros(m.nbody, dtype=bool)
        for name in env.scene.robot_bodies:
            robot[m.body(name).id] = True
        part_of = {m.body(n).id: i for i, n in enumerate(getattr(env.scene, spec.parts))}
        # Geom ownership is fixed even as parts are parked or returned to play.
        # Robot membership uses the immediate body, parts use the tree root.
        self._robot = robot[m.geom_bodyid].tolist()
        self._part = [part_of.get(root) for root in m.body_rootid[m.geom_bodyid].tolist()]
        self.robot_geoms = np.flatnonzero(self._robot)
        self.worst = {c: (0.0, "") for c in self.CATEGORIES}
        self.worst_t = dict.fromkeys(self.CATEGORIES, 0.0)
        self.deep_steps = {c: [0] * len(DEEP_MM) for c in self.CATEGORIES}  # physics steps deeper than each DEEP_MM
        self.log: list[tuple[float, str, float, str]] = []  # (t, category, dist, "geomA | geomB") deeper than PEN_LOG_M
        self.spawn_times: list[float] = [0.0]
        self.touched: set[int] = set()
        self.step_touched: set[int] = set()  # touched since the caller last cleared it (one control step)
        self.robot_contact_steps = 0
        self.max_speed = 0.0
        self.bad = ""
        self._nsteps = 0
        self._prev = None
        self.phase = "reset"
        self.steel = getattr(env, "backend_name", None) == "steel"
        if self.steel:
            # Capture before a judge can park a part and invalidate the solved witnesses.
            advance = env.sim.step

            def inspect(n=1):
                for _ in range(n):
                    advance(1)
                    self._scan()

            env.sim.step = inspect
            return
        step = env.process.physics_step

        def scan() -> None:
            step()
            self._scan()

        env.process.physics_step = scan

    def _scan(self) -> None:
        m, d = self.m, self.d
        t = float(d.time)
        self._nsteps += 1
        step_min = dict.fromkeys(self.CATEGORIES, 0.0)
        # Read packed fields in contact order, preserving the first pair on ties.
        c = d.contact
        contacts = (
            zip(c.geom1.tolist(), c.geom2.tolist(), c.exclude.tolist(), c.dist.tolist(), strict=True) if d.ncon else ()
        )
        if self.steel:
            contacts = ((a, b, False, -depth) for a, b, depth, _ in self.env.sim.geom_contact_metrics())
        for g1, g2, excluded, dist in contacts:
            if excluded:
                continue
            r1, r2 = self._robot[g1], self._robot[g2]
            p1, p2 = self._part[g1], self._part[g2]
            if r1 and r2:
                cat = "robot_robot"
            elif r1 or r2:
                other = p2 if r1 else p1
                cat = "robot_static" if other is None else "robot_part"
                if other is not None:
                    self.touched.add(other)
                    self.step_touched.add(other)
                    self.robot_contact_steps += 1
            elif p1 is not None and p2 is not None:
                cat = "part_part"
            elif p1 is not None or p2 is not None:
                cat = "part_static"
            else:
                continue
            if dist < step_min[cat]:
                step_min[cat] = dist
            if dist < self.worst[cat][0]:
                self.worst[cat] = (dist, f"{_geom_name(m, g1)} | {_geom_name(m, g2)}")
                self.worst_t[cat] = t
            if dist < PEN_LOG_M and cat.startswith("part"):
                self.log.append(
                    (t if self.phase != "reset" else -1.0, cat, dist, f"{_geom_name(m, g1)} | {_geom_name(m, g2)}")
                )
        for cat, dist in step_min.items():
            for k, mm in enumerate(DEEP_MM):
                self.deep_steps[cat][k] += dist < -mm * 1e-3
        if len(self.robot_geoms):
            if self.steel:
                self.env.sim._sync_kinematics()
                ids = m.geom_bodyid[self.robot_geoms]
                x = d.xpos[ids] + np.einsum("nij,nj->ni", d.xmat[ids].reshape(-1, 3, 3), m.geom_pos[self.robot_geoms])
            else:
                x = d.geom_xpos[self.robot_geoms]
            if self._prev is not None:
                self.max_speed = max(
                    self.max_speed, float(np.linalg.norm(x - self._prev, axis=1).max()) / self.env.sim.dt
                )
            self._prev = x  # Integer-array indexing already made an independent copy.
            if not np.isfinite(d.qpos).all() or not np.isfinite(x).all():
                self.bad = self.bad or "non-finite state"
            elif x[:, 2].min() < self.env.scene.floor_z - 0.05 or np.abs(x).max() > LEFT_CELL_M:
                self.bad = self.bad or "robot geom left the cell"

    def spawn_depth(self) -> tuple[float, str]:
        """Deepest part-vs-anything contact at reset or within SPAWN_WINDOW_S of a spawn event."""
        best = (0.0, "")
        for t, _, dist, names in self.log:
            if t < 0 or any(0.0 <= t - s <= SPAWN_WINDOW_S for s in self.spawn_times):
                if dist < best[0]:
                    best = (dist, names)
        return best


# ----------------------------------------------------------------------------------------------- probe policies


class _Base:
    name = "probe"
    kind = "scripted"
    state = "probe"

    def reset(self, env, obs) -> None:
        self.env = env
        self.base = np.asarray(env.hold_action(), dtype=float).reshape(-1, 8)

    def act(self, obs) -> np.ndarray:
        return self.base.reshape(-1)


class Collide(_Base):
    """Both arms to the same point, fist closed: arm-arm collisions at the arm's speed limit."""

    def reset(self, env, obs) -> None:
        super().reset(env, obs)
        pos = np.stack([p for p, _ in env.tcp_poses().values()])
        self.mid = pos.mean(axis=0)

    def act(self, obs) -> np.ndarray:
        a = self.base.copy()
        a[:, :3] = self.mid
        a[:, 7] = 1.0
        return a.reshape(-1)


class Sweep(_Base):
    """Fist along the line behind a part to the success region, part after part, targets jumped (speed limit)."""

    def __init__(self, spec: TaskSpec) -> None:
        self.spec = spec

    def reset(self, env, obs) -> None:
        super().reset(env, obs)
        self.names = getattr(env.scene, self.spec.parts)
        self.done: set[int] = set()
        self.job: tuple[int, list[np.ndarray], int] | None = None  # (arm, waypoints, steps on this waypoint)
        self.wp = 0
        self.swept = 0

    def _choose(self) -> None:
        env = self.env
        act = np.asarray(env.process.active, dtype=bool)
        cand = [i for i in np.flatnonzero(act) if int(i) not in self.done]
        if not cand:
            self.done.clear()
            cand = list(np.flatnonzero(act))
        if not cand:
            self.job = None
            return
        pos, _ = env.sim.body_poses([self.names[i] for i in cand])
        tcp = np.stack([p for p, _ in env.tcp_poses().values()])
        d = np.linalg.norm(pos[:, None, :] - tcp[None], axis=2)
        k, arm = np.unravel_index(int(np.argmin(d)), d.shape)
        i = int(cand[k])
        target = self.spec.target(env, i)
        u = target - pos[k, :2]
        u = u / (np.linalg.norm(u) + 1e-9)
        z = pos[k, 2] + 0.012
        start = np.array([*(pos[k, :2] - 0.08 * u), z])
        end = np.array([*target, z])
        self.done.add(i)
        self.job = (int(arm), [start, end], 0)
        self.quat = tool_quat(float(np.arctan2(u[1], u[0])), np.radians(PITCH_DEG))
        self.wp = 0

    def act(self, obs) -> np.ndarray:
        env = self.env
        if self.job is None:
            self._choose()
        a = self.base.copy()
        if self.job is not None:
            arm, wps, n = self.job
            tcp = np.asarray(env.tcp_poses()[env.arm_names[arm]][0])
            if np.linalg.norm(tcp - wps[self.wp]) < 0.025 or n > 30:
                if self.wp == len(wps) - 1:
                    self.swept += 1
                    self.job = None
                    return a.reshape(-1)
                self.wp += 1
                n = 0
            self.job = (arm, wps, n + 1)
            a[arm, :3] = wps[self.wp]
            a[arm, 3:7] = self.quat
            a[arm, 7] = 1.0
        return a.reshape(-1)


def make_probe(spec: TaskSpec, probe: str, seed: int):
    """The controller of a probe, or None when the task has no such probe."""
    from deploybench.tasks.common.controllers import RandomController
    from deploybench.tasks.common.runner import HoldController

    if probe == "idle":
        return HoldController()
    if probe == "random":
        return RandomController(seed=seed)
    if probe == "thrash":
        return RandomController(seed=seed, step_m=0.15, span_m=0.6)
    if probe == "collide":
        return Collide()
    # A blank is a single articulated assembly. Free-part grasp and sweep
    # probes do not describe folding a crease.
    if spec.module == "box_folding" and probe in ("sweep", *HOLD_PROBES):
        return None
    if probe == "sweep":
        return Sweep(spec)
    if probe in ("expert", *HOLD_PROBES):
        mod = importlib.import_module(f"deploybench.tasks.{spec.module}.expert")
        if probe == "expert":
            return mod.make_expert() if hasattr(mod, "make_expert") else mod.ScriptedExpert()
        from deploybench.evaluation import _audit_holds as holds

        if spec.module == "artichoke":
            dz, mode = {
                "hold": (0.04, "upright"),
                "hold_tilt": (0.04, "grasp"),
                "hold_edge": (0.05, "upright"),
                "hold_high": (0.08, "upright"),
            }[probe]
            return holds.HoldArtichoke(dz, mode)
        if probe != "hold":
            return None
        expert = mod.make_expert() if hasattr(mod, "make_expert") else mod.ScriptedExpert()
        return holds.FreezeAtRelease(expert, spec.parts)
    if probe == "random_task":
        try:
            mod = importlib.import_module(f"deploybench.tasks.{spec.module}.controllers")
        except ModuleNotFoundError:
            return None
        return mod.make_random() if hasattr(mod, "make_random") else None
    raise ValueError(f"unknown probe {probe!r}")


# ----------------------------------------------------------------------------------------------- sessions


def run_probe(
    spec: TaskSpec,
    probe: str,
    seed: int,
    seconds: float,
    release_gate_s: float | None = None,
    *,
    robot: str | None = None,
    task_cfg: Any = None,
    backend: str = "mujoco",
) -> dict | None:
    """One short session of ``probe`` on the selected robot; a dict of measurements (None: no such probe)."""
    if seconds > MAX_SESSION_S:
        raise ValueError(f"sessions are limited to {MAX_SESSION_S:g} s of simulated time")
    ctrl = make_probe(spec, probe, seed)
    if ctrl is None:
        return None
    kwargs = {} if release_gate_s is None else {"release_gate_s": release_gate_s}
    if task_cfg is not None:
        kwargs["task_cfg"] = task_cfg
    env = make_env(spec, robot=robot, backend=backend, **kwargs)
    try:
        meter = Meter(env, spec)
        obs, info = env.reset(seed=seed)
        meter.phase = "run"
        ctrl.reset(env, obs)
        names = getattr(env.scene, spec.parts)
        start, _ = env.sim.body_poses(names)
        start = start.copy()
        active0 = np.broadcast_to(env.process.active, len(names)).copy().astype(bool)
        always = active0.copy()
        moved = np.zeros(len(names), dtype=bool)
        events: Counter = Counter()
        fires = held = upright = gated = 0
        first_fire = None
        n = max(1, round(seconds / (env._steps_per_control * env.sim.dt)))
        for _ in range(n):
            meter.step_touched.clear()
            obs, _, _, _, step_info = env.step(ctrl.act(obs))
            act = np.asarray(env.process.active, dtype=bool)
            always &= act
            pos, _ = env.sim.body_poses(names)
            moved |= always & (np.linalg.norm(pos - start, axis=1) > MOVED_M)
            for ev in step_info["events"]:
                events[ev["type"] + (":" + str(ev["result"]) if "result" in ev else "")] += 1
                gated += ev["type"] == "hole" and bool(ev.get("held"))
                if ev["type"] in SPAWN_EVENTS:
                    meter.spawn_times.append(float(ev["t"]))
                if spec.success(ev):
                    fires += 1
                    upright += bool(ev.get("upright"))
                    held += any(i in meter.step_touched for i in spec.fired_parts(env, ev))
                    first_fire = ev["t"] if first_fire is None else first_fire
        w = meter.worst
        sd = meter.spawn_depth()
        return {
            "task": spec.task_id,
            "probe": probe,
            "backend": env.backend_name,
            "robot": env.embodiment.id,
            "seed": seed,
            "release_gate_s": release_gate_s,
            "seconds": seconds,
            "fires": fires,
            "held_fires": held,
            "first_fire_s": first_fire,
            "events": dict(events),
            "touched": len(meter.touched),
            "moved": int(moved.sum()),
            "robot_part_mm": -1000 * w["robot_part"][0],
            "robot_part_geoms": w["robot_part"][1],
            "robot_any_mm": -1000 * min(w["robot_part"][0], w["robot_static"][0], w["robot_robot"][0]),
            "robot_static_mm": -1000 * w["robot_static"][0],
            "robot_static_geoms": w["robot_static"][1],
            "robot_robot_mm": -1000 * w["robot_robot"][0],
            "robot_robot_geoms": w["robot_robot"][1],
            "spawn_mm": -1000 * sd[0],
            "spawn_geoms": sd[1],
            "part_static_mm": -1000 * w["part_static"][0],
            "part_part_mm": -1000 * w["part_part"][0],
            "max_robot_speed": meter.max_speed,
            "worst_t": meter.worst_t,
            "deep_steps": meter.deep_steps,
            "physics_steps": meter._nsteps,
            "bad": meter.bad,
            "extra": {
                **({"swept": ctrl.swept} if isinstance(ctrl, Sweep) else {}),
                **({"upright_of_fires": upright} if spec.module == "artichoke" and fires else {}),
                **({"gate_refused": gated} if gated else {}),
                **(ctrl.stats() if probe in HOLD_PROBES and hasattr(ctrl, "stats") else {}),
            },
        }
    finally:
        env.close()


# ----------------------------------------------------------------------------------------------- tunnelling


def thin_fixtures(
    env, spec: TaskSpec, max_thickness: float = 0.05, min_extent: float = 0.1, keep: int = 6
) -> list[dict]:
    """The thinnest static box geoms the part can hit face-on: a wall or a plate wider than ``min_extent``."""
    m, d = env.sim.model, env.sim.data
    robot = {m.body(n).id for n in env.scene.robot_bodies}
    parts = {m.body(n).id for n in getattr(env.scene, spec.parts)}
    out = []
    for g in range(m.ngeom):
        b = int(m.geom_bodyid[g])
        if b in robot or int(m.body_rootid[b]) in parts or m.body_weldid[b] != 0:
            continue
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_BOX or not (m.geom_contype[g] or m.geom_conaffinity[g]):
            continue
        size = m.geom_size[g]
        ax = int(np.argmin(size))
        others = np.delete(size, ax)
        if 2 * size[ax] > max_thickness or 2 * others.min() < min_extent:
            continue
        mat = d.geom_xmat[g].reshape(3, 3)
        out.append(
            {
                "geom": _geom_name(m, g),
                "thickness_mm": 2000 * float(size[ax]),
                "center": d.geom_xpos[g].copy(),
                "normal": mat[:, ax].copy(),
                "tangent": np.delete(mat, ax, axis=1),
                "extent": others,
                "half": float(size[ax]),
            }
        )
    out.sort(key=lambda f: f["thickness_mm"])
    seen, uniq = set(), []
    for f in out:  # one per distinct thickness: the same fixture type repeats
        key = round(f["thickness_mm"], 1)
        if key not in seen:
            seen.add(key)
            uniq.append(f)
    return uniq[:keep]


def _crosses_face(before, after, fixture, normal):
    """Did a segment cross the finite mid-plane, excluding slips around an edge?"""
    a, b = before - fixture["center"], after - fixture["center"]
    u, v = a @ normal, b @ normal
    if not u < 0 <= v:
        return False
    at_plane = a + (b - a) * (-u / (v - u))
    return bool(np.all(np.abs(at_plane @ fixture["tangent"]) <= fixture["extent"]))


def run_tunnel(spec: TaskSpec, seed: int, speeds=THROW_SPEEDS, *, backend: str = "mujoco") -> dict:
    """Fire a free part face-on at each thin fixture; the lowest speed at which it ends up on the far side."""
    if spec.module == "box_folding":
        return {"task": spec.task_id, "backend": backend, "fixtures": [], "note": "no free part pool"}
    env = make_env(spec, backend=backend)
    try:
        env.reset(seed=seed)
        p, m, d = env.process, env.sim.model, env.sim.data
        parked = np.flatnonzero(p._parked)
        if not len(parked):
            return {"task": spec.task_id, "backend": backend, "fixtures": [], "note": "no parked part"}
        i = int(parked[0])
        name = getattr(env.scene, spec.parts)[i]
        body = m.body(name)
        dof = int(m.jnt_dofadr[body.jntadr[0]])
        # Read the integrated free joint. The MuJoCo mirror does not
        # refresh body transforms after every Newton step.
        address = int(m.jnt_qposadr[body.jntadr[0]])
        radius = max(float(m.geom_rbound[g]) for g in range(m.ngeom) if m.geom_bodyid[g] == body.id)
        rows = []
        for fx in thin_fixtures(env, spec):
            n = fx["normal"] / np.linalg.norm(fx["normal"])
            if abs(n[2]) > 0.5:  # a horizontal plate is crossed downwards
                n = np.array([0.0, 0.0, -1.0])
            res: dict[float, bool] = {}
            for v in speeds:
                start = fx["center"] - n * (fx["half"] + radius + 0.04)
                p._place(i, start, np.array([1.0, 0.0, 0.0, 0.0]))
                d.qvel[dof : dof + 3] = n * v
                d.qvel[dof + 3 : dof + 6] = 0.0
                env.sim._touched()
                through_face = False
                prev = start
                for _ in range(max(2, round(0.4 / env.sim.dt))):
                    env.sim.step(1)
                    pos = d.qpos[address : address + 3].copy()
                    through_face |= _crosses_face(prev, pos, fx, n)
                    prev = pos
                # on the far side after 0.4 s: a part that is pressed past the face and pushed back has not crossed
                crossed = float(np.dot(prev - fx["center"], n)) > fx["half"]
                res[v] = crossed and through_face
                p._park(i)
            leaky = res.get(speeds[0], False)  # crossing at crawl speed: the setup is not blocked, ambiguous
            first = next((v for v in speeds if res[v]), None)
            rows.append(
                {"geom": fx["geom"], "thickness_mm": fx["thickness_mm"], "crosses_from_m_s": first, "ambiguous": leaky}
            )
        return {
            "task": spec.task_id,
            "backend": backend,
            "fixtures": rows,
            "dt": env.sim.dt,
            "part_radius_mm": 1000 * radius,
        }
    finally:
        env.close()


# ----------------------------------------------------------------------------------------------- table


def _f(x: float | None, digits: int = 1) -> str:
    return "-" if x is None else f"{x + 0.0:.{digits}f}"


def format_table(rows: list[dict]) -> str:
    head = f"{'task':<20}{'probe':<12}{'seed':>5}{'fires':>6}{'held':>5}{'touch':>6}{'moved':>6}{'rob-part':>9}{'rob-fix':>8}{'rob-rob':>8}{'spawn':>7}{'vmax':>6}  note"
    lines = [head, "-" * len(head)]
    for r in rows:
        if r.get("skipped"):
            lines.append(f"{r['task']:<20}{r['probe']:<12}{'':>5}  (no such probe)")
            continue
        note = r["bad"] or ""
        if r["extra"]:
            note = (note + " " + json.dumps(r["extra"])).strip()
        lines.append(
            f"{r['task']:<20}{r['probe']:<12}{r['seed']:>5}{r['fires']:>6}{r['held_fires']:>5}{r['touched']:>6}{r['moved']:>6}"
            f"{_f(r['robot_part_mm']):>9}{_f(r['robot_static_mm']):>8}{_f(r['robot_robot_mm']):>8}{_f(r['spawn_mm']):>7}"
            f"{_f(r['max_robot_speed'], 2):>6}  {note}"
        )
    lines.append(
        "(penetration in mm, deepest over every physics step; vmax in m/s; spawn = part contacts at reset or "
        f"within {SPAWN_WINDOW_S:g} s of a supply; fires = success events, held = fires whose part the robot touched in that control step)"
    )
    return "\n".join(lines)


def format_tunnel(results: list[dict], vmax: float | None) -> str:
    lines = [
        "tunnelling: lowest speed (m/s) at which a free part ends on the far side of a thin fixture"
        + (f"; fastest robot geom measured {vmax:.2f} m/s" if vmax else "")
    ]
    for r in results:
        lines.append(
            f"  {r['task']} (dt {r.get('dt', float('nan')) * 1000:g} ms, part radius {_f(r.get('part_radius_mm'))} mm)"
        )
        for f in r["fixtures"]:
            cross = (
                f"never up to {THROW_SPEEDS[-1]:g}" if f["crosses_from_m_s"] is None else f"{f['crosses_from_m_s']:g}"
            )
            amb = "  (ambiguous: crosses at crawl speed, setup not blocked)" if f["ambiguous"] else ""
            lines.append(f"    {f['geom']:<48}{f['thickness_mm']:>6.1f} mm  {cross}{amb}")
        if not r["fixtures"]:
            lines.append("    (no thin static box fixture)")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--backend", choices=BACKENDS, default="mujoco")
    ap.add_argument("--tasks", nargs="+", default=list(SPECS), choices=list(SPECS))
    ap.add_argument("--probes", nargs="+", default=[*PROBES, "tunnel"], choices=[*PROBES, "tunnel"])
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument(
        "--expert-seeds", type=int, nargs="+", default=None, help="seeds of the expert probe (default: --seed)"
    )
    ap.add_argument("--expert-seconds", type=float, default=None, help="default: --seconds")
    ap.add_argument(
        "--release-gate-s",
        type=float,
        default=None,
        help="artichoke only: release-gate interval override, 0 = gate off (default: the task's 0.25 s)",
    )
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)
    rows: list[dict] = []
    tunnel: list[dict] = []
    for tid in args.tasks:
        spec = SPECS[tid]
        for probe in args.probes:
            if probe == "tunnel":
                tunnel.append(run_tunnel(spec, args.seed, backend=args.backend))
                continue
            seeds = (args.expert_seeds or [args.seed]) if probe == "expert" else [args.seed]
            secs = (args.expert_seconds or args.seconds) if probe == "expert" else args.seconds
            for s in seeds:
                gate = args.release_gate_s if spec.module == "artichoke" else None
                row = run_probe(spec, probe, s, secs, gate, backend=args.backend)
                rows.append(row or {"task": tid, "backend": args.backend, "probe": probe, "skipped": True})
                print(format_table([rows[-1]]).splitlines()[2], file=sys.stderr, flush=True)
    print(format_table(rows))
    if tunnel:
        vmax = max((r["max_robot_speed"] for r in rows if not r.get("skipped")), default=None)
        print()
        print(format_tunnel(tunnel, vmax))
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(
                {"backend": args.backend, "rows": rows, "tunnel": tunnel},
                fh,
                indent=1,
                default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o),
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
