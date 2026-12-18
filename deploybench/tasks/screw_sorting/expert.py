"""Scripted expert of ScrewSorting-v0, a code-as-policy controller (reference; Track C).

Each arm of the YAM pair runs the same pick-and-place cycle, as a generator that yields once per
control step. It reads simulator state (privileged) and acts only through the env's action space:

1. choose a part lying flat in the box, on the arm's own side if possible;
2. go above it with the tool vertical and the jaws' closing axis across the part, descend, close;
3. lift and check that the part came along;
4. carry it over the compartment of its type (tool pitched forward for reach), lower, open, back out.

The two arms share the box (while one picks) and the bin (while one places) through simple
locks. A pick can overlap a placement if it leaves the other wrist room to turn and retreat.
Failed grasps put the part on a short cooldown.

Privileged: it reads part poses and compartment centres from the simulator. It never moves a body.
It is not a vision policy. It exists as a reference and as a demonstration source.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import mujoco
import numpy as np

from deploybench.tasks.common.control import slerp_step, tool_quat
from deploybench.tasks.common.controllers import require_reference_robot
from deploybench.tasks.screw_sorting.dynamics import REGION_BOX

# i2rt YAM linear_4310 gripper: pad separation = 2 x finger travel; travel 0.0475 m open, -0.005 closed
_OPEN_TRAVEL, _CLOSED_TRAVEL = 0.0475, -0.005


@dataclass(frozen=True)
class ExpertConfig:
    speed: float = 0.35  # m/s: TCP command speed in free space
    carry_speed: float = 0.30  # m/s while a part is held
    shallow_grip_m: float = 0.0085  # short screws this far below the TCP can escape during a turn
    approach_speed: float = 0.10  # m/s: final descent onto a part
    lift_speed: float = 0.15  # m/s: rising with the part
    lower_speed: float = 0.12  # m/s: lowering the part into a compartment
    turn_speed: float = 1.6  # rad/s: tool orientation command speed
    hover_z: float = 0.18  # m: staging height over the box
    above_z: float = 0.09  # m: TCP height over a part before the final descent
    grasp_z: float = 0.0120  # m: TCP height at the grasp (fingertips just above the box floor)
    lift_z: float = 0.14  # m: TCP height after the grasp
    open_gap: float = 0.024  # m: jaw opening while approaching a part
    release_gap: float = 0.032  # m: jaw opening after placing
    squeeze_gap: float = 0.0  # m: jaw target when gripping a part (position servo: pad force = kp x shortfall)
    close_s: float = 0.45
    open_s: float = 0.35
    bin_approach_back: float = 0.13  # m: the approach point is this far in front of the compartment centre
    bin_approach_z: float = 0.17
    release_z: float = 0.066  # m: TCP height at the release over a compartment
    max_yaw_dev_deg: float = 40.0  # largest misalignment of the closing axis from across the part
    pick_pitches_deg: tuple[float, ...] = (88.0, 75.0)  # tool pitches tried at the grasp, in order
    place_pitches_deg: tuple[float, ...] = (60.0, 72.0)
    yaw_steps_deg: tuple[float, ...] = (0.0, 15.0, -15.0, 30.0, -30.0)
    # by a wall the gripper body only fits at some headings, often far from the arm's line of sight
    wall_pitches_deg: tuple[float, ...] = (88.0, 75.0, 65.0)
    wall_yaw_devs_deg: tuple[float, ...] = (40.0, 55.0)  # misalignment from across the part: first try, last resort
    ik_steps: int = 90  # reachability check: IK iterations towards each waypoint
    side_margin: float = 0.015  # m: parts closer than this to a box wall are left alone
    arm_spacing: float = 0.12  # m: parts within this of the other arm's target are skipped
    wrist_clearance: float = 0.0033  # m: allow for tracking error and gripper deflection at the box rim
    retry_cooldown_s: float = 6.0
    isolate_grasps: bool = False
    last_nudge_m: float | None = None  # shorter approach when the last part is against a wall
    gentle_kinds: tuple[int, ...] = (0,)  # slow down shallow grasps of these screw sizes
    held_dist: float = 0.03  # m: a part this close to the tool after the lift counts as held
    max_lead: float = 0.04  # m: the command never runs further than this ahead of the measured tool
    nudge: bool = True  # push parts the arms cannot grasp (near walls, out of reach) towards the middle of the box
    nudge_z: float = 0.0125  # m: TCP height while pushing (closed jaws, fingertips just above the floor)
    nudge_behind: float = 0.04  # m: the push starts this far beyond the part
    nudge_short: tuple[float, ...] = (0.015, 0.008, 0.025)  # m: shorter starts, for parts by a wall
    nudge_run: float = 0.07  # m: and carries it this far towards the middle
    nudge_speed: float = 0.08  # m/s
    stall_s: float = 9.0  # a pick or place phase that lasts longer than this is abandoned (recovery)
    trim_gain: float = 0.20
    trim_max: float = 0.02
    ready_side: float = 0.25  # m: sideways offset of the waiting pose from the box centre
    place_tol: float = 0.003  # m: IK shortfall accepted at a release point


_WATCHED = (
    "above", "descend", "close", "lift", "carry", "lower", "release", "retreat",
    "nudge_above", "nudge_down", "nudge_push", "nudge_up",
)  # fmt: skip


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def gap_to_command(gap: float) -> float:
    """Gripper command (-1 open .. +1 closed) that opens the jaws to ``gap`` metres."""
    travel = min(max(gap / 2.0, _CLOSED_TRAVEL), _OPEN_TRAVEL)
    return 2.0 * (_OPEN_TRAVEL - travel) / (_OPEN_TRAVEL - _CLOSED_TRAVEL) - 1.0


class _Arm:
    def __init__(self, index: int, name: str, side: float, base: np.ndarray) -> None:
        self.index, self.name, self.side, self.base = index, name, side, base
        self.state = "start"
        self.pos = np.zeros(3)
        self.quat = np.zeros(4)
        self.grip = -1.0
        self.trim = np.zeros(3)
        self.target = -1  # part index being worked on
        self.gen = None
        self.ready = None  # (pos, quat) of the waiting pose, found on first use
        self.watched = ""  # state last seen by the stall watchdog, and since when
        self.state_since = 0.0


class ScriptedExpert:
    """Controller (``reset(env, obs)``, ``act(obs)``) for the bimanual reference robot (i2rt YAM pair).

    Any other card is rejected.
    """

    name = "screw_sorting_scripted_expert"
    kind = "scripted"
    version = "0.8"

    def __init__(self, config: ExpertConfig | None = None) -> None:
        self.config = config or ExpertConfig()
        self.state = "init"
        self._stats: dict[str, int] = {}

    def stats(self) -> dict:
        return {**self._stats, "config": asdict(self.config)}

    def annotate(self) -> dict:
        """Per-arm phase and target part (-1: none), for recorded demonstrations."""
        return {"arm_state": [a.state for a in self.arms], "arm_target": [a.target for a in self.arms]}

    def reset(self, env, obs: dict) -> None:
        require_reference_robot(env)
        self.env, self.obs = env, obs
        demo = getattr(self, "demo", None)
        self.long_first = bool(demo and demo.rng.integers(2))
        if demo:
            demo.note("strategy", name="long_screws_first" if self.long_first else "nearest_screw_first")
        self.t = float(obs["time"])
        poses = self._cmd_tcp = env.commanded_tcp_poses()
        self.arms = []
        for k, name in enumerate(env.arm_names):
            side = 1.0 if poses[name][0][1] > 0 else -1.0
            base = np.array([env.scene.robot_pos[0], side * 0.305])
            arm = _Arm(k, name, side, base)
            arm.pos, arm.quat = poses[name][0].copy(), poses[name][1].copy()
            arm.park_pos, arm.park_quat = arm.pos.copy(), arm.quat.copy()  # the rest pose: folded up, out of the way
            arm.gen = self._cycle(arm)
            self.arms.append(arm)
        self._init_collision_check(env)
        self._screw_index = {name: i for i, name in enumerate(env.scene.screws)}
        self.box_owner: int | None = None
        self.bin_owner: int | None = None
        self.bin_approach = np.zeros(3)  # occupied on both entry and retreat while the bin is locked
        self.cooldown: dict[int, float] = {}
        self._no_plan: dict[tuple[int, int], float] = {}
        self._nudged: dict[tuple[int, int], float] = {}
        self._tries: dict[int, int] = {}
        self._stats = dict.fromkeys(("grasps", "held", "failed", "placed", "stalls", "nudges", "wait_steps"), 0)
        lay = env.cfg.layout
        self.bx, self.by = lay.box_x, lay.box_y
        self.half = np.array([env.cfg.box.inner_x / 2, env.cfg.box.inner_y / 2])
        self.transfer_x = self.bx + 0.02  # start of the carry path to the bin
        self.floor = env.cfg.box.floor_h

    def act(self, obs: dict) -> np.ndarray:
        self.obs, self.t = obs, float(obs["time"])
        self._cmd_tcp = self.env.commanded_tcp_poses()
        out = []
        for arm in self.arms:
            if arm.state != arm.watched:
                arm.watched, arm.state_since = arm.state, self.t
            elif self.t - arm.state_since > self.config.stall_s and arm.state in _WATCHED:
                self._stats["stalls"] += 1
                arm.gen = self._recover(arm)  # abandon the phase
                arm.state, arm.watched = "recover", "recover"
            next(arm.gen)
            out += [*arm.pos, *arm.quat, arm.grip]
        self.state = "|".join(a.state for a in self.arms)
        return np.array(out)

    def _cmd(self, arm: _Arm, gap: float) -> float:
        """Gripper command for a pad gap (the YAM's pad law)."""
        return gap_to_command(gap)

    # ----------------------------------------------------------------- motion primitives (generators)

    def _move(
        self,
        arm: _Arm,
        pos,
        quat,
        speed: float,
        timeout_s: float | None = None,
        pace_floor: float = 0.0,
        *,
        gentle: bool = False,
    ):
        """Advance the commanded pose toward the goal until it arrives (one yield per control step).

        With ``timeout_s`` it gives up after that long, wherever the command has got to.
        """
        pos = np.asarray(pos, dtype=float)
        turn_speed = self.config.turn_speed
        if gentle:
            speed *= 0.5
            turn_speed *= 0.5
        steps = 0
        while True:
            steps += 1
            if timeout_s is not None and steps * self.env.control_dt > timeout_s:
                return
            d = pos - arm.pos
            n = float(np.linalg.norm(d))
            step = speed * self.env.control_dt * max(self._pace(arm), pace_floor)
            arm.pos = pos.copy() if n <= step else arm.pos + d * (step / n)
            arm.quat = slerp_step(arm.quat, quat, turn_speed * self.env.control_dt)
            if n <= step and abs(float(np.dot(arm.quat, quat))) > 0.99995:
                return
            yield

    def _servo(self, arm: _Arm, goal, quat, speed: float, timeout_s: float = 3.0):
        """Like _move, but trims out the arm's steady sideways error from the measured TCP once near the goal.

        Only x and y are trimmed (pushing the command down through a floor the fingertips already touch
        would only press harder). It ends when the tool is within 4 mm of the goal, or after ``timeout_s``.
        """
        c = self.config
        goal = np.asarray(goal, dtype=float)
        steps = 0
        while True:
            tcp = self.obs["tcp_pos"][arm.index]
            if np.linalg.norm(arm.pos - arm.trim - goal) < 0.02:
                arm.trim[:2] += c.trim_gain * (goal - tcp)[:2]
                arm.trim[:2] *= min(1.0, c.trim_max / max(float(np.linalg.norm(arm.trim[:2])), 1e-9))
            target = goal + arm.trim
            d = target - arm.pos
            n = float(np.linalg.norm(d))
            step = speed * self.env.control_dt * self._pace(arm)
            arm.pos = target if n <= step else arm.pos + d * (step / n)
            arm.quat = slerp_step(arm.quat, quat, c.turn_speed * self.env.control_dt)
            steps += 1
            if n <= step and np.linalg.norm(tcp - goal) < 0.004:
                return
            if steps * self.env.control_dt > timeout_s + 2.0 and n <= step:
                return
            yield

    def _pace(self, arm: _Arm) -> float:
        """1 while the measured tool keeps up with the commanded joints, falling to 0 as the servos lag
        ``max_lead`` behind: the command never runs away from the arm."""
        lag = float(np.linalg.norm(self._cmd_tcp[arm.name][0] - self.obs["tcp_pos"][arm.index]))
        return min(1.0, max(0.0, (self.config.max_lead - lag) / (0.5 * self.config.max_lead)))

    def _clear(self, arm: _Arm):
        """If the tool is low (after a push or a recovery), rise straight up before any sideways move."""
        c = self.config
        if arm.pos[2] < c.above_z - 0.01:
            yield from self._move(
                arm, (arm.pos[0], arm.pos[1], c.above_z + 0.03), arm.quat, 0.15, timeout_s=3.0, pace_floor=0.7
            )

    def _wait(self, seconds: float):
        for _ in range(max(1, round(seconds / self.env.control_dt))):
            yield

    # ----------------------------------------------------------------- the per-arm cycle

    def _reserved(self, target: np.ndarray) -> bool:
        """Keep the placing arm's turn above the box and return path from the bin clear."""
        if self.bin_owner is None:
            return False
        other = self.arms[self.bin_owner]
        # A cross-body pick needs more room for the forearm. Keep it in the near half.
        cross_body = other.side * (target[1] - self.by) > 0
        limit_x = self.bx if cross_body else self.transfer_x
        return (
            other.side * (self.bin_approach[1] - self.by) < 0
            or target[0] >= limit_x
            or np.linalg.norm(self.bin_approach[:2] - target[:2]) < self.config.arm_spacing + self.config.trim_max
            or (other.state == "carry" and self.obs["tcp_pos"][other.index, 0] < self.transfer_x)
        )

    def _cycle(self, arm: _Arm):
        yield  # the first act() only reports the held pose
        arm.trim = np.zeros(3)
        while True:
            arm.state = "idle"
            arm.target = -1
            if self.box_owner not in (None, arm.index):
                yield from self._park(arm)  # the other arm is picking: wait out of its way
                continue
            choice = self._choose(arm)
            if choice is None:
                yield from self._park(arm)
                continue
            if choice[0] == "nudge":
                self.box_owner = arm.index
                arm.target = choice[1]
                yield from self._nudge(arm, *choice[1:])
                self.box_owner = None
                continue
            part, pick, place = choice
            self.box_owner = arm.index
            arm.target = part
            kind = int(self.obs["screw_kind"][part])
            held = yield from self._pick(arm, part, pick)
            self.box_owner = None
            if not held:
                self._stats["failed"] += 1
                self._penalise(part)
                continue
            self._stats["held"] += 1
            yield from self._place(arm, part, kind, place)
            self._stats["placed"] += 1

    def _penalise(self, part: int) -> None:
        """A failed or abandoned attempt: leave the part alone for longer each time."""
        self._tries[part] = self._tries.get(part, 0) + 1
        self.cooldown[part] = self.t + self.config.retry_cooldown_s * 2 ** (self._tries[part] - 1)

    def _recover(self, arm: _Arm):
        """A phase stalled: open the jaws, rise, give up the part and the locks, then start over."""
        c = self.config
        if arm.target >= 0:
            self._penalise(arm.target)
        arm.grip = self._cmd(arm, c.release_gap)
        yield from self._wait(c.open_s)
        up = np.array([arm.pos[0], arm.pos[1], max(float(arm.pos[2]) + 0.06, c.lift_z)])
        yield from self._move(arm, up, arm.quat, 0.15, timeout_s=3.0, pace_floor=0.7)
        if self.box_owner == arm.index:
            self.box_owner = None
        if self.bin_owner == arm.index:
            self.bin_owner = None
        arm.trim = np.zeros(3)
        yield from self._cycle(arm)

    def _ready_pose(self, arm: _Arm):
        """Where an idle arm waits: above the outer side of the box, tool down, clear of the picking arm.

        The first pose the arm's IK reaches without a collision is kept; else the rest pose.
        """
        if arm.ready is None:
            c = self.config
            arm.ready = (arm.park_pos, arm.park_quat)
            for z in (0.22, 0.28):
                p = np.array([self.transfer_x, self.by + arm.side * c.ready_side, z])
                sight = self._heading(arm, p)
                for pitch in (80.0, 65.0):
                    for flip in (True, False):
                        q = tool_quat(sight, math.radians(pitch), flip)
                        if self._reach(arm, [(p, q)], c.open_gap):
                            arm.ready = (p, q)
                            return arm.ready
        return arm.ready

    def _park(self, arm: _Arm):
        """Nothing to do (or the other arm is picking): wait at the ready pose and look again after a moment."""
        arm.state = "park"
        arm.grip = self._cmd(arm, self.config.open_gap)
        pos, quat = self._ready_pose(arm)
        yield from self._move(arm, pos, quat, self.config.speed)
        for _ in range(round(0.4 / self.env.control_dt)):
            yield

    def _heading(self, arm: _Arm, point) -> float:
        return math.atan2(point[1] - arm.base[1], point[0] - arm.base[0])

    # ----------------------------------------------------------------- planning (privileged + IK oracle)

    def _init_collision_check(self, env) -> None:
        """Scratch state and geom sets for checking a planned pose against the fixtures and the other arm."""
        m = env.sim.model
        self._scratch = mujoco.MjData(m)
        self._qadr = np.array([m.joint(j).qposadr[0] for j in env.robot_joints])
        robot_bodies = {m.body(n).id for n in env.scene.robot_bodies}
        fixture_prefixes = ("box/", "bin/", "bench/", "station/")
        self._robot_geom: dict[int, str] = {}  # geom -> arm name
        self._fixture_geoms: set[int] = set()
        for g in range(m.ngeom):
            if not (m.geom_contype[g] or m.geom_conaffinity[g]):
                continue
            body = int(m.geom_bodyid[g])
            name = m.body(body).name or ""
            if body in robot_bodies:
                self._robot_geom[g] = next((a for a in env.arm_names if name.startswith(env.embodiment.prefix + a)), "")
            elif name.startswith(fixture_prefixes) or body == 0:
                self._fixture_geoms.add(g)
        # Track the camera and bracket against all fixtures. The wide housing can
        # drift into the tall walls during closure and lift. On Steel a tilted
        # pick also needs this clearance along the rear rim during descent.
        self._clearance_pairs = {a: [] for a in env.arm_names}
        walls = [m.geom(f"box/wall_{side}").id for side in ("left", "right")]
        if env.backend_name == "steel":
            walls.append(m.geom("box/wall_far").id)
        for g, owner in self._robot_geom.items():
            if m.body(m.geom_bodyid[g]).name.endswith("/wrist_camera"):
                self._clearance_pairs[owner].extend((g, f) for f in self._fixture_geoms)
            elif m.geom(g).name.endswith("/gripper_housing"):
                self._clearance_pairs[owner].extend((g, f) for f in walls)
        self._box_floor = m.geom("box/floor").id  # a kiss of the fingertips on the cardboard is allowed
        self._finger_adr = {
            a: [m.joint(f"{env.embodiment.prefix}{a}/{f}").qposadr[0] for f in ("left_finger", "right_finger")]
            for a in env.arm_names
        }

    def _collides(self, arm: _Arm, q: np.ndarray, gap: float) -> bool:
        """Would the arm at joint positions ``q`` (jaws open to ``gap``) touch a fixture, the floor or the other arm?"""
        env, d = self.env, self._scratch
        d.qpos[:] = env.sim.data.qpos
        d.qpos[self._qadr] = q
        d.qpos[self._finger_adr[arm.name]] = gap / 2
        mujoco.mj_forward(env.sim.model, d)
        for i in range(d.ncon):
            g1, g2 = int(d.contact[i].geom1), int(d.contact[i].geom2)
            if self._box_floor in (g1, g2) and d.contact[i].dist > -0.0025:
                continue
            for a, b in ((g1, g2), (g2, g1)):
                owner = self._robot_geom.get(a)
                if owner is None:
                    continue
                if b in self._fixture_geoms and owner == arm.name:
                    return True
                if self._robot_geom.get(b) not in (None, owner) and owner == arm.name:
                    return True
        margin = self.config.wrist_clearance
        return any(
            mujoco.mj_geomDistance(env.sim.model, d, g, fixture, margin, None) < margin
            for g, fixture in self._clearance_pairs[arm.name]
        )

    def _reach(self, arm: _Arm, waypoints, gap: float, tol: float = 0.003) -> bool:
        """Can the arm's IK, from where it is, reach each (pos, quat) waypoint in turn without a collision?

        The IK is iterated towards each waypoint until it converges (3 mm and 0.025 rad), stalls, or
        runs out of ``ik_steps``; then the pose is checked for contacts.
        """
        c, env = self.config, self.env
        q = env._q_cmd.copy()
        for pos, quat in waypoints:
            pm, qm = env._to_mount(pos, quat)
            best = math.inf
            for it in range(c.ik_steps):
                q = env.ik.solve(q, {arm.name: (pm, qm)})
                if it % 6 == 5:
                    tp, tq = env.ik.tcp_poses(q)[arm.name]
                    err = float(np.linalg.norm(np.asarray(tp) - pm))
                    rot = abs(float(np.dot(tq, qm)))
                    if err < 0.002 and rot > 0.9997:
                        break
                    if it >= 29 and err > best - 0.001:
                        return False  # stalled short of the waypoint
                    best = min(best, err)
            tp, tq = env.ik.tcp_poses(q)[arm.name]
            if np.linalg.norm(np.asarray(tp) - pm) > 0.003 or abs(float(np.dot(tq, qm))) < 0.9997:
                return False
            if self._collides(arm, q, gap):
                return False
        return True

    def _standing(self, part: int) -> bool:
        return abs(float(self._axis_z()[part])) > 0.6

    def _grasp_z(self, part: int) -> float:
        """TCP height of the grasp: just above the floor for a part lying down, at its middle if it stands."""
        z = float(self.obs["screw_pos"][part][2])
        return max(self.config.grasp_z, z) if self._standing(part) else self.config.grasp_z

    def _plan_pick(self, arm: _Arm, part: int):
        """(yaw, pitch) of a feasible grasp: closing axis across the part within the allowed misalignment."""
        c = self.config
        p = self.obs["screw_pos"][part]
        phi = self._screw_axis_xy(part)
        sight = self._heading(arm, p)
        ideal = min((_wrap(phi - sight), _wrap(phi + math.pi - sight)), key=abs)  # offset from the line of sight
        if self._standing(part):
            ideal = 0.0  # a part standing up can be gripped from any side
        # (a flipped tool turns the closing axis the other way: the same yaw works for both)
        for pitch in c.pick_pitches_deg:
            for d in c.yaw_steps_deg:
                for flip in (True, False):
                    if abs(d) > c.max_yaw_dev_deg:
                        continue
                    yaw = sight + ideal + math.radians(d)
                    q = tool_quat(yaw, math.radians(pitch), flip)
                    way = [((p[0], p[1], z), q) for z in (c.above_z, 0.04, self._grasp_z(part), c.lift_z)]
                    if self._reach(arm, way, c.open_gap):
                        return yaw, math.radians(pitch), flip
        return self._plan_pick_by_wall(arm, part, phi)

    def _plan_pick_by_wall(self, arm: _Arm, part: int, phi: float):
        """Any heading of the tool (15 degree steps) that closes across the part and fits, least misaligned first."""
        c = self.config
        p = self.obs["screw_pos"][part]
        yaws = [math.radians(15.0 * k) for k in range(24)]
        misaligned = {y: abs(math.degrees(_wrap(2 * (y - phi))) / 2) for y in yaws}  # axis: modulo 180 degrees
        done = -1.0
        for limit in c.wall_yaw_devs_deg:
            band = sorted((y for y in yaws if done < misaligned[y] <= limit), key=misaligned.get)
            done = limit
            for yaw in band:
                for pitch in c.wall_pitches_deg:
                    for flip in (True, False):
                        q = tool_quat(yaw, math.radians(pitch), flip)
                        way = [((p[0], p[1], z), q) for z in (c.above_z, 0.04, self._grasp_z(part), c.lift_z)]
                        if self._reach(arm, way, c.open_gap):
                            return yaw, math.radians(pitch), flip
        return None

    def _plan_place(self, arm: _Arm, kind: int):
        """(yaw, pitch) of a feasible tool pose over the compartment of ``kind``."""
        c = self.config
        cx, cy = self.env.cfg.compartment_centre(kind)
        sight = math.atan2(cy - arm.base[1], cx - arm.base[0])
        for pitch in c.place_pitches_deg:
            for d in c.yaw_steps_deg:
                yaw = sight + math.radians(d)
                q = tool_quat(yaw, math.radians(pitch))
                back = np.array([math.cos(yaw), math.sin(yaw)]) * c.bin_approach_back
                way = [((cx - back[0], cy - back[1], c.bin_approach_z), q), ((cx, cy, c.release_z), q)]
                if self._reach(arm, way, c.release_gap, c.place_tol):
                    return yaw, math.radians(pitch)
        return None

    def _choose(self, arm: _Arm):
        """A flat part inside the box, away from the walls and the other arm's target, that this arm can
        grasp and then place (checked with the IK); nearest to the arm's staging point first."""
        c = self.config
        o = self.obs
        pos, region, active = o["screw_pos"], o["screw_region"], o["screw_active"]
        axis_z = self._axis_z()
        other = [a for a in self.arms if a is not arm and a.target >= 0]
        # A failed pinch can stack two fasteners. Approach the upper one first.
        # A small height difference alone also occurs between side-by-side screws.
        covered = set()
        for a, b in self.env.sim.contacts():
            i, j = self._screw_index.get(a), self._screw_index.get(b)
            if i is None or j is None or abs(pos[i, 2] - pos[j, 2]) < 0.0015:
                continue
            covered.add(i if pos[i, 2] < pos[j, 2] else j)
        candidates = []
        available = np.flatnonzero(active & (region == REGION_BOX))
        for i in available:
            if i in covered:
                continue
            p = pos[i]
            if self.cooldown.get(int(i), -1.0) > self.t or p[2] > (0.026 if abs(axis_z[i]) > 0.6 else 0.014):
                continue
            if np.any(np.abs(p[:2] - (self.bx, self.by)) > self.half - c.side_margin):
                continue
            if self._reserved(p):
                continue
            if any(np.linalg.norm(pos[a.target][:2] - p[:2]) < c.arm_spacing for a in other):
                continue
            distance = float(np.linalg.norm(p[:2] - (self.bx, self.by - arm.side * 0.02)))
            # Clear isolated parts before entering a cluster with open jaws.
            crowded = False
            if c.isolate_grasps:
                neighbours = available[available != i]
                crowded = np.any(np.linalg.norm(pos[neighbours, :2] - p[:2], axis=1) < c.open_gap)
            # Keep isolation and all feasibility checks ahead of the demonstration preference.
            priority = -int(o["screw_kind"][i]) if self.long_first else 0
            candidates.append(((crowded, priority, distance), int(i)))
        # Every part of a kind has the same destination and the same IK seed during this decision.
        places = {}
        for _, i in sorted(candidates):
            if self._no_plan.get((arm.index, i), -1.0) > self.t:
                continue
            kind = int(o["screw_kind"][i])
            if kind not in places:
                places[kind] = self._plan_place(arm, kind)
            if places[kind] is not None:
                pick = self._plan_pick(arm, i)
                if pick is not None:
                    return i, pick, places[kind]
            self._no_plan[(arm.index, i)] = self.t + 4.0  # do not plan this part again for a while
        # A push sweeps through the centre and needs the whole box.
        return self._choose_nudge(arm) if c.nudge and self.bin_owner is None else None

    def _can_push(self, arm: _Arm, start, end, pose) -> bool:
        c = self.config
        # At push height the tool cannot cross the carton wall. The two IK
        # endpoints can both be clear even when the stroke runs through it.
        if self.env.backend_name == "steel" and np.any(np.abs(start - (self.bx, self.by)) > self.half):
            return False
        q = tool_quat(*pose)
        way = [((*start, c.above_z), q), ((*start, c.nudge_z), q), ((*end, c.nudge_z), q)]
        return self._reach(arm, way, 0.0)

    def _choose_nudge(self, arm: _Arm):
        """A part that cannot be grasped but can be pushed towards the middle of the box: ('nudge', ...)."""
        c, o = self.config, self.obs
        centre = np.array([self.bx, self.by])
        pos = o["screw_pos"]
        rows = []
        for i in np.flatnonzero(o["screw_active"] & (o["screw_region"] == REGION_BOX)):
            if self.cooldown.get(int(i), -1.0) > self.t or self._nudged.get((arm.index, int(i)), -1.0) > self.t:
                continue
            if any(
                a.target >= 0 and np.linalg.norm(pos[a.target][:2] - pos[i][:2]) < c.arm_spacing
                for a in self.arms
                if a is not arm
            ):
                continue
            off = np.linalg.norm(pos[i][:2] - centre)
            rows.append((-off, int(i)))  # the most remote part first
        for _, i in sorted(rows):
            p = pos[i]
            u = centre - p[:2]
            u = u / max(float(np.linalg.norm(u)), 1e-9)
            start = p[:2] - u * c.nudge_behind
            end = p[:2] + u * c.nudge_run
            sight = self._heading(arm, p)
            for pitch in c.pick_pitches_deg:
                for d in (0.0, 20.0, -20.0, 40.0, -40.0):
                    for flip in (True, False):
                        yaw = sight + math.radians(d)
                        pose = (yaw, math.radians(pitch), flip)
                        if self._can_push(arm, start, end, pose):
                            return "nudge", i, pose, (start, end)
            short = self._plan_short_nudge(arm, p, u)
            if short is not None:
                return "nudge", i, *short
            self._nudged[(arm.index, i)] = self.t + 6.0
        return None

    def _plan_short_nudge(self, arm: _Arm, p, to_centre):
        """A push that starts close behind the part: towards the middle, or straight away from the nearest wall."""
        c = self.config
        off = p[:2] - (self.bx, self.by)
        # Use a tighter stroke only when no other screw can be swept along.
        behind_options = c.nudge_short
        near_wall = self.half - np.abs(off) < c.nudge_behind + c.side_margin
        alone = (
            c.last_nudge_m is not None
            and np.count_nonzero(self.obs["screw_active"] & (self.obs["screw_region"] == REGION_BOX)) == 1
        )
        if alone:
            behind_options = (c.last_nudge_m, *behind_options)
        if behind_options and (np.all(near_wall) or (alone and np.any(near_wall))):
            yaw = math.atan2(off[1], off[0])
            start = p[:2] - to_centre * min(behind_options)
            end = p[:2] + to_centre * c.nudge_run
            # On a cross-body reach the tilted outer pad already extends
            # behind the screw. Overshooting it in y can catch the top of
            # the opposite wall before the tool is low enough to push.
            if self.env.backend_name == "steel" and arm.side * (start[1] - self.by) < c.side_margin - self.half[1]:
                start[1] = p[1]
            # Shallow pitches keep the wide housing inside the carton while the
            # fingertips reach behind a screw. Test each pose and path with IK.
            for pitch in (60, 55, 50, 45, 40, 35):
                for flip in (True, False):
                    pose = (yaw, math.radians(pitch), flip)
                    if self._can_push(arm, start, end, pose):
                        return pose, (start, end)
        axis = int(np.argmin(self.half - np.abs(off)))  # the nearest wall
        away = np.zeros(2)
        away[axis] = -math.copysign(1.0, off[axis])
        for behind in behind_options:
            for u in (to_centre, away):
                start = p[:2] - u * behind
                end = p[:2] + u * c.nudge_run
                for k in range(12):
                    for pitch in c.wall_pitches_deg:
                        for flip in (True, False):
                            pose = (math.radians(30.0 * k), math.radians(pitch), flip)
                            if self._can_push(arm, start, end, pose):
                                return pose, (start, end)
        return None

    def _nudge(self, arm: _Arm, part: int, pose, path):
        """Close the jaws beyond the part and sweep it towards the middle of the box."""
        c = self.config
        quat = tool_quat(*pose)
        start, end = path
        self._stats["nudges"] += 1
        arm.state = "nudge_above"
        arm.grip = 1.0
        yield from self._clear(arm)
        yield from self._move(arm, (start[0], start[1], c.above_z), quat, c.speed)
        arm.state = "nudge_down"
        yield from self._move(arm, (start[0], start[1], c.nudge_z), quat, c.approach_speed)
        arm.state = "nudge_push"
        yield from self._move(arm, (end[0], end[1], c.nudge_z), quat, c.nudge_speed, timeout_s=4.0)
        arm.state = "nudge_up"
        yield from self._move(arm, (end[0], end[1], c.above_z), quat, 0.15, timeout_s=3.0)
        self.cooldown[part] = self.t + 1.5

    def _axis_z(self) -> np.ndarray:
        q = self.obs["screw_quat"]
        w, x, y, z = (q[:, i] for i in range(4))
        return 1 - 2 * (x * x + y * y)

    def _screw_axis_xy(self, part: int) -> float:
        w, x, y, z = self.obs["screw_quat"][part]
        ax = np.array([2 * (x * z + w * y), 2 * (y * z - w * x)])
        return math.atan2(ax[1], ax[0])

    def _demo_pick(self, arm: _Arm, part: int, pick, p):
        """Try a slightly different contact on the shank, keeping the ordinary IK plan as fallback."""
        c, demo = self.config, self.demo
        yaw, pitch, flip = pick
        scale = 0.75 ** self._tries.get(part, 0)
        variant = (yaw + demo.rng.uniform(-0.02, 0.02) * scale, pitch, flip)
        shift = demo.rng.uniform(-0.0007, 0.0007) * scale
        axis = self._screw_axis_xy(part)
        offset = shift * np.array([math.cos(axis), math.sin(axis)])
        above = c.above_z + demo.rng.uniform(0.0, 0.006)
        rate = demo.rng.uniform(0.90, 1.03)
        xy = p[:2] + offset
        quat = tool_quat(*variant)
        way = [((*xy, z), quat) for z in (above, 0.04, self._grasp_z(part), c.lift_z)]
        neighbours = [a.target for a in self.arms if a is not arm and a.target >= 0]
        if (
            self._reserved(xy)
            or np.any(np.abs(xy - (self.bx, self.by)) > self.half - c.side_margin)
            or any(np.linalg.norm(self.obs["screw_pos"][i, :2] - xy) < c.arm_spacing for i in neighbours)
            or not self._reach(arm, way, c.open_gap)
        ):
            variant, above, offset = pick, c.above_z, np.zeros(2)
        demo.note(
            "grasp",
            arm=arm.index,
            target=part,
            yaw_rad=variant[0],
            pitch_rad=variant[1],
            offset_xy_m=offset.tolist(),
            standoff_z_m=above,
            approach_rate=rate,
        )
        return variant, above, offset, rate

    def _pick(self, arm: _Arm, part: int, pick):
        c = self.config
        self._stats["grasps"] += 1
        p = self.obs["screw_pos"][part].copy()
        demo = getattr(self, "demo", None)
        above, rate = c.above_z, 1.0
        if demo:
            pick, above, offset, rate = self._demo_pick(arm, part, pick, p)
            p[:2] += offset
        quat = tool_quat(*pick)
        arm.state = "above"
        arm.grip = self._cmd(arm, c.open_gap)
        yield from self._clear(arm)
        # Let the jaws clear the rim before turning down into a tight corner.
        if self.half[1] - abs(p[1] - self.by) < c.max_lead or self.bx + self.half[0] - p[0] < c.max_lead:
            yield from self._move(arm, (p[0], p[1], c.hover_z), quat, c.speed)
        yield from self._move(arm, (p[0], p[1], above), quat, c.speed * rate)
        # A cross-body descent can put the forearm in the returning wrist's
        # path even when the two tools clear each other. Hold above the part
        # within one tracking allowance of the centre, then refresh its pose.
        if self.env.backend_name == "steel" and p[0] > self.bx - c.max_lead and arm.side * (p[1] - self.by) < 0:
            while self.bin_owner not in (None, arm.index):
                self._stats["wait_steps"] += 1
                yield
        if demo:
            # A premature empty pinch above the box is reversible without dropping a part.
            if demo.mistake():
                arm.state = "empty_close"
                arm.grip = self._cmd(arm, c.squeeze_gap)
                demo.note("mistake", arm=arm.index, target=part, name="premature_close")
                yield from self._wait(c.close_s)
                arm.state = "reopen"
                arm.grip = self._cmd(arm, c.open_gap)
                yield from self._wait(c.open_s)
                demo.note("recovery", arm=arm.index, target=part, name="reopen_above_box")
            pause = demo.pause_steps()
            if pause:
                arm.state = "pause"
                demo.note("pause", arm=arm.index, target=part, steps=pause)
                for _ in range(pause):
                    yield
        # In Steel a rolling screw can travel several centimetres after planning.
        # Do not redirect the wrist toward a wall on the basis of the old IK check.
        planned = p
        p = self.obs["screw_pos"][part].copy()
        if demo:
            p[:2] += offset
        if self.env.backend_name == "steel" and np.linalg.norm(p[:2] - planned[:2]) > c.trim_max:
            if np.any(np.abs(p[:2] - (self.bx, self.by)) > self.half - c.side_margin) or self._reserved(p):
                return False
            way = [((p[0], p[1], z), quat) for z in (0.04, self._grasp_z(part), c.lift_z)]
            if not self._reach(arm, way, c.open_gap):
                return False
        arm.state = "descend"
        arm.trim = np.zeros(3)
        yield from self._servo(arm, (p[0], p[1], self._grasp_z(part)), quat, c.approach_speed)
        arm.state = "close"
        arm.grip = self._cmd(arm, c.squeeze_gap)
        yield from self._wait(c.close_s)
        arm.state = "lift"
        goal = np.array([arm.pos[0], arm.pos[1], c.lift_z])
        yield from self._move(arm, goal, quat, c.lift_speed)
        tcp = self.obs["tcp_pos"][arm.index]
        ok = np.linalg.norm(self.obs["screw_pos"][part] - tcp) < c.held_dist and self.obs["screw_pos"][part][2] > 0.04
        if ok and c.isolate_grasps:
            # A second screw between the pads would travel to the same bin.
            # Return the pair to the supply before leaving the box.
            positions = self.obs["screw_pos"]
            nearby = np.linalg.norm(positions - tcp, axis=1) < c.held_dist
            if np.count_nonzero(nearby & self.obs["screw_active"]) > 1:
                yield from self._move(arm, (p[0], p[1], c.above_z), quat, c.lower_speed)
                ok = False
        if not ok:
            arm.grip = self._cmd(arm, c.open_gap)
            yield from self._wait(c.open_s)
        return ok

    def _place(self, arm: _Arm, part: int, kind: int, place):
        c = self.config
        cx, cy = self.env.cfg.compartment_centre(kind)
        arm.state = "wait_bin"
        while self.bin_owner not in (None, arm.index):
            self._stats["wait_steps"] += 1
            yield
        self.bin_owner = arm.index
        yaw, pitch = place
        quat = tool_quat(yaw, pitch)
        back = np.array([math.cos(yaw), math.sin(yaw)]) * c.bin_approach_back
        self.bin_approach = np.array([cx - back[0], cy - back[1], c.bin_approach_z])
        arm.state = "carry"
        via = np.array([self.transfer_x, arm.pos[1], c.lift_z + 0.03])
        # Short fasteners can slip during wrist rotation. Steel also
        # needs the slower transfer for a shallow M3x20 pinch. Check the
        # depth again at the transfer waypoint before turning.
        slow_transfer = kind in c.gentle_kinds or (self.env.backend_name == "steel" and kind == 1)
        gentle = False
        for goal, orientation in ((via, tool_quat(self._heading(arm, via), math.pi / 2)), (self.bin_approach, quat)):
            depth = self.obs["tcp_pos"][arm.index, 2] - self.obs["screw_pos"][part, 2]
            gentle = gentle or (slow_transfer and depth > c.shallow_grip_m)
            yield from self._move(arm, goal, orientation, c.carry_speed, gentle=gentle)
        arm.state = "lower"
        yield from self._move(arm, (cx, cy, c.release_z), quat, c.lower_speed)
        arm.state = "release"
        arm.grip = self._cmd(arm, c.release_gap)
        yield from self._wait(c.open_s)
        arm.state = "retreat"
        yield from self._move(arm, self.bin_approach, quat, c.speed)
        self.bin_owner = None
        arm.trim = np.zeros(3)


def make_expert() -> ScriptedExpert:
    """Controller factory for ``deploybench.tasks.screw_sorting.expert:make_expert``."""
    return ScriptedExpert()


def make_demo_expert() -> ScriptedExpert:
    """Limit rotation and translation during transfers with the 30 Hz YAM controller."""
    return ScriptedExpert(
        ExpertConfig(
            carry_speed=0.22,
            turn_speed=1.2,
            retry_cooldown_s=2.0,
            isolate_grasps=True,
            last_nudge_m=0.004,
            gentle_kinds=(0, 1, 2),
        )
    )
