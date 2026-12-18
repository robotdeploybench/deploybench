"""Scripted expert of CamshaftTending-v0, a code-as-policy controller (privileged state).

The arms face each other across the conveyor and run the same cycle, each with the rack on its own side.
Both load the same stretch of the line, one arm at a time over it, always the most downstream empty slat, so
the pockets fill one after another:

1. take the next standing camshaft of its rack: stand off in front of it with the tool level and
   heading into the rack (pitched to the measured lean, jaws across the part, half open), move in to
   its middle journal and close gently with a position target inside the journal;
2. tilt it forward out of the comb (pivoting on its foot, as a long part is taken out of a stand), lift
   it out of the socket, pull it back out of the bay and rise clear of the rack;
3. turn it over the conveyor so that it lies across the line with its collar towards the robot (the
   place pitch and yaw follow from the measured shaft axis in the jaws), and pick the empty slat it can
   still seat before the judging line (the most downstream one that keeps clear of the other arm);
4. follow the moving slat, lower the part into the pockets with a correction from the *measured* part
   position, open gently, rise and go back to the rack.

Large moves (rack to conveyor and back) are planned in joint space: the goal posture is solved once
with the robot's IK from a seed posture of the right family (the YAM wrist reaches both the level
rack grasp and the steep place pose, but a straight Cartesian turn between them runs joints 4 and 5
into their limits), and the joints are interpolated; every step still sends a tool pose (the forward
kinematics of the interpolated joints). A loaded arm sags several centimetres (the wrist servo is
soft); the commanded position is corrected with the measured tool position while a part is held.

It reads part poses, slat positions and the rack stock from the simulator and acts only through the
env's action space; it never moves a body. It is not a vision policy. It exists as a reference and as
a demonstration source.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace

import numpy as np

from deploybench.assets.fixtures.camshaft_rack.model import ROD_R
from deploybench.embodiments import catalog
from deploybench.sim.ik import ArmIK
from deploybench.tasks.camshaft.dynamics import _axis_x
from deploybench.tasks.common import robotiq
from deploybench.tasks.common.control import (
    axis_angle_quat,
    heading_frame,
    quat_conj,
    quat_matrix,
    quat_mul,
    slerp_step,
)
from deploybench.tasks.common.controllers import require_reference_robot

# Seed postures (degrees, joints 1-6 of the left arm; the right arm mirrors joints 1, 5 and 6), from sweeping the
# IK over the rack sockets and the conveyor: the level grasp at the rack and the steep pose over the conveyor
# belong to different wrist families.
RACK_SEED = (73.0, 94.0, 39.0, 58.0, -17.0, 1.0)
PLACE_SEED = (-1.0, 111.0, 93.0, -62.0, 0.0, -1.0)
SIDE_SEED = (40.0, 34.0, 17.0, 34.0, -5.0, 1.0)  # the part upright, out over the conveyor side (heading 45 degrees)


@dataclass(frozen=True)
class ExpertConfig:
    speed: float = 0.45  # m/s: TCP command speed of a Cartesian move in free space
    carry_speed: float = 0.25  # m/s: Cartesian moves while a part is held
    reach_speed: float = 0.10  # m/s: the final move onto the journal, and the lowering onto the slat
    lift_speed: float = 0.08  # m/s: the lift out of the socket and the pull out of the bay
    joint_speed: float = 1.5  # rad/s: peak joint speed of a planned joint move (free)
    joint_speed_loaded: float = 1.0  # rad/s with a part
    turn_speed: float = 2.0  # rad/s: tool orientation command speed of Cartesian moves
    accel: float = 2.0  # m/s^2: TCP command acceleration in free space
    accel_loaded: float = 0.6  # m/s^2 while a part is held
    standoff: float = 0.08  # m: in front of the journal, along the approach, before moving in
    grasp_depth: float = 0.002  # m: the tool centre sits this far past the part axis along the approach
    tilt_extra_deg: float = 7.0  # the part is tilted forward out of the comb until it leans this far towards the robot
    tilt_s: float = 1.0  # s
    tilt_rise: float = 0.006  # m: the part is raised this much while it tilts, so its foot does not drag
    pivot_h: float = 0.011  # m: the pivot above the foot's end face: the top of the stop, at the front of the core
    foot_r: float = 0.0115  # m: core radius at the foot
    lift: float = 0.05  # m straight up: the foot clears its stop and the bay's lip
    foot_clear: float = 0.035  # m: the foot is clear once this far above the bay floor (lip 30 mm)
    pull: float = 0.10  # m back towards the robot, out of the bay
    front_y: float = 0.62  # m: |world y| of the tool along the front of the rack (parts in it stand at >= 0.71)
    front_z: float = 0.30  # m: tool height along the front of the rack
    side_pose: tuple[float, float, float] = (0.42, 0.50, 0.32)  # m (|y|): the part upright beside the conveyor end
    side_heading_deg: float = 45.0  # the tool heads this far from the rack towards the line there
    carry_z: float = 0.09  # m: world height of the part axis while it is carried over the conveyor
    hover: float = 0.045  # m: part axis above its seat while it is carried over its slat, before the final lowering
    hold_y: float = 0.22  # m: |world y| where an arm waits with a part when no slat is free
    place_pitch_deg: float = 85.0  # keep the cam lobes clear of the wrist camera during turnover
    pitch_limits_deg: tuple[float, float] = (68.0, 96.0)
    grasp_half: float = 0.032  # m: finger travel per side while reaching
    release_half: float = 0.030  # m: finger travel per side after release (neighbours sit 75 mm apart)
    # The jaws close on a part with a position target ``squeeze`` inside the journal on each side, so the
    # squeeze is about kp x shortfall (YAM: 2000 N/m x 10 mm = 20 N), approached at ``close_speed`` so the pads
    # meet the steel gently (the firm-grip standard of this task).
    squeeze: float = 0.010
    close_speed: float = 0.06
    open_speed: float = 0.08
    close_s: float = 0.6
    open_s: float = 0.35
    grasp_tol: float = 0.004  # m: tool to grasp point before closing
    seat_tol: float = 0.004  # m: part height error before releasing
    seat_xy_tol: float = 0.006  # m: part to slat centre before releasing
    min_grip_m: float = 0.015  # m: finger travel sum below this means the jaws closed on nothing
    lost_m: float = 0.06  # m: a held part this far from where the gripper holds it is lost
    # Leave room for open fingers beside the upstream hood and avoid the
    # far reach where a loaded wrist can stall above a moving slat.
    window: tuple[float, float] = (-0.37, -0.02)
    judge_margin: float = 0.02  # m: a part must be seated this far before the judging line
    seat_time_s: float = 3.5  # s: from arriving over a slat to a seated, released part
    sag_gain: float = 0.15  # share of the tool position error added to the sag correction per settled step
    sag_max: float = 0.08  # m
    settled_speed: float = 0.03  # m/s: the tool counts as at rest below this measured speed
    lower_timeout_s: float = 6.0
    retry_cooldown_s: float = 8.0


_LOADED = ("close", "tilt", "lift", "pull", "turn", "carry", "wait", "lower")  # phases with a part held
_SAG_LEARN = ("lift", "pull", "turn", "carry", "wait")  # the part hangs in the jaws, nothing else carries it
# A route is a list of steps: ("line", position, orientation, speed) is a straight Cartesian move, ("joint", position,
# orientation, seed) a joint-space move to the IK solution of the pose found from the seed posture.


class _Arm:
    def __init__(self, index: int, name: str, side: float, rack: int, flip: bool) -> None:
        self.index, self.name, self.side, self.rack = index, name, side, rack
        self.flip = flip  # the arm across the line: its poses are the station-side ones turned half a turn
        self.state = "idle"
        self.since = 0.0
        self.pos = np.zeros(3)  # planned TCP position (the sag correction is added when commanding)
        self.vel = np.zeros(3)
        self.quat = np.zeros(4)
        self.goal_quat = np.zeros(4)
        self.q_rack = np.zeros(4)
        self.q_place = np.zeros(4)
        self.grip = -1.0
        self.half = 0.0
        self.target = -1  # part index
        self.socket = -1
        self.slat = -1
        self.sag = np.zeros(3)  # correction added to the planned position while loaded
        self.last_tcp = np.zeros(3)
        self.trim = np.zeros(3)  # correction from the measured part position while lowering
        self.approach = np.zeros(3)  # world approach direction at the rack
        self.grasp = np.zeros(3)  # world grasp point
        self.held = np.zeros(3)  # part origin - TCP in the tool frame
        self.waypoint = np.zeros(3)
        self.tilt: tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray] | None = (
            None  # pivot, axis, angle, p0, q0
        )
        self.joint_move: tuple[np.ndarray, np.ndarray, float, float] | None = None  # q0, q1, t0, duration
        self.route: list[tuple] = []
        self.line: tuple[np.ndarray, np.ndarray, float] | None = None
        # A sampled grasp stays fixed while the feedback loop tracks the journal.
        self.pitch_offset = self.depth_offset = self.standoff_offset = 0.0
        self.approach_rate = 1.0
        self.pause_steps = 0


class ScriptedExpert:
    """Privileged TCP controller for opposing YAM, Panda and iiwa arms."""

    name = "camshaft_scripted_expert"
    kind = "scripted"
    version = "2.4"

    def __init__(self, config: ExpertConfig | None = None) -> None:
        self.robotiq = self.kuka = False
        self._override = config
        self.config = config or ExpertConfig()
        self.state = "init"
        self._stats: dict[str, int] = {}

    def stats(self) -> dict:
        return {**self._stats, "config": asdict(self.config)}

    def annotate(self) -> dict:
        """Per-arm phase, target part, rack socket and slat (-1: none), for recorded demonstrations."""
        return {
            "arm_state": [a.state for a in self.arms],
            "arm_target": [a.target for a in self.arms],
            "arm_socket": [a.socket for a in self.arms],
            "arm_slat": [a.slat for a in self.arms],
        }

    def reset(self, env, obs: dict) -> None:
        self.kuka = env.embodiment.id == catalog.KUKA_PAIR.id
        self.robotiq = self.kuka or env.embodiment.id == catalog.PANDA_PAIR.id
        if self.robotiq:
            self.config = self._override or ExpertConfig(
                pull=0.136 if self.kuka else 0.1,
                grasp_depth=-0.021,
                place_pitch_deg=90,
                tilt_extra_deg=1,
                lift=0.104 if self.kuka else 0.085,
                turn_speed=1.4,
                joint_speed_loaded=1.25 if self.kuka else 1.45,
                carry_speed=0.17 if self.kuka else 0.25,
                accel_loaded=0.4 if self.kuka else 0.6,
                hold_y=0.16,
                # Limit preload on the iiwa so its light wrist can absorb
                # shaft motion without sustained pad oscillation.
                squeeze=0.003 if self.kuka else 0.009,
                carry_z=0.135,
                window=(-0.29, -0.02),
                grasp_half=0.025,
                release_half=0.023,
            )
        else:
            require_reference_robot(env)
            self.config = self._override or ExpertConfig()
            if env.backend_name == "steel" and getattr(self, "demo", None) is not None and self._override is _DEMO:
                # Steel pads resist sliding but not twisting, so a fast turn slips the shaft.
                # Grip 4 mm deeper, turn slower and release sooner at a seat that stalls.
                self.config = replace(_DEMO, squeeze=0.014, joint_speed_loaded=1.2, lower_timeout_s=2.5)
        self.env = env
        demo = getattr(self, "demo", None)
        self.outer_first = bool(demo and demo.rng.integers(2))
        if demo:
            demo.note("strategy", name="outer_socket_first" if self.outer_first else "conveyor_socket_first")
        p = env.process
        self.t = float(obs["time"])
        self.ik = ArmIK(env.embodiment, dt_control=self.env.control_dt)
        self._mount_pos = env._mount_pos if self.robotiq else np.asarray(env.scene.robot_pos, dtype=float)
        self._mount_rot = env._mount_rot if self.robotiq else quat_matrix(np.asarray(env.scene.robot_quat, dtype=float))
        self._mount_quat = env._mount_quat if self.robotiq else np.asarray(env.scene.robot_quat, dtype=float)
        self._q = np.asarray(obs["robot_qpos_cmd"], dtype=float).copy()  # planned joints (both arms)
        poses = env.commanded_tcp_poses()
        racks = p.bindings.rack_pos
        self.arms = []
        for k, name in enumerate(env.arm_names):
            x = float(poses[name][0][0])
            flip = x > p.bindings.conveyor_pos[0]
            side = 1.0 if flip else -1.0  # the far arm is the card's left arm, the station arm its right one
            rack = min(range(len(racks)), key=lambda r: abs(racks[r][0] - x))
            arm = _Arm(k, name, side, rack, flip)
            arm.pos, arm.quat = poses[name][0].copy(), poses[name][1].copy()
            arm.goal_quat = arm.quat.copy()
            self.arms.append(arm)
        self._owner: _Arm | None = None  # the one arm allowed over the conveyor
        self._judge_xy = p.judge_xy
        self._v = p.carrier_velocity()
        self.cooldown: dict[tuple[int, int], float] = {}
        self._stats = dict.fromkeys(("grasp_attempts", "grasps", "picks", "placed", "lost", "empty_grasps"), 0)

    # ----------------------------------------------------------------- kinematics

    def _seed(self, arm: _Arm, seed_deg: tuple[float, ...]) -> np.ndarray:
        """A seed posture for this arm (the right arm mirrors joints 1, 5 and 6 of the left arm's)."""
        if self.kuka:
            from deploybench.assets.scenes.camshaft_tending.blueprint import REST_POSES

            if seed_deg == PLACE_SEED:
                return np.array([0.68 * arm.side, 0.81, -0.4 * arm.side, -1.53, 0.38 * arm.side, 0.88, 1.72 * arm.side])
            return np.array([REST_POSES[catalog.KUKA_PAIR.id][j] for j in self.env.embodiment.arms[arm.index].joints])
        if self.robotiq:
            if seed_deg == PLACE_SEED:
                return np.array([0.38 * arm.side, 0.12, 0.0, -2.4, 0.0, 2.65, 2.75 if arm.flip else -1.2])
            return np.array(
                [0.67 * arm.side, 0.22, 0.31 * arm.side, -2.24, 2.38 * arm.side, 2.21, -0.39 if arm.flip else 1.96]
            )
        q = np.radians(np.array(seed_deg))
        if arm.side < 0:
            q[[0, 4, 5]] *= -1.0
        return q

    def _w(self, arm: _Arm, x: float, y: float, z: float) -> np.ndarray:
        """A point stated for an arm on the station side, as seen by ``arm`` (turned half a turn for the far one)."""
        if arm.flip:
            return np.array([2.0 * self.env.process.bindings.conveyor_pos[0] - x, -y, z])
        return np.array([x, y, z])

    def _fk(self, arm: _Arm, q_arm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        q = self._q.copy()
        q[self.ik.arm_slices[arm.name]] = q_arm
        p, quat = self.ik.tcp_poses(q)[arm.name]
        return self._mount_rot @ p + self._mount_pos, quat_mul(self._mount_quat, quat)

    def _solve(self, arm: _Arm, pos: np.ndarray, quat: np.ndarray, seed: np.ndarray) -> np.ndarray | None:
        """Joint positions of ``arm`` that put its tool at the world pose, from a seed posture (None: unreachable)."""
        sl = self.ik.arm_slices[arm.name]
        q = self._q.copy()
        q[sl] = seed
        other = next(a.name for a in self.arms if a is not arm)
        target = (self._mount_rot.T @ (pos - self._mount_pos), quat_mul(quat_conj(self._mount_quat), quat))
        for _ in range(240):
            q = self.ik.solve(q, {arm.name: target, other: None})
            p_now, q_now = self._fk(arm, q[sl])
            if np.linalg.norm(p_now - pos) < 1e-3 and abs(float(np.dot(q_now, quat))) > math.cos(math.radians(0.25)):
                return q[sl].copy()
        p_now, q_now = self._fk(arm, q[sl])
        if np.linalg.norm(p_now - pos) < 4e-3 and abs(float(np.dot(q_now, quat))) > math.cos(math.radians(1.0)):
            return q[sl].copy()
        return None

    def _start_joint_move(self, arm: _Arm, q_goal: np.ndarray, loaded: bool) -> None:
        q0 = self._q[self.ik.arm_slices[arm.name]].copy()  # where the env's IK last left the arm
        peak = self.config.joint_speed_loaded if loaded else self.config.joint_speed
        if arm.state == "approach":
            peak *= arm.approach_rate
        duration = max(0.3, 1.5 * float(np.abs(q_goal - q0).max()) / peak)  # smoothstep peaks at 1.5x the mean
        arm.joint_move = (q0, q_goal.copy(), self.t, duration)
        arm.vel = np.zeros(3)

    def _joint_step(self, arm: _Arm) -> bool:
        """Advance a planned joint move; True once it is done."""
        q0, q1, t0, duration = arm.joint_move
        s = min(1.0, (self.t + self.env.control_dt - t0) / duration)
        q = q0 + (3 * s * s - 2 * s * s * s) * (q1 - q0)
        if self.robotiq:
            # Raise the shoulder through mid-turn so the lower journal clears the upstream hood.
            u = 3 * s * s - 2 * s * s * s
            rise = 0.34
            if not self.kuka and arm.state in ("approach", "park") and abs(q0[4]) < 1.45:
                # The seventh DOF lets the elbow drift on repeated TCP cycles.
                # On the empty return from the line (joint 5 near zero), vary
                # the arc to steer joint 3 back toward the mirrored rack posture.
                # Retain at least 0.10 rad of shoulder lift for hood clearance.
                rise -= float(np.clip(0.8 * (0.24 - arm.side * q0[2]), -0.12, 0.24))
            q[1] -= rise * 4 * u * (1 - u)
        arm.pos, arm.quat = self._fk(arm, q)
        arm.goal_quat = arm.quat.copy()
        if s >= 1.0:
            arm.joint_move = None
            return True
        return False

    def _follow(self, arm: _Arm, loaded: bool) -> bool | None:
        """Advance along the arm's route; True once it is done, None if a joint step is unreachable."""
        while True:
            if arm.joint_move is not None:
                if not self._joint_step(arm):
                    return False
                continue
            if arm.line is not None:
                goal, quat, speed = arm.line
                arm.goal_quat = quat
                if not self._move(arm, goal, speed):
                    return False
                arm.line = None
            if not arm.route:
                return True
            kind, pos, quat, extra = arm.route[0]
            # The iiwa elbow can cross a loaded shaft when reaching back into
            # the rack. Hold at the front until the partner clears that sweep.
            if kind == "yield":
                if any(
                    other is not arm
                    and other.state in ("insert", "close", "tilt", "lift", "pull", "turn", "carry", "lower")
                    for other in self.arms
                ):
                    return False
                arm.route.pop(0)
                continue
            if kind == "gate":  # wait here until the other arm has left the conveyor
                if self._owner not in (None, arm):
                    return False
                self._owner = arm
                arm.route.pop(0)
                continue
            arm.route.pop(0)
            if kind == "free":
                if self._owner is arm:
                    self._owner = None
                    if self.kuka and arm.state == "approach":
                        return False
                continue
            if kind == "line":
                arm.line = (pos, quat, extra)
                continue
            q_goal = self._solve(arm, pos, quat, self._seed(arm, extra))
            if q_goal is None:
                arm.route = []
                return None
            self._start_joint_move(arm, q_goal, loaded)
            return False

    def _side_quat(self, arm: _Arm, quat: np.ndarray) -> np.ndarray:
        """``quat`` turned about the vertical from the rack towards the line, by ``side_heading_deg``."""
        turn = -arm.side * math.radians(self.config.side_heading_deg)
        return quat_mul(axis_angle_quat(np.array([0.0, 0.0, 1.0]), turn), quat)

    def _approach_route(self, arm: _Arm) -> list[tuple]:
        """Free arm to the standoff in front of its target part: beside the conveyor end, up in front of it, in."""
        c = self.config
        sx, sy, sz = c.side_pose
        front = np.array([float(arm.grasp[0]), -c.front_y, c.front_z])
        if self.robotiq:
            return [
                ("joint", self._w(arm, 0.33, arm.side * (0.63 if self.kuka else 0.52), 0.285), arm.q_rack, RACK_SEED),
                ("line", front, arm.q_rack, c.speed),
                ("free", None, None, None),
                *([("yield", None, None, None)] if self.kuka else []),
                ("line", arm.grasp - c.standoff * arm.approach, arm.q_rack, c.speed * 0.6),
            ]
        return [
            ("joint", self._w(arm, sx, arm.side * sy, sz), self._side_quat(arm, arm.q_rack), SIDE_SEED),
            ("free", None, None, None),
            ("joint", front, arm.q_rack, RACK_SEED),
            (
                "line",
                arm.grasp - (c.standoff + arm.standoff_offset) * arm.approach,
                arm.q_rack,
                c.speed * 0.6 * arm.approach_rate,
            ),
        ]

    def _carry_route(self, arm: _Arm) -> list[tuple]:
        """Loaded arm from the pulled-out part to the hover pose over the conveyor, turning the part over on the way."""
        c, p = self.config, self.env.process
        sx, sy, sz = c.side_pose
        held_w = quat_matrix(arm.q_place) @ arm.held
        hover = np.array([p.bindings.conveyor_pos[0], -c.hold_y, c.carry_z]) - held_w
        if self.robotiq:
            return [
                # Turn closer to the rack to limit slip during the loaded sweep.
                (
                    "line",
                    self._w(arm, 0.33, arm.side * (0.545 if self.kuka else 0.57), 0.31 if self.kuka else 0.29),
                    arm.quat.copy(),
                    c.carry_speed,
                ),
                ("gate", None, None, None),
                ("joint", hover, arm.q_place, PLACE_SEED),
            ]
        return [
            ("line", np.array([float(arm.pos[0]), -c.front_y, c.front_z]), arm.quat.copy(), c.carry_speed),
            ("joint", self._w(arm, sx, arm.side * sy, sz), self._side_quat(arm, arm.quat), SIDE_SEED),
            ("gate", None, None, None),
            ("joint", hover, arm.q_place, PLACE_SEED),
        ]

    # ----------------------------------------------------------------- Cartesian motion

    def _move(self, arm: _Arm, pos: np.ndarray, speed: float) -> bool:
        """Advance the planned pose toward the goal at a bounded acceleration; True once it has arrived."""
        c = self.config
        acc = c.accel_loaded if arm.state in _LOADED else c.accel
        d = pos - arm.pos
        n = float(np.linalg.norm(d))
        v_goal = d * (min(speed, math.sqrt(2.0 * acc * n)) / n) if n > 1e-9 else np.zeros(3)
        dv = v_goal - arm.vel
        arm.vel = arm.vel + dv * min(1.0, acc * self.env.control_dt / max(float(np.linalg.norm(dv)), 1e-12))
        step = arm.vel * self.env.control_dt
        arrived = float(np.linalg.norm(step)) >= n or n < 1e-4
        if arrived:
            arm.pos, arm.vel = pos.copy(), np.zeros(3)
        else:
            arm.pos = arm.pos + step
        arm.quat = slerp_step(arm.quat, arm.goal_quat, c.turn_speed * self.env.control_dt)
        return arrived and abs(float(np.dot(arm.quat, arm.goal_quat))) > 0.9999

    def _go(self, arm: _Arm, state: str) -> None:
        arm.state, arm.since = state, self.t

    def _at_standoff(self, arm: _Arm) -> None:
        demo = getattr(self, "demo", None)
        arm.pause_steps = demo.pause_steps() if demo else 0
        if arm.pause_steps:
            demo.note("pause", arm=arm.index, target=arm.target, steps=arm.pause_steps)
            self._go(arm, "pause")
        else:
            self._go(arm, "insert")

    def _finger_travel(self, arm: _Arm) -> float:
        """Sum of the two finger joint positions (m): twice the half-opening, ~0.029 on a journal."""
        if self.robotiq:
            return robotiq.opening(self.env, arm.name)
        sim, side = self.env.sim, self.env.embodiment.prefix + arm.name
        return sim.joint_position(f"{side}/left_finger") + sim.joint_position(f"{side}/right_finger")

    def _half_command(self, arm: _Arm, half: float) -> float:
        """Gripper command (-1 open, +1 closed) for a finger travel of ``half`` metres per side."""
        if self.robotiq:
            return robotiq.command(half * 2)
        _, (open_, closed) = self.env._grippers[arm.index]
        return float(np.clip(2.0 * (half - open_) / (closed - open_) - 1.0, -1.0, 1.0))

    # ----------------------------------------------------------------- perception (privileged)

    def _next_socket(self, arm: _Arm) -> int:
        """Prefer the shortest carry unless a demonstration starts at the outside of the rack."""
        p = self.env.process
        best, best_x = -1, -math.inf
        for s, i in enumerate(p.rack_stock[arm.rack]):
            if i < 0 or self.cooldown.get((arm.rack, s), -1.0) > self.t:
                continue
            x = float(p.socket_foot(arm.rack, s)[0]) * (-1.0 if arm.flip else 1.0)
            if self.outer_first:
                x = -x
            if x > best_x:
                best, best_x = s, x
        return best

    def _rack_pose(self, arm: _Arm, snap) -> None:
        """Approach direction, tool orientation and grasp point for the arm's target part, from its measured pose."""
        c, p = self.config, self.env.process
        i = arm.target
        up = -p.rack_down_sign(arm.rack) * _axis_x(snap.quat[i])  # towards the upper end
        approach = np.cross(p.rack_row(arm.rack), np.array([0.0, 0.0, 1.0]))  # horizontal, across the row
        if approach[1] > 0:  # into the rack (both racks are upstream, world -y)
            approach = -approach
        if self.robotiq:
            # Approach the outer sockets obliquely to keep joint 5 away from its stop.
            distance = abs(snap.pos[i, 0] - p.bindings.conveyor_pos[0])
            angle = arm.side * max(0.0, distance - 0.30) * 1.6
            approach = np.array([math.sin(angle), -math.cos(angle), 0.0])
        lean = math.atan2(float(up @ approach), float(up[2]))  # the part's lean away from the robot
        pitch = math.radians(c.place_pitch_deg) - math.pi / 2 + lean + arm.pitch_offset
        q, z_t, _ = heading_frame(math.atan2(approach[1], approach[0]), pitch, self.robotiq and arm.flip)
        arm.q_rack = q
        arm.approach = z_t
        arm.grasp = snap.pos[i] + (c.grasp_depth + arm.depth_offset) * z_t
        if self.robotiq:
            # Leave room for axial slip while the 1 kg shaft clears its stop.
            arm.grasp[2] -= 0.012
            # At the outer sockets an oblique pad sweeps across a comb rod
            # on short shafts. Clear its cap by the 11 mm pad half-width
            # plus 3 mm for pitch and tracking error.
            if abs(angle) > 0.1:
                foot_z = p.socket_foot(arm.rack, arm.socket)[2]
                comb_z = foot_z + self.env.cfg.rack.comb_s[1] * p.rack_up(arm.rack)[2] + ROD_R
                arm.grasp[2] = max(arm.grasp[2], comb_z + 0.014)

    def _place_quat(self, arm: _Arm, tcp_quat: np.ndarray, axis: np.ndarray) -> np.ndarray:
        """Tool orientation that lays the held part across the line, collar towards the station side."""
        c = self.config
        # the end that stood at the bottom of the rack ends up towards the arm: the collar for the station arm,
        # the other end for the far arm, whose rack holds the parts collar up
        a_t = quat_matrix(tcp_quat).T @ (self.env.process.rack_down_sign(arm.rack) * axis)
        if self.robotiq and arm.flip:
            a_t[:2] *= -1
        phi = math.atan2(float(a_t[2]), float(a_t[0]))
        yaw = math.pi if arm.flip else 0.0  # the tool heads away from its own base, across the line
        # A skewed grasp projects onto the horizontal closing axis. Cancel that
        # component or the far journal can land on the neighbouring shaft.
        yaw -= math.asin(np.clip(float(a_t[1]), -0.3, 0.3))
        pitch = (-math.pi / 2 - phi + math.pi) % (2 * math.pi) - math.pi
        lo, hi = (math.radians(v) for v in c.pitch_limits_deg)
        return heading_frame(yaw, min(max(pitch, lo), hi), self.robotiq and arm.flip)[0]

    def _in_window(self, arm: _Arm, k: int, dt: float, margin: float = 0.0) -> bool:
        """Slat ``k`` is still inside this arm's placement window ``dt`` seconds from now (with ``margin``)."""
        lo, hi = self.config.window
        y = float(self.env.process.carrier_xy(self.t + dt)[k][1])
        return lo - margin <= y <= hi + margin

    def _choose_slat(self, arm: _Arm, obs: dict, eta: float) -> int:
        """The empty, unclaimed slat this arm can seat a part on before it leaves its window or reaches the line."""
        c, p = self.config, self.env.process
        lo, hi = c.window
        judge_y = float(self._judge_xy[1])
        v = float(self._v[1])
        xy = p.carrier_xy(self.t + eta)
        best, best_y = -1, -math.inf
        for k in range(len(xy)):
            if obs["slat_parts"][k] >= 0 or any(a.slat == k for a in self.arms if a is not arm):
                continue
            y = float(xy[k][1])
            y_done = y + v * c.seat_time_s
            if y < lo or y_done > hi or y_done > judge_y - c.judge_margin:
                continue
            if y > best_y:
                best, best_y = k, y
        return best

    # ----------------------------------------------------------------- policy

    def act(self, obs: dict) -> np.ndarray:
        self.t = float(obs["time"])
        self._q = np.asarray(obs["robot_qpos_cmd"], dtype=float).copy()
        snap = self.env.process.snapshot()
        out = []
        for arm in self.arms:
            self._step_arm(arm, obs, snap)
            tcp = obs["tcp_pos"][arm.index]
            c = self.config
            # the correction learns the steady sag only while plan and tool are at rest (a moving tool's lag is not
            # sag, and integrating it winds the correction up); otherwise it is held, and let go when unloaded
            settled = (
                float(np.linalg.norm(tcp - arm.last_tcp)) < c.settled_speed * self.env.control_dt
                and float(np.linalg.norm(arm.vel)) < 1e-6
                and arm.joint_move is None
            )
            if arm.state in _SAG_LEARN and settled:
                arm.sag += c.sag_gain * (arm.pos - tcp)
                arm.sag *= min(1.0, c.sag_max / max(float(np.linalg.norm(arm.sag)), 1e-9))
            elif arm.state not in _LOADED:
                arm.sag *= 0.85
            arm.last_tcp = tcp.copy()
            out.append([*(arm.pos + arm.sag + arm.trim), *arm.quat, arm.grip])
        self.state = " ".join(f"{a.name}:{a.state}" for a in self.arms)
        return np.concatenate(out)

    def _regrip(self, arm: _Arm, tcp: np.ndarray, tcp_quat: np.ndarray, part: np.ndarray, snap) -> None:
        """Measure where the part sits in the jaws again and aim the place pose with it."""
        arm.held = quat_matrix(tcp_quat).T @ (part - tcp)
        arm.q_place = self._place_quat(arm, tcp_quat, _axis_x(snap.quat[arm.target]))
        arm.goal_quat = arm.q_place

    def _abort(self, arm: _Arm, why: str, cooldown: bool = True) -> None:
        self._stats[f"abort_{why}"] = self._stats.get(f"abort_{why}", 0) + 1
        if cooldown and arm.socket >= 0:
            self.cooldown[(arm.rack, arm.socket)] = self.t + self.config.retry_cooldown_s
        arm.target, arm.socket, arm.slat = -1, -1, -1
        arm.grip = self._half_command(arm, self.config.release_half)
        arm.joint_move = None
        arm.route, arm.line = [], None
        arm.trim[:] = 0.0
        self._go(arm, "retreat")

    def _step_arm(self, arm: _Arm, obs: dict, snap) -> None:
        c, p = self.config, self.env.process
        tcp = obs["tcp_pos"][arm.index]
        tcp_quat = obs["tcp_quat"][arm.index]
        i = arm.target
        part = snap.pos[i] if i >= 0 else np.zeros(3)
        st = arm.state
        demo = getattr(self, "demo", None)

        if st in _LOADED and st != "close":
            expected = tcp + quat_matrix(tcp_quat) @ arm.held
            if np.linalg.norm(part - expected) > c.lost_m:
                self._stats["lost"] += 1
                self._abort(arm, f"lost_{st}")
                return

        if st == "idle":
            # A parked arm can return from a refill while the other wrist
            # is still rotating a shaft across the inner rack approach.
            # Wait clear of its swept volume until the loaded turn finishes.
            if self.robotiq and self._owner not in (None, arm) and self._owner.state == "turn":
                return
            arm.grip = self._half_command(arm, c.grasp_half)
            s = self._next_socket(arm)
            # Both racks are upstream. The far arm's elbow crosses the
            # station arm's loaded sweep on the return to a full rack.
            # Yield even if restocking finished during withdrawal.
            restocked = self.robotiq and arm.flip and self._owner is arm and np.all(p.rack_stock[arm.rack] >= 0)
            if s < 0 or restocked:
                if self.robotiq:
                    arm.route = [
                        (
                            "joint",
                            self._w(arm, 0.33, arm.side * (0.63 if self.kuka else 0.52), 0.285),
                            heading_frame(-math.pi / 2, 0.20, arm.flip)[0],
                            RACK_SEED,
                        ),
                        ("free", None, None, None),
                    ]
                    self._go(arm, "park")
                elif self._owner is arm:
                    sx, sy, sz = c.side_pose
                    side = self._w(arm, sx, arm.side * sy, sz)
                    # With a closed batch, clear the line using the same reachable
                    # rack orientation as on approach. Rotating the release pose can
                    # fail IK indefinitely while the other arm holds the last shaft.
                    q = arm.quat if self.env.cfg.supply.refill_below else arm.q_rack
                    arm.route = [("joint", side, self._side_quat(arm, q), SIDE_SEED), ("free", None, None, None)]
                    self._go(arm, "park")
                return
            arm.target, arm.socket = int(p.rack_stock[arm.rack][s]), s
            if demo:
                # Keep the pads on the middle journal and the open jaws clear of the rack.
                arm.pitch_offset = math.radians(demo.rng.uniform(-1.0, 1.0))
                arm.depth_offset = demo.rng.uniform(-0.001, 0.001)
                arm.standoff_offset = demo.rng.uniform(-0.004, 0.006)
                arm.approach_rate = demo.rng.uniform(0.90, 1.02)
                demo.note(
                    "grasp",
                    arm=arm.index,
                    target=arm.target,
                    socket=s,
                    pitch_offset_rad=arm.pitch_offset,
                    depth_m=c.grasp_depth + arm.depth_offset,
                    standoff_m=c.standoff + arm.standoff_offset,
                    approach_rate=arm.approach_rate,
                )
            self._rack_pose(arm, snap)
            arm.route = self._approach_route(arm)
            self._stats["grasp_attempts"] += 1
            self._go(arm, "approach")
        elif st == "park":
            if self._follow(arm, loaded=False) is not False:
                self._go(arm, "idle")
        elif st == "approach":
            if snap.socket_of[i, 0] != arm.rack:
                self._abort(arm, "gone", cooldown=False)
                return
            done = self._follow(arm, loaded=False)
            if done is None:
                self._abort(arm, "unreachable")
            elif done:
                if demo and demo.mistake():
                    # A premature pinch at standoff misses the journal. Reopen before entering the comb.
                    arm.grip = self._half_command(arm, 0.005)
                    demo.note("mistake", arm=arm.index, target=i, name="premature_close")
                    self._go(arm, "empty_close")
                else:
                    self._at_standoff(arm)
        elif st == "empty_close":
            if self.t - arm.since >= c.close_s:
                arm.grip = self._half_command(arm, c.grasp_half)
                self._go(arm, "reopen")
        elif st == "reopen":
            if self.t - arm.since >= c.open_s:
                demo.note("recovery", arm=arm.index, target=i, name="reopen_at_standoff")
                self._at_standoff(arm)
        elif st == "pause":
            arm.pause_steps -= 1
            if arm.pause_steps == 0:
                self._go(arm, "insert")
        elif st == "insert":
            if snap.socket_of[i, 0] != arm.rack:
                self._abort(arm, "gone", cooldown=False)
                return
            self._rack_pose(arm, snap)
            arm.goal_quat = arm.q_rack
            self._move(arm, arm.grasp, c.reach_speed)
            if np.linalg.norm(tcp - arm.grasp) < c.grasp_tol:
                arm.half = c.grasp_half
                self._go(arm, "close")
            elif self.t - arm.since > 4.0:
                self._abort(arm, "insert")
        elif st == "close":
            arm.half = max(float(p.bindings.journal_r[i]) - c.squeeze, arm.half - c.close_speed * self.env.control_dt)
            arm.grip = self._half_command(arm, arm.half)
            self._move(arm, arm.pos, c.speed)
            if self.t - arm.since >= c.close_s:
                if self._finger_travel(arm) < c.min_grip_m:
                    self._stats["empty_grasps"] += 1
                    self._abort(arm, "empty")
                    return
                arm.held = quat_matrix(tcp_quat).T @ (part - tcp)
                axis = _axis_x(snap.quat[i])
                down = p.rack_down_sign(arm.rack)
                foot = part + down * axis * p.foot_dist(i, arm.rack)  # the lower end face, on the bay floor
                # the part pivots where its foot bears on the stop in front of it, not about the foot's centre
                pivot = foot + np.array([0.0, 0.0, c.pivot_h]) - arm.approach * c.foot_r
                lean = math.atan2(float(-down * axis @ arm.approach), float(-down * axis[2]))
                turn_axis = np.cross(arm.approach, np.array([0.0, 0.0, 1.0]))  # tips the top towards the robot
                angle = lean + math.radians(c.tilt_extra_deg)
                arm.tilt = (pivot, turn_axis / np.linalg.norm(turn_axis), angle, arm.pos.copy(), arm.quat.copy())
                self._stats["grasps"] += 1
                self._go(arm, "tilt")
        elif st == "tilt":
            pivot, axis, angle, p0, q0 = arm.tilt
            s = min(1.0, (self.t + self.env.control_dt - arm.since) / c.tilt_s)
            u = 3 * s * s - 2 * s * s * s
            a = angle * u
            arm.pos = (
                pivot + quat_matrix(axis_angle_quat(axis, a)) @ (p0 - pivot) + np.array([0.0, 0.0, c.tilt_rise * u])
            )
            arm.quat = quat_mul(axis_angle_quat(axis, a), q0)
            arm.goal_quat = arm.quat.copy()
            arm.vel = np.zeros(3)
            if s >= 1.0:
                arm.waypoint = arm.pos + np.array([0.0, 0.0, c.lift])
                self._go(arm, "lift")
        elif st == "lift":
            # done once the part's foot is clear of its stop and of the bay's lip: the loaded arm sags until the
            # correction has learnt it, so the planned lift alone does not tell
            foot_z = float(part[2] + p.rack_down_sign(arm.rack) * _axis_x(snap.quat[i])[2] * p.foot_dist(i, arm.rack))
            clear = foot_z > p.socket_foot(arm.rack, arm.socket)[2] + c.foot_clear
            if self._move(arm, arm.waypoint, c.lift_speed) and clear:
                arm.waypoint = arm.pos - c.pull * np.array([arm.approach[0], arm.approach[1], 0.0])
                self._go(arm, "pull")
            elif self.t - arm.since > 4.0:
                self._abort(arm, "lift")
                if self.env.backend_name == "steel":
                    # A blocked shaft can leave a large vertical tracking error. Unload
                    # the servo at the measured pose before withdrawing through the open bay.
                    arm.pos = tcp.copy()
                    arm.vel[:] = arm.sag[:] = 0.0
                    arm.quat = arm.goal_quat = tcp_quat.copy()
                    arm.waypoint = np.array([tcp[0], -(c.front_y - 0.02), tcp[2]])
                    self._go(arm, "backout")
        elif st == "backout":
            if self._move(arm, arm.waypoint, c.speed) and tcp[1] >= -c.front_y:
                self._go(arm, "idle")
        elif st == "pull":
            if self._move(arm, arm.waypoint, c.lift_speed * 1.5):
                if snap.socket_of[i, 0] >= 0:  # still standing in the rack: it did not come along
                    self._abort(arm, "stuck")
                    return
                self._stats["picks"] += 1
                arm.held = quat_matrix(tcp_quat).T @ (part - tcp)  # the part settled in the jaws: measure again
                arm.q_place = self._place_quat(arm, tcp_quat, _axis_x(snap.quat[i]))
                arm.route = self._carry_route(arm)
                self._go(arm, "turn")
        elif st == "turn":
            done = self._follow(arm, loaded=True)
            if done is None:
                self._abort(arm, "unreachable_turn")
            elif done:
                self._regrip(arm, tcp, tcp_quat, part, snap)  # the part may have turned in the jaws on the way
                arm.slat = -1
                self._go(arm, "carry")
        elif st in ("carry", "wait"):
            held_w = quat_matrix(arm.q_place) @ arm.held
            eta = 1.5
            if arm.slat >= 0 and (obs["slat_parts"][arm.slat] >= 0 or not self._in_window(arm, arm.slat, eta)):
                arm.slat = -1  # taken by the other arm, or it will have left this arm's reach: pick another
            if arm.slat < 0:
                arm.slat = self._choose_slat(arm, obs, eta + 1.0)
            if arm.slat < 0:  # nothing to load yet: wait over this arm's half of the conveyor
                if st != "wait":
                    self._go(arm, "wait")
                hold = np.array([p.bindings.conveyor_pos[0], -c.hold_y, c.carry_z]) - held_w
                self._move(arm, hold, c.carry_speed)
                return
            if st == "wait":
                self._go(arm, "carry")
            target = np.array([*p.carrier_xy(self.t + eta)[arm.slat], float(p.seat_z(i)) + c.hover])
            self._move(arm, target - held_w, c.carry_speed)
            if np.linalg.norm((part - target)[:2]) < 0.012 and abs(part[2] - target[2]) < 0.02:
                self._regrip(arm, tcp, tcp_quat, part, snap)
                arm.trim[:] = 0.0
                self._go(arm, "lower")
        elif st == "lower":
            k = arm.slat
            if obs["slat_parts"][k] >= 0 and obs["slat_parts"][k] != i:
                self._abort(arm, "slat_taken", cooldown=False)
                return
            if not self._in_window(arm, k, 0.0, margin=0.04):  # the slat ran out of reach before the part sat
                self._stats["slat_lost"] = self._stats.get("slat_lost", 0) + 1
                arm.slat = -1
                arm.trim[:] = 0.0
                self._go(arm, "carry")
                return
            slat = p.carrier_xy(self.t + self.env.control_dt)[k]
            held_w = quat_matrix(arm.q_place) @ arm.held
            seat = float(p.seat_z(i)) + 0.002
            elapsed = self.t - arm.since
            z_goal = max(seat, seat + c.hover - c.reach_speed * 0.5 * elapsed)
            # follow the slat, and correct with the measured part position (what the sag correction misses)
            err = np.array([slat[0] - part[0], slat[1] - part[1], z_goal - part[2]])
            arm.trim = np.clip(arm.trim + 0.10 * err, -0.02, 0.02)
            arm.pos = np.array([slat[0], slat[1], z_goal]) - held_w
            arm.vel = np.zeros(3)
            near = abs(part[2] - seat) < c.seat_tol and np.linalg.norm(part[:2] - slat) < c.seat_xy_tol
            if near or elapsed > c.lower_timeout_s:
                self._stats["placed"] += 1
                arm.half = self._finger_travel(arm) / 2.0
                self._go(arm, "release")
        elif st == "release":
            arm.half = min(c.release_half, arm.half + c.open_speed * self.env.control_dt)
            arm.grip = self._half_command(arm, arm.half)
            arm.pos = arm.pos + self._v * self.env.control_dt  # ride along with the slat while the jaws open
            if self.t - arm.since >= c.open_s:
                arm.target, arm.socket, arm.slat = -1, -1, -1
                self._go(arm, "retreat")
        elif st == "retreat":
            arm.grip = self._half_command(arm, c.release_half)
            arm.trim *= 0.8
            goal = np.array([arm.pos[0], arm.pos[1], max(arm.pos[2], c.carry_z + 0.08)])
            if arm.pos[1] < -c.front_y:  # backing out of the rack: straight out of its front first
                goal = np.array([arm.pos[0], -(c.front_y - 0.02), max(arm.pos[2], c.front_z - 0.04)])
            if self._move(arm, goal, c.speed) and float(np.linalg.norm(arm.trim)) < 1e-3:
                arm.trim[:] = 0.0
                arm.vel = np.zeros(3)
                self._go(arm, "idle")


_DEMO = ExpertConfig(
    window=(-0.37, 0.02),
    place_pitch_deg=81.0,
    seat_xy_tol=0.004,
    hold_y=0.18,
    seat_time_s=2.8,
    joint_speed_loaded=1.35,
    joint_speed=1.8,
    lift_speed=0.115,
    carry_speed=0.32,
)


def make_demo_expert() -> ScriptedExpert:
    """Reach the downstream end of the YAM placement window with a shallower wrist pitch."""
    return ScriptedExpert(_DEMO)
