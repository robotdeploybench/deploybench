"""Scripted expert of ArtichokeLoading-v0, a code-as-policy controller.

Each arm runs the same pick-and-place cycle on the heap half and loading position of its side:
reach through the access window with a pitched tool, pinch a head, pull out, wait over the
loading position and lower the head into an empty hole while following the turning plate. To end
up with heads well placed:

- it picks heads whose axis the wrist can turn upright from the grasp;
- while carrying, it turns the tool so the *measured* head axis points up (closed loop: a pinched
  head can swing about the closing axis);
- after opening, it backs out along the tool axis before lifting, so the jaws do not tip the head.

Privileged: it reads artichoke poses and hole positions from the simulator. It acts only through
the env's action space; it never moves a body. It is not a vision policy. It exists as a
reference and as a demonstration source.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from deploybench.tasks.artichoke.grasp import GripperProbe
from deploybench.tasks.common.control import (
    axis_angle_quat,
    heading_frame,
    quat_matrix,
    quat_mul,
    slerp_step,
    unit,
)
from deploybench.tasks.common.controllers import require_reference_robot

# finger joint positions of the open linear_4310 gripper (the reference robot's)
_OPEN_FINGERS = {"left_finger": 0.0475, "right_finger": 0.0475}
_UP = np.array([0.0, 0.0, 1.0])


@dataclass(frozen=True)
class ExpertConfig:
    speed: float = 0.45  # m/s: TCP command speed in free space
    carry_speed: float = 0.24  # m/s while a head is held
    reach_speed: float = 0.30  # m/s: final approach into the heap
    track_head: bool = True  # re-aim the final approach at the head's current position every step
    reach_s: float = 0.9  # s: longest final approach before closing or giving up
    turn_speed: float = 1.5  # rad/s: tool orientation command speed
    pitch_deg: float = 35.0  # tool pitch below horizontal at the gate waypoint
    pitches_deg: tuple[float, ...] = (50.0, 65.0, 35.0, 25.0)  # grasp pitches tried, in order
    candidates: int = 10  # heads examined per grasp decision
    # a reach that ends with the head this far below the pad centre (the pads sit on its upper cap: such
    # grasps were never released into a hole) is retried, turning this much steeper about the tool tip
    steepen_deg: float = 20.0
    stall_x_m: float = 0.02
    accept_score: float = 0.012  # stop examining heads once a grasp scores below this (m of overlap and bias)
    standoff: float = 0.065  # m: pre-grasp distance back along the tool axis
    give_up_m: float = 0.06  # m: skip closing if the tool stalls farther than this from the grasp
    grasp_depth: float = 0.005  # m: TCP target past the head centre along the tool axis
    aim_below: float = 0.012  # m: the grasp target sits this far under the head centre
    trim_gain: float = 0.15  # share of the remaining tool error added to the command per step
    trim_max: float = 0.03  # m
    # m per side around the head while reaching (negative: slightly inside the caliber); None: fully open
    jaw_clearance: float | None = -0.002
    arm_spacing: float = 0.15  # m: minimum distance between the two arms' targets in the heap
    close_s: float = 0.35
    squeeze: float = 0.020  # m: each pad is commanded this far inside the head caliber (a position servo, kp 2000 N/m)
    close_speed: float = 0.04  # m/s per pad: the jaw target closes at this speed (a step slams the pads into the head)
    open_s: float = 0.25
    gate_x: float = 0.47  # m: world x of the waypoint in front of the window
    gate_y: float = 0.17
    gate_z: float = 0.235
    mouth_x: float = 0.50  # m: the tool enters and leaves the window on a straight line from here
    mouth_min_y: float = 0.05  # m: the window crossing must lie at least this far on the arm's own side of y = 0
    mouth_max_z: float = 0.31  # m: higher entry lines would take the forearm into the front panel
    pull_speed: float = 0.16  # m/s: backing out of the heap with the head just gripped (faster, more heads slip out)
    retract_speed: float = 0.24  # m/s: leaving through the window with the head
    lift: float = 0.05  # m: rise while backing out of the heap
    exit_z: float = 0.235  # m: minimum height crossing the window sill with a head held
    max_pick_x: float = 0.72  # m: heads deeper than this are left for later
    hover_z: float = 0.11  # m: held head centre above the plate while waiting
    release_z: float = 0.035  # m: held head centre above the plate at release
    drop_s: float = 0.6  # time spent lowering onto the moving hole
    # release azimuth (left, right), + is upstream. Well before the sector edge (-11.25 deg): a hand still on the
    # head when the hole is judged gets it refused by the release gate
    place_angle_deg: tuple[float, float] = (12.0, 6.0)
    retry_cooldown_s: float = 8.0
    # jam watchdog: asked for a pose it cannot reach, the IK drives joints to their stops and the wrist camera wedges
    # against the arm; or the IK settles in another wrist branch and the tool no longer reaches its commands. A tool
    # this far from its command for this long gives up and returns to the gate posture *in joint space*: the
    # commanded joints are interpolated to the gate joints and every step sends their forward kinematics as the
    # tool pose (as the CamshaftTending expert's planned moves do), so the IK retraces the joints instead of
    # choosing a Cartesian path. That frees a wedged arm and undoes a flipped wrist (see _start_recovery)
    jam_m: float = 0.12  # m between the commanded and the measured tool position
    jam_s: float = 0.8
    recover_speed: float = 1.5  # rad/s: peak joint speed of the return (the IK allows 2 rad/s)
    recover_done_rad: float = 0.15  # the arm is back once every measured joint is this close to the goal
    # joints (0-based) moved alone to their gate value before the rest, one plan per attempt
    recover_plans: tuple[tuple[int, ...], ...] = ((3,), (5, 3), (5,))
    recover_step_s: float = 0.5  # s allowed after an intermediate move before going on regardless
    recover_extra_s: float = 1.5  # s allowed after the planned move for the joints to arrive, then it is planned again
    # head-up placing
    max_head_tilt_deg: float = 80.0  # heads lying further from head-up are picked only as a fallback
    min_release_pitch_deg: float = 5.0  # tool pitch below horizontal when releasing upright
    max_release_pitch_deg: float = 85.0
    max_release_roll_deg: float = 60.0  # tilt of the closing axis from horizontal
    upright_weight: float = 0.012  # grasp score (m of overlap) per radian of correction left over
    infeasible_penalty: float = 0.03  # grasp score added when the head cannot be set upright
    carry_turn_speed: float = 1.2  # rad/s while a head is held
    retreat_m: float = 0.07  # back along the tool axis after opening, before lifting
    hole_lead_s: float = 1.6  # a claimed hole must be at least this far (s) from the release azimuth
    # and at most this far: a head hovering over the plate waiting for its hole slips out of the jaws, so the arm
    # holds back at the gate until the hole is close
    hole_horizon_s: float = 2.4
    lead_from_travel: bool = True  # the minimum lead also covers the hand's travel to the release point
    lead_margin_s: float = 0.3
    check_feasible: bool = True  # pick the upright share at each hole claim by running the IK on the placing pose
    upright_scales: tuple[float, ...] = (1.0, 0.75, 0.5, 0.25, 0.0)
    feasibility_iters: int = 120
    feasible_pos_m: float = 0.01
    feasible_angle_rad: float = 0.1
    relax_unreachable: bool = False  # carry less upright when the IK cannot reach the commanded tool pose
    unreachable_m: float = 0.03  # m: commanded-vs-IK tool position error that counts as unreachable
    relax_step: float = 0.03  # per control step
    on_target_m: float = 0.06  # start lowering only if the head is this close (xy) to over the hole


def tool_quat(yaw: float, pitch: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(quat, approach axis, closing axis) of a tool heading ``yaw``, ``pitch`` below horizontal.

    The closing axis is horizontal, signed so that the YAM wrist roll stays inside its range.
    """
    return heading_frame(yaw, pitch)


def rotation_to_up(u: np.ndarray) -> tuple[np.ndarray, float]:
    """(unit axis, angle) of the smallest rotation that takes the unit vector ``u`` to +z."""
    cross = np.cross(u, _UP)
    n = float(np.linalg.norm(cross))
    angle = math.atan2(n, float(u[2]))
    axis = cross / n if n > 1e-9 else np.array([1.0, 0.0, 0.0])
    return axis, angle


def upright_tool(
    quat: np.ndarray, head_axis: np.ndarray, yaw: float, c: ExpertConfig, max_fraction: float = 1.0
) -> tuple[np.ndarray, float]:
    """Tool orientation that turns the held head upright, and the correction left over (rad).

    ``quat`` is the tool orientation at which the head points along ``head_axis``. Turning about
    the vertical keeps a head upright, so the tool heading is then free: it is set to ``yaw``.
    The correction is cut back until the tool pitch and the closing-axis roll are within limits;
    ``max_fraction`` caps it from the start.
    """
    axis, angle = rotation_to_up(head_axis)
    for fraction in np.linspace(max_fraction, 0.0, 11):
        q = quat_mul(axis_angle_quat(axis, fraction * angle), quat)
        rot = quat_matrix(q)
        pitch = math.degrees(math.asin(float(np.clip(-rot[2, 2], -1.0, 1.0))))
        roll = math.degrees(math.asin(float(np.clip(abs(rot[2, 1]), 0.0, 1.0))))
        if c.min_release_pitch_deg <= pitch <= c.max_release_pitch_deg and roll <= c.max_release_roll_deg:
            turn = yaw - math.atan2(rot[1, 2], rot[0, 2])
            return unit(quat_mul(axis_angle_quat(_UP, turn), q)), float((1.0 - fraction) * angle)
    return tool_quat(yaw, math.radians(40.0))[0], angle


class _Arm:
    def __init__(self, index: int, name: str, side: float, base: np.ndarray) -> None:
        self.index, self.name, self.side, self.base = index, name, side, base
        self.state = "gate"
        self.since = 0.0
        self.pos = np.zeros(3)
        self.quat = np.zeros(4)
        self.grip = -1.0
        self.target = -1  # artichoke index
        self.hole = -1
        self.path: dict = {}
        self.trim = np.zeros(3)  # integral correction of the commanded tool position
        self.held_offset = np.zeros(3)  # head centre - TCP, measured after the lift
        self.upright_scale = 1.0  # share of the upright correction asked of the wrist while carrying
        self.rec: dict | None = None  # the open grasp attempt record
        self.home: tuple[np.ndarray, np.ndarray] | None = None  # start pose of the tool
        self.stuck_since: float | None = None
        self.joint_move: tuple[np.ndarray, np.ndarray, float, float] | None = None  # recovery: q0, q1, t0, duration
        self.route: list[np.ndarray] = []  # recovery: joint goals still to visit
        self.tries = 0  # recovery plans since the arm last worked
        self.q_gate = np.zeros(0)  # joints at the gate waypoint


class ScriptedExpert:
    """Controller (``reset(env, obs)``, ``act(obs)``) for the bimanual reference robot.

    The gripper joint names and open travel are those of the i2rt YAM card; any other card is rejected.
    """

    name = "artichoke_scripted_expert"
    kind = "scripted"
    version = "0.7"

    def __init__(self, config: ExpertConfig | None = None) -> None:
        self.config = config or ExpertConfig()
        self.state = "init"
        self._stats: dict[str, int] = {}

    def stats(self) -> dict:
        return {**self._stats, "config": asdict(self.config)}

    def annotate(self) -> dict:
        """Per-arm phase, target artichoke and claimed hole (-1: none), for recorded demonstrations."""
        return {
            "arm_state": [a.state for a in self.arms],
            "arm_target": [a.target for a in self.arms],
            "arm_hole": [a.hole for a in self.arms],
        }

    def reset(self, env, obs: dict) -> None:
        require_reference_robot(env)
        self.env = env
        self.t = float(obs["time"])
        self._q_start = np.asarray(obs["robot_qpos_cmd"], dtype=float).copy()
        self._q_cmd = self._q_start.copy()  # commanded joints, from the observation
        self._q_real = np.asarray(obs["robot_qpos"], dtype=float).copy()
        poses = env.commanded_tcp_poses()
        self.arms = []
        for k, name in enumerate(env.arm_names):
            side = 1.0 if poses[name][0][1] > 0 else -1.0
            arm = _Arm(k, name, side, np.array([env.scene.robot_pos[0], side * 0.305]))
            arm.pos, arm.quat = poses[name][0].copy(), poses[name][1].copy()
            arm.home = (arm.pos.copy(), arm.quat.copy())
            self.arms.append(arm)
        self.probes = [self._probe(env, k) for k in range(len(self.arms))]
        m = env.sim.model
        self._qadr = np.array([m.joint(j).qposadr[0] for j in env.robot_joints])
        self._finger_adr = [
            [
                m.joint(env.embodiment.prefix + env.embodiment.arms[k].tcp_site.rsplit("/", 1)[0] + "/" + j).qposadr[0]
                for j in _OPEN_FINGERS
            ]
            for k in range(len(self.arms))
        ]
        self._arm_geoms = []
        for k in range(len(self.arms)):
            prefix = env._tcp_sites[k].rsplit("/", 1)[0] + "/"
            self._arm_geoms.append(
                [
                    g
                    for g in range(m.ngeom)
                    if m.body(int(m.geom_bodyid[g])).name.startswith(prefix)
                    and (m.geom_contype[g] or m.geom_conaffinity[g])
                    and not m.body(int(m.geom_bodyid[g])).name.endswith(("arm", "base"))
                ]
            )
        for arm in self.arms:
            arm.q_gate = self._gate_joints(arm)
        self.cooldown: dict[int, float] = {}
        self.place_owner: int | None = None
        self.claimed_holes: set[int] = set()
        self._stats = dict.fromkeys(("pick_attempts", "picks", "releases", "lost", "jams", "replans"), 0)
        self.attempts: list[dict] = []  # one record per grasp attempt: outcome and measurements
        self.radius = np.asarray(env.process.bindings.head_radius)

    @staticmethod
    def _probe(env, k: int) -> GripperProbe:
        emb = env.embodiment
        arm = emb.arms[k]
        side = arm.tcp_site.rsplit("/", 1)[0] + "/"
        fingers = {emb.prefix + side + j: v for j, v in _OPEN_FINGERS.items()}
        return GripperProbe(env.sim.model, env.sim.data, env._tcp_sites[k], fingers, env.process.bindings.bodies)

    # ----------------------------------------------------------------- motion

    def _move(self, arm: _Arm, pos: np.ndarray, quat: np.ndarray, speed: float) -> bool:
        """Advance the commanded pose toward the goal; True once the command has arrived."""
        d = pos - arm.pos
        n = float(np.linalg.norm(d))
        step = speed * self.env.control_dt
        arm.pos = pos.copy() if n <= step else arm.pos + d * (step / n)
        arm.quat = slerp_step(arm.quat, quat, self.config.turn_speed * self.env.control_dt)
        return n <= step and abs(float(np.dot(arm.quat, quat))) > 0.9999

    def _exit_point(self, arm: _Arm) -> np.ndarray:
        """Back along the tool heading to the mouth of the window, keeping the current height or above."""
        z = arm.path["axis"]
        heading = z[:2] / max(float(z[0]), 0.2)
        back = max(float(arm.pos[0]) - self.config.mouth_x, 0.0)
        return np.array([arm.pos[0] - back, arm.pos[1] - back * heading[1], max(float(arm.pos[2]), self.config.exit_z)])

    def _go(self, arm: _Arm, state: str) -> None:
        arm.state, arm.since = state, self.t

    def _servo(self, arm: _Arm, tcp: np.ndarray, goal: np.ndarray, quat: np.ndarray, speed: float) -> bool:
        """Move toward ``goal`` and, once the command is near it, trim out the arm's steady error."""
        c = self.config
        if np.linalg.norm(arm.pos - arm.trim - goal) < 0.02:
            arm.trim += c.trim_gain * (goal - tcp)
            arm.trim *= min(1.0, c.trim_max / max(float(np.linalg.norm(arm.trim)), 1e-9))
        return self._move(arm, goal + arm.trim, quat, speed)

    def _gate(self, arm: _Arm) -> tuple[np.ndarray, np.ndarray]:
        c = self.config
        p = np.array([c.gate_x, arm.side * c.gate_y, c.gate_z])
        yaw = math.atan2(p[1] - arm.base[1], p[0] - arm.base[0])
        return p, tool_quat(yaw, math.radians(c.pitch_deg))[0]

    # ----------------------------------------------------------------- perception (privileged)

    def _head_axis(self, snap, art: int) -> np.ndarray:
        return quat_matrix(snap.quat[art])[:, 2]

    def _station_yaw(self, arm, point: np.ndarray) -> float:
        return math.atan2(point[1] - arm.base[1], point[0] - arm.base[0])

    def _release_heading(self, arm) -> float:
        """Tool heading over the loading station, before a hole is claimed."""
        return self._station_yaw(arm, self.env.process.loading_station())

    def _upright_cost(self, arm, quat: np.ndarray, head_axis: np.ndarray) -> float:
        c = self.config
        _, left = upright_tool(quat, head_axis, self._release_heading(arm), c)
        return c.upright_weight * left + (c.infeasible_penalty if left > math.radians(25.0) else 0.0)

    def _choose_target(self, arm, snap) -> bool:
        """The head, tool heading and pitch whose approach overlaps the heap and machine least,
        also favouring grasps that can end upright."""
        c = self.config
        heads = snap.head
        live = np.flatnonzero(snap.in_pile)
        usable = [
            int(i)
            for i in live
            if heads[i][0] <= c.max_pick_x
            and arm.side * heads[i][1] >= -0.01
            and self.cooldown.get(int(i), -1.0) <= self.t
            and 2 * self.radius[i] <= 0.086
            and all(a.target < 0 or np.linalg.norm(heads[a.target] - heads[i]) > c.arm_spacing for a in self.arms)
        ]
        tilt = {i: math.acos(float(np.clip(self._head_axis(snap, i)[2], -1.0, 1.0))) for i in usable}
        # reachable heads first (front and top), and among them the ones closest to head-up
        usable.sort(key=lambda i: (heads[i][0] - 0.58) - 2.5 * (heads[i][2] - 0.14) + 0.08 * tilt[i])
        near_up = [i for i in usable if tilt[i] <= math.radians(c.max_head_tilt_deg)]
        probe = self.probes[arm.index]
        probe.refresh()
        best = None
        for group in (near_up, [i for i in usable if i not in near_up]):
            for rank, i in enumerate(group[: c.candidates]):
                h = heads[i]
                u = self._head_axis(snap, i)
                near = live[(live != i) & (np.linalg.norm(heads[live] - h, axis=1) < 0.16)]
                base_yaw = self._station_yaw(arm, h)
                for pitch_deg in c.pitches_deg:
                    for dyaw in (0.0, -0.4, 0.4, -0.8, 0.8):
                        quat, z, y = tool_quat(base_yaw + dyaw, math.radians(pitch_deg))
                        rot = np.stack([np.cross(y, z), y, z], axis=1)
                        bias = 0.002 * rank + 0.004 * abs(dyaw) + self._upright_cost(arm, quat, u)
                        limit = np.inf if best is None else best[0] - bias
                        if limit <= 0:
                            continue
                        grasp = h + z * c.grasp_depth
                        pre = grasp - z * c.standoff
                        mouth = self._mouth(pre, z)
                        if mouth[2] > c.mouth_max_z or arm.side * mouth[1] < c.mouth_min_y:
                            continue
                        score = bias + probe.overlap(
                            grasp, rot, near, stop_above=limit, half_opening=self._half_opening(i)
                        )
                        if best is None or score < best[0]:
                            points = (grasp, pre, (pre + mouth) / 2, mouth)
                            score += 4.0 * self._arm_overlap(arm, quat, points)
                            if best is None or score < best[0]:
                                best = (score, i, quat, z)
                if best is not None and best[0] < c.accept_score:
                    break
            if best is not None:
                break
        if best is None:
            return False
        _, arm.target, quat, z = best
        arm.path = {"quat": quat, "axis": z}
        return True

    def _half_opening(self, art: int) -> float:
        """Finger travel (m) while reaching for head ``art``."""
        full = _OPEN_FINGERS["left_finger"]
        clearance = self.config.jaw_clearance
        return full if clearance is None else min(full, float(self.radius[art]) + clearance)

    def _jaw_command(self, arm: _Arm, art: int) -> float:
        """Action value (-1 open, +1 closed) that leaves the jaws just wider than head ``art``."""
        _, (open_, closed) = self.env._grippers[arm.index]
        return 2.0 * (self._half_opening(art) - open_) / (closed - open_) - 1.0

    def _finger_sum(self, arm: _Arm) -> float:
        """Sum of the two finger joint positions (m): 0.095 open, about twice the head radius when it is gripped."""
        return float(sum(self.env.sim.data.qpos[a] for a in self._finger_adr[arm.index]))

    def _close_jaws(self, arm: _Arm, art: int) -> None:
        """Ramp the jaw target to ``squeeze`` inside head ``art``'s caliber at ``close_speed`` (not fully closed)."""
        _, (open_, closed) = self.env._grippers[arm.index]
        goal = 2.0 * (float(self.radius[art]) - self.config.squeeze - open_) / (closed - open_) - 1.0
        step = self.config.close_speed * self.env.control_dt * 2.0 / (open_ - closed)  # command units per control step
        arm.grip = min(goal, arm.grip + step)

    def _mouth(self, pre: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Point at the mouth of the window, back from the pre-grasp along the tool axis."""
        back = max(0.0, (pre[0] - self.config.mouth_x) / max(float(z[0]), 0.2))
        return pre - z * back

    def _arm_overlap(self, arm: _Arm, quat: np.ndarray, points) -> float:
        """Machine overlap of the whole arm at the IK solutions for the tool at ``points``."""
        env, probe = self.env, self.probes[arm.index]
        name = env.arm_names[arm.index]
        total, q = 0.0, env._q_cmd.copy()
        for point in reversed(points):  # outermost first, as the arm travels in
            target = {name: env._to_mount(point, quat)}
            for _ in range(30):
                q_next = env.ik.solve(q, target)
                done = np.max(np.abs(q_next - q)) < 2e-3
                q = q_next
                if done:
                    break
            sl = env.ik.arm_slices[name]
            total += probe.arm_overlap(self._qadr[sl], q[sl], self._arm_geoms[arm.index])
        return total

    def _hole_at(self, hole: int, dt_ahead: float = 0.0) -> np.ndarray:
        p = self.env.process
        omega = 2 * math.pi / p.cfg.geom.n_holes / p.cfg.machine.index_period_s
        return p.hole_positions(p.plate_angle + omega * dt_ahead)[hole]

    def _servo_target(self, hole: int) -> np.ndarray:
        """Lead the moving seat by the estimated 80 ms actuator lag."""
        return self._hole_at(hole, 0.08)

    def _hole_azimuth(self, hole: int) -> float:
        """Degrees upstream of the loading station (+y side), in [-180, 180)."""
        c = self.env.process.bindings.machine_pos
        h = self._hole_at(hole)
        a = math.degrees(math.atan2(h[1] - c[1], h[0] - c[0]))  # station is at 180 deg
        return (180.0 - a + 180.0) % 360.0 - 180.0

    def _choose_hole(self, arm, snap) -> bool:
        """The soonest empty hole that leaves enough time to get the head over it."""
        c, p = self.config, self.env.process
        n = p.cfg.geom.n_holes
        deg_per_s = 360.0 / n / p.cfg.machine.index_period_s
        occupied = snap.occupancy(n)
        goal = c.place_angle_deg[0 if arm.side > 0 else 1]
        waits = [
            ((self._hole_azimuth(h) - goal) / deg_per_s, h)
            for h in range(n)
            if not occupied[h] and h not in self.claimed_holes
        ]
        lead = c.hole_lead_s
        if c.lead_from_travel and waits:
            # the release point is the same for every hole: the hand must be over it, with the head, by the drop
            h = waits[0][1]
            point = self._hole_at(h, (self._hole_azimuth(h) - goal) / deg_per_s)
            offset = snap.head[arm.target] - arm.pos
            travel = float(np.linalg.norm(point + np.array([0.0, 0.0, c.hover_z]) - offset - arm.pos)) / c.carry_speed
            lead = max(lead, travel + c.drop_s + c.lead_margin_s)
        best = min((w for w in waits if lead <= w[0] <= c.hole_horizon_s), default=None)
        if best is None:
            return False
        arm.hole = best[1]
        self.claimed_holes.add(arm.hole)
        return True

    def _release_point(self, arm: _Arm) -> np.ndarray:
        """World point of the claimed hole when it is at this arm's release azimuth."""
        c, p = self.config, self.env.process
        deg_per_s = 360.0 / p.cfg.geom.n_holes / p.cfg.machine.index_period_s
        goal = c.place_angle_deg[0 if arm.side > 0 else 1]
        return self._hole_at(arm.hole, (self._hole_azimuth(arm.hole) - goal) / deg_per_s)

    # ----------------------------------------------------------------- carrying upright

    def _carry_quat(self, arm, obs: dict, snap, yaw: float, scale: float | None = None) -> np.ndarray:
        """Tool orientation that makes the measured head axis vertical."""
        tool = quat_matrix(obs["tcp_quat"][arm.index])
        in_tool = tool.T @ self._head_axis(snap, arm.target)  # head axis seen from the tool, now
        previous = arm.path.get("in_tool")
        arm.path["in_tool"] = in_tool if previous is None else unit(previous + 0.3 * (in_tool - previous))
        grasp_quat = arm.path["quat"]
        if self.config.relax_unreachable:
            # the arm's IK cannot always reach an upright pose: when the commanded tool pose is not met, ask for less
            name = self.env.arm_names[arm.index]
            miss = float(np.linalg.norm(arm.pos - self.env.commanded_tcp_poses()[name][0]))
            if miss > self.config.unreachable_m:
                arm.upright_scale = max(0.0, arm.upright_scale - self.config.relax_step)
        return upright_tool(
            grasp_quat,
            quat_matrix(grasp_quat) @ arm.path["in_tool"],
            yaw,
            self.config,
            arm.upright_scale if scale is None else scale,
        )[0]

    def _feasible_scale(self, arm, obs: dict, snap) -> float:
        """Largest share of the upright correction whose lowest placing pose the arm's IK reaches.

        The IK is run on a copy of the commanded joints; an unreachable pose would leave the wrist
        far from its command (and sometimes wedged), so the head is then carried less upright.
        """
        c, env = self.config, self.env
        name = env.arm_names[arm.index]
        point = self._release_point(arm)
        yaw = self._station_yaw(arm, point)
        low = point + np.array([0.0, 0.0, c.release_z]) - (snap.head[arm.target] - obs["tcp_pos"][arm.index])
        for scale in c.upright_scales:
            quat = self._carry_quat(arm, obs, snap, yaw, scale)
            target = {name: env._to_mount(low, quat)}
            q = env._q_cmd.copy()
            for _ in range(c.feasibility_iters):
                q_next = env.ik.solve(q, target)
                done = float(np.max(np.abs(q_next - q))) < 1e-3
                q = q_next
                if done:
                    break
            pos, rot = env.ik.tcp_poses(q)[name]
            angle = 2.0 * math.acos(min(1.0, abs(float(np.dot(rot, target[name][1])))))
            if np.linalg.norm(pos - target[name][0]) < c.feasible_pos_m and angle < c.feasible_angle_rad:
                return float(scale)
        return 0.0

    def _lost(self, arm, obs: dict, snap) -> bool:
        return bool(np.linalg.norm(snap.head[arm.target] - obs["tcp_pos"][arm.index]) > 0.08)

    def _turn(self, arm, pos: np.ndarray, quat: np.ndarray, speed: float) -> bool:
        """Move toward the pose, turning no faster than a held head tolerates."""
        slow = slerp_step(arm.quat, quat, self.config.carry_turn_speed * self.env.control_dt)
        return self._move(arm, pos, slow, speed)

    # ----------------------------------------------------------------- policy

    def act(self, obs: dict) -> np.ndarray:
        self.t = float(obs["time"])
        self._q_cmd = np.asarray(obs["robot_qpos_cmd"], dtype=float)
        self._q_real = np.asarray(obs["robot_qpos"], dtype=float)
        snap = self.env.process.snapshot()
        for arm in self.arms:
            self._watch_jam(arm, obs)
            self._step_arm(arm, obs, snap)
        self.state = " ".join(f"{a.name}:{a.state}" for a in self.arms)
        return np.concatenate([[*a.pos, *a.quat, a.grip] for a in self.arms])

    def _joints(self, arm: _Arm) -> slice:
        return self.env.ik.arm_slices[arm.name]

    def _fk(self, arm: _Arm, q_arm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """World tool pose of ``arm`` at the joint positions ``q_arm``."""
        env = self.env
        q = self._q_cmd.copy()
        q[self._joints(arm)] = q_arm
        pos, quat = env.ik.tcp_poses(q)[arm.name]
        return env._mount_rot @ pos + env._mount_pos, unit(quat_mul(env._mount_quat, quat))

    def _gate_joints(self, arm: _Arm) -> np.ndarray:
        """Joints of ``arm`` with the tool at its gate waypoint, solved from the start posture (the usual wrist branch)."""
        env = self.env
        q = self._q_start.copy()
        target = {arm.name: env._to_mount(*self._gate(arm))}
        for _ in range(200):
            q_next = env.ik.solve(q, target)
            done = float(np.max(np.abs(q_next - q))) < 1e-4
            q = q_next
            if done:
                break
        return q[self._joints(arm)].copy()

    def _start_recovery(self, arm: _Arm) -> None:
        """Plan the joint-space return to the gate posture.

        First to the measured joints, which takes the servo load off a wedged arm. Then the wrist joints of the plan
        go to their gate values, one at a time and alone: turning joint 4 back unhooks the wrist camera from the
        arm's own link 2 (opening the elbow first presses it in harder) and from the top of the access window. Then
        all joints go to the gate posture. A plan that fails is followed by the next one of ``recover_plans``.
        """
        c = self.config
        q = self._q_real[self._joints(arm)].copy()
        arm.route = [q.copy()]
        for joint in c.recover_plans[arm.tries % len(c.recover_plans)]:
            q[joint] = arm.q_gate[joint]
            arm.route.append(q.copy())
        arm.route.append(arm.q_gate)
        arm.tries += 1
        self._next_joint_move(arm)

    def _next_joint_move(self, arm: _Arm) -> None:
        q0 = self._q_cmd[self._joints(arm)].copy()
        q1 = arm.route.pop(0)
        duration = max(
            0.3, 1.5 * float(np.abs(q1 - q0).max()) / self.config.recover_speed
        )  # smoothstep: peak 1.5x mean
        arm.joint_move = (q0, q1, self.t, duration)

    def _recover(self, arm: _Arm) -> None:
        c = self.config
        q0, q1, t0, duration = arm.joint_move
        s = min(1.0, (self.t + self.env.control_dt - t0) / duration)
        arm.pos, arm.quat = self._fk(arm, q0 + (3 * s * s - 2 * s * s * s) * (q1 - q0))
        if s < 1.0:
            return
        if float(np.abs(self._q_real[self._joints(arm)] - q1).max()) < c.recover_done_rad:
            if arm.route:
                self._next_joint_move(arm)
            else:
                arm.joint_move, arm.tries = None, 0
                self._go(arm, "gate")
        elif arm.route and self.t - t0 > duration + c.recover_step_s:
            self._next_joint_move(arm)
        elif self.t - t0 > duration + c.recover_extra_s:  # the IK left the planned joints, or the arm is still held
            self._stats["replans"] += 1
            self._start_recovery(arm)

    def _watch_jam(self, arm: _Arm, obs: dict) -> None:
        c = self.config
        if arm.state == "recover" or np.linalg.norm(obs["tcp_pos"][arm.index] - arm.pos) < c.jam_m:
            arm.stuck_since = None
            return
        if arm.stuck_since is None:
            arm.stuck_since = self.t
        elif self.t - arm.stuck_since >= c.jam_s:
            self._stats["jams"] += 1
            arm.stuck_since = None
            self._abort(arm, "recover", "jam")
            arm.trim = np.zeros(3)
            self._start_recovery(arm)

    def _end_attempt(self, arm: _Arm, outcome: str) -> None:
        if arm.rec is not None:
            arm.rec.setdefault("outcome", outcome)
            arm.rec = None

    def _abort(self, arm: _Arm, state: str, outcome: str = "abort") -> None:
        self._end_attempt(arm, outcome)
        if arm.target >= 0:
            self.cooldown[arm.target] = self.t + self.config.retry_cooldown_s
        arm.target = -1
        self._release_claims(arm)
        arm.grip = -1.0
        self._go(arm, state)

    def _release_claims(self, arm: _Arm) -> None:
        if arm.hole >= 0:
            self.claimed_holes.discard(arm.hole)
            arm.hole = -1
        if self.place_owner == arm.index:
            self.place_owner = None

    def _step_arm(self, arm: _Arm, obs: dict, snap) -> None:
        c = self.config
        age = self.t - arm.since
        tcp = obs["tcp_pos"][arm.index]
        gate_pos, gate_quat = self._gate(arm)

        if arm.state == "recover":
            self._recover(arm)

        elif arm.state == "gate":
            if self._move(arm, gate_pos, gate_quat, c.speed) and self._choose_target(arm, snap):
                pre = snap.head[arm.target] + arm.path["axis"] * (c.grasp_depth - c.standoff)
                arm.path["mouth"] = self._mouth(pre, arm.path["axis"])
                arm.grip = self._jaw_command(arm, arm.target)
                self._go(arm, "mouth")

        elif arm.state == "mouth":
            if not snap.in_pile[arm.target] or age > 3.0:
                self._abort(arm, "exit")
            elif self._move(arm, arm.path["mouth"], arm.path["quat"], c.speed) and (
                np.linalg.norm(tcp - arm.path["mouth"]) < 0.03
            ):
                self._go(arm, "pre")

        elif arm.state == "pre":
            z, quat = arm.path["axis"], arm.path["quat"]
            goal = snap.head[arm.target] + z * (c.grasp_depth - c.standoff)
            if not snap.in_pile[arm.target] or age > 3.0:
                self._abort(arm, "exit")
            elif self._move(arm, goal, quat, c.speed) and np.linalg.norm(tcp - goal) < 0.025:
                arm.path["grasp"] = snap.head[arm.target] + z * c.grasp_depth - np.array([0.0, 0.0, c.aim_below])
                arm.trim = np.zeros(3)
                self._stats["pick_attempts"] += 1
                heads, h = snap.head, snap.head[arm.target]
                gap = np.linalg.norm(heads[snap.in_pile] - h, axis=1)
                arm.upright_scale = 1.0
                arm.rec = {
                    "arm": arm.index,
                    "art": int(arm.target),
                    "t": self.t,
                    "head": [round(float(v), 3) for v in h],
                    "n_near_10": int(np.sum(gap < 0.10)) - 1,
                    "n_above": int(np.sum((gap < 0.12) & (heads[snap.in_pile][:, 2] > h[2] + 0.02))),
                    "pitch_deg": round(math.degrees(math.asin(float(-arm.path["axis"][2]))), 1),
                }
                self.attempts.append(arm.rec)
                self._go(arm, "reach")

        elif arm.state == "reach":
            if c.track_head:  # a touched head shifts in the heap: aim at where it is now
                arm.path["grasp"] = (
                    snap.head[arm.target] + arm.path["axis"] * c.grasp_depth - np.array([0.0, 0.0, c.aim_below])
                )
            self._servo(arm, tcp, arm.path["grasp"], arm.path["quat"], c.reach_speed)
            miss = np.linalg.norm(tcp - arm.path["grasp"])
            if age > c.reach_s and miss > c.give_up_m:
                self._abort(arm, "exit", "reach_abandoned")
            elif miss < 0.007 or age > c.reach_s:
                under = float(quat_matrix(obs["tcp_quat"][arm.index])[:, 0] @ (snap.head[arm.target] - tcp))
                # measurements only: head offset from the pad centre along the tool's up axis, TCP height over the head
                arm.rec["under_cm"] = round(100 * under, 1)
                arm.rec["tcp_above_cm"] = round(100 * float(tcp[2] - snap.head[arm.target][2]), 1)
                if c.steepen_deg and under < -c.stall_x_m and not arm.path.get("steepened"):
                    z = arm.path["axis"]
                    pitch = math.degrees(math.asin(float(-z[2]))) + c.steepen_deg
                    quat, z, _ = tool_quat(math.atan2(z[1], z[0]), math.radians(min(pitch, 80.0)))
                    arm.path.update(quat=quat, axis=z, steepened=True)
                    arm.rec["steepened"] = round(pitch, 1)
                    arm.trim = np.zeros(3)
                    self._go(arm, "reach")
                else:
                    self._go(arm, "close")

        elif arm.state == "close":
            self._close_jaws(arm, arm.target)
            if age >= c.close_s:
                if arm.rec is not None:
                    arm.rec["fingers_closed"] = round(self._finger_sum(arm), 4)
                arm.path["lift"] = arm.path["grasp"] - arm.path["axis"] * c.standoff + np.array([0.0, 0.0, c.lift])
                self._go(arm, "pull")

        elif arm.state == "pull":
            arrived = self._move(arm, arm.path["lift"], arm.path["quat"], c.pull_speed)
            if arrived or age > 1.5:
                offset = snap.head[arm.target] - tcp
                if arm.rec is not None:
                    arm.rec["fingers_pulled"] = round(self._finger_sum(arm), 4)
                    arm.rec["pull_offset"] = round(float(np.linalg.norm(offset)), 3)
                if np.linalg.norm(offset) < 0.06:
                    self._stats["picks"] += 1
                    arm.path["out"] = self._exit_point(arm)
                    self._go(arm, "retract")
                else:
                    self._abort(arm, "exit", "no_head")

        elif arm.state == "exit":  # empty gripper: back out along the line it came in on
            if "out" not in arm.path:
                arm.path["out"] = self._exit_point(arm)
            if (self._move(arm, arm.path["out"], arm.path["quat"], c.speed) and age > 0.2) or age > 2.0:
                self._go(arm, "gate")

        elif arm.state == "carry":
            if self._lost(arm, obs, snap):
                self._stats["lost"] += 1
                self._abort(arm, "gate", "lost_carry")
                return
            self._turn(arm, gate_pos, self._carry_quat(arm, obs, snap, self._release_heading(arm)), c.carry_speed)
            if np.linalg.norm(arm.pos - gate_pos) < 1e-6:
                self._go(arm, "wait")

        elif arm.state == "retract":  # loaded: leave through the window without turning the tool
            if np.linalg.norm(snap.head[arm.target] - tcp) > 0.08:
                self._stats["lost"] += 1
                if arm.rec is not None:
                    arm.rec.update(
                        lost_after_s=round(age, 2),
                        lost_fingers=round(self._finger_sum(arm), 4),
                        lost_tcp_x=round(float(tcp[0]), 3),
                    )
                self._abort(arm, "exit", "lost_retract")
            elif (
                self._move(arm, arm.path["out"], arm.path["quat"], c.retract_speed)
                and np.linalg.norm(tcp - arm.path["out"]) < 0.04
            ) or age > 2.0:
                self._go(arm, "carry")

        elif arm.state == "wait":
            if self._lost(arm, obs, snap):
                self._stats["lost"] += 1
                self._abort(arm, "gate", "lost_wait")
                return
            self._turn(arm, gate_pos, self._carry_quat(arm, obs, snap, self._release_heading(arm)), c.carry_speed)
            if self.place_owner is None and self._choose_hole(arm, snap):
                self.place_owner = arm.index
                if c.check_feasible:
                    arm.upright_scale = self._feasible_scale(arm, obs, snap)
                arm.held_offset = snap.head[arm.target] - tcp
                self._go(arm, "hover")

        elif arm.state in ("hover", "drop"):
            self._place_upright(arm, obs, snap)

        elif arm.state == "release":
            arm.grip = -1.0
            goal = self._servo_target(arm.hole) + np.array([0.0, 0.0, c.release_z]) - arm.held_offset
            self._move(arm, goal, arm.quat.copy(), c.speed)
            if age >= c.open_s:
                axis = quat_matrix(arm.quat)[:, 2]
                arm.path["back"] = arm.pos - c.retreat_m * axis
                arm.path["up"] = arm.path["back"] + np.array([-0.02, 0.0, 0.12])
                self._go(arm, "up")

        elif arm.state == "up":
            if "back" in arm.path:  # back out along the tool axis before lifting
                if self._move(arm, arm.path["back"], arm.quat.copy(), c.reach_speed):
                    del arm.path["back"]
            elif self._move(arm, arm.path["up"], arm.quat.copy(), c.speed):
                self._end_attempt(arm, "released")
                arm.target = -1
                self._release_claims(arm)
                self._go(arm, "gate")

    def _place_upright(self, arm, obs: dict, snap) -> None:
        """Follow the turning hole and lower the head onto it, head-up."""
        c = self.config
        if self._lost(arm, obs, snap):
            self._stats["lost"] += 1
            self._abort(arm, "gate", "lost_place")
            return
        tcp = obs["tcp_pos"][arm.index]
        point = self._release_point(arm)
        quat = self._carry_quat(arm, obs, snap, self._station_yaw(arm, point))
        # steer the held head, not the TCP: use its measured offset
        arm.held_offset += 0.3 * (snap.head[arm.target] - tcp - arm.held_offset)
        goal_az = c.place_angle_deg[0 if arm.side > 0 else 1]
        machine = self.env.process.cfg
        deg_per_s = 360.0 / machine.geom.n_holes / machine.machine.index_period_s
        to_go = (self._hole_azimuth(arm.hole) - goal_az) / deg_per_s
        if arm.state == "hover":
            self._turn(arm, point + np.array([0.0, 0.0, c.hover_z]) - arm.held_offset, quat, c.carry_speed)
            if to_go <= c.drop_s:
                if np.linalg.norm(snap.head[arm.target][:2] - point[:2]) < c.on_target_m:
                    self._go(arm, "drop")
                else:  # not there in time: take another hole
                    self._release_claims(arm)
                    self._go(arm, "wait")
            return
        age = self.t - arm.since
        frac = min(1.0, age / (c.drop_s * 0.8))
        height = c.hover_z + frac * (c.release_z - c.hover_z)
        # lead the moving hole by the servo lag
        goal = self._servo_target(arm.hole) + np.array([0.0, 0.0, height]) - arm.held_offset
        self._turn(arm, goal, quat, c.speed)
        if age >= c.drop_s:
            self._stats["releases"] += 1
            if arm.rec is not None:
                arm.rec["released_t"] = self.t
            self._go(arm, "release")


def make_expert() -> ScriptedExpert:
    """Controller factory for ``deploybench.tasks.artichoke.expert:make_expert``."""
    return ScriptedExpert()


def make_demo_expert() -> ScriptedExpert:
    """Shorten the window crossing and match the hole reservation to the faster carry."""
    return ScriptedExpert(
        ExpertConfig(
            speed=0.65,
            reach_speed=0.4,
            pull_speed=0.22,
            retract_speed=0.32,
            carry_speed=0.4,
            hole_lead_s=1.1,
            drop_s=0.42,
            open_s=0.18,
        )
    )
