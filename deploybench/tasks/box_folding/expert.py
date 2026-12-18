"""Scripted reference controller of BoxFolding-v0: a code-as-policy expert on privileged state that GRASPS the blank.

It acts only through the action space (per arm TCP position, wxyz orientation, gripper) and reads the privileged
observation (``panel_pos``, ``panel_quat``, ``box_pos``, ``box_quat``, ``crease_angle``, ``crease_locked``,
``box_present``). The development seeds also informed tuning.

The ViperX fingers lift the 2.5 mm board by friction alone, without a weld or other gripper constraint. Closed
jaws then push the inner leaves down into their seats.

The sequence is the one a FEFCO 0427 is erected in, for the open box. The blank arrives pre-creased: back wall
standing, front wall part way up (the corner flaps of both are inside), side walls flat.

1. **Front wall.** The left gripper pinches its top and tips it upright (its snap lock engages) and keeps hold of it.
2. **First side wall.** The left hand lifts and tilts the box by the front wall, raising the +x side; the right gripper
   slides its open jaws over that side wall's free edge, closes, and turns it up about its crease while the left hand
   levels the box. The right gripper releases the wall, closes and pushes its inner leaf over the ridge.
3. **Hand over, second side wall.** The right gripper takes the front wall, the left lets go and folds the -x side the
   same way.
4. **Put down.** The holder lowers the open box onto the bench, opens, and both hands go up and away.

Closed loop: a fold attempt whose wall does not lock is repeated.

``config["pace"]`` (2.7) speeds up the slow motions: the slide, the approaches (never past ``FREE_SPEED``), the turn,
lift, fold and put-down. Transfers already faster than that and the settling waits are not scaled. Measured results are
in ``deploybench/tasks/box_folding/README.md``; change the pace only with a new evaluation on seeds that did not choose it.
"""

from __future__ import annotations

import math

import numpy as np

from deploybench import __version__
from deploybench.tasks.common.control import heading_frame, mat_to_quat, quat_matrix, slerp_step
from deploybench.tasks.common.controllers import require_reference_robot

LEFT, RIGHT = 0, 1
_RIDGE = 0.0087  # ridge of the double side wall (m)
SIDE_LEN = 0.097  # a side wall with its ridge and inner leaf still flat beyond it (m)
FREE_SPEED = 0.45  # m/s: TCP command speed of the YAM expert in free space (ArtichokeLoading-v0)
FLAP_LEN = 0.045  # wall height / flap length (m): the box generator's default
LOCK_ANGLE = 1.43  # a wall beyond this stands (within lock_tol of 90 degrees)
HOVER_Z = 0.20  # parking height of the arms (m)
BENCH_Z = 0.0013  # floor centre height of a blank lying on the bench (m)


def _rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _ry(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _rx(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _tool_matrix(z: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Rotation of a tool whose approach axis is ``z`` and whose closing axis is ``y`` (made orthogonal to it)."""
    z = z / np.linalg.norm(z)
    y = y - z * float(np.dot(y, z))
    y = y / np.linalg.norm(y)
    return np.stack([np.cross(y, z), y, z], axis=1)


def _smooth(u: float) -> float:
    u = min(1.0, max(0.0, u))
    return 0.5 - 0.5 * math.cos(math.pi * u)


def _rotvec(r: np.ndarray) -> np.ndarray:
    """Rotation vector of a rotation matrix."""
    ang = math.acos(min(1.0, max(-1.0, (np.trace(r) - 1.0) / 2.0)))
    if ang < 1e-9:
        return np.zeros(3)
    axis = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    n = np.linalg.norm(axis)
    return axis / n * ang if n > 1e-12 else np.zeros(3)


def _rodrigues(v: np.ndarray) -> np.ndarray:
    ang = float(np.linalg.norm(v))
    if ang < 1e-12:
        return np.eye(3)
    x, y, z = v / ang
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(ang) * k + (1 - math.cos(ang)) * k @ k


class ScriptedExpert:
    """Pinch, lift, turn and fold with both arms; closed-loop retries."""

    name = "box_folding-expert"
    kind = "scripted"
    version = __version__
    state = "idle"

    def __init__(self) -> None:
        self.config: dict = {
            # speeds up the slow motions: slide, approaches, turn, lift, fold, put down (not the waits). 2.7 is the
            # fastest that stayed clean on seeds 0-9 with margin: at 2.8 the robot brushes the bench, at 3.1 it fails
            "pace": 2.7,
            "wall_depth_m": 0.03,  # how far down an end wall the finger tips reach when it is pinched
            "wall_pitch_deg": 80.0,  # tool pitch while pinching a wall top (closing axis horizontal)
            "tuck_back_m": 0.025,  # the closed jaws first go back this far outside the leaf, then push
            "tuck_pitch_deg": 75.0,  # tool pitch while pushing the inner leaf over
            "tuck_s_m": 0.03,  # contact point on the inner leaf, from the ridge's second crease
            "tuck_gap_m": 0.006,  # finger tip radius: the tip runs this far outside the leaf's surface
            "tuck_end_deg": 90.0,  # ridge angle the push aims at
            "tuck_move_s": 1.0,  # 0.8 still folds; with the fold itself shortened as well, a blank is lost
            "tuck_press_m": 0.02,  # last press straight down
            "hold_x_m": 0.04,  # the two hands hold the front wall this far either side of its middle
            "hold_z_m": 0.13,  # floor height of the held blank (m)
            "hold_shift_m": [
                0.02,
                0.02,
            ],  # front, back: the held blank is moved this far toward the holder (the long back chain then reaches)
            "tilt_deg": 55.0,  # tilt of the held blank while the free edge of a flap is pinched
            "pinch_s_m": 0.085,  # distance of the pinch from the flap's hinge line (m)
            "standoff_m": 0.09,  # the jaws wait this far beyond the free edge before they slide in
            "hover_up_m": 0.05,
            "slide_speed": 0.12,  # m/s while the open jaws slide over the free edge
            "fold_s": 6.0,  # duration of the fold itself (s), before ``pace``
            "fold_goal_rad": 1.55,
            "attempts_per_wall": 3,
            "servo_gain": 1.0,
            "roll_sign": [1.0, -1.0],  # per arm (left, right): which way the closing axis turns about the approach axis
            # limits on what is sent (``_eased``): m/s2, m/s, rad/s2, rad/s; 0 sends the command as it is
            "ease": {"accel": 0.0, "speed": 0.0, "turn_accel": 0.0, "turn_speed": 0.0},
        }
        self._gen = None
        self._obs: dict = {}
        self._cmd_p = [np.zeros(3), np.zeros(3)]
        self._cmd_q = [np.array([1.0, 0, 0, 0]), np.array([1.0, 0, 0, 0])]
        self._grip = [-1.0, -1.0]
        self._hold: dict | None = None  # {"arm": int, "target": (R, p)} floor pose the holder servoes to
        # what is sent: the commanded poses passed through a speed and acceleration limit (see ``_eased``)
        self._out_p = [np.zeros(3), np.zeros(3)]
        self._out_q = [np.array([1.0, 0, 0, 0]), np.array([1.0, 0, 0, 0])]
        self._out_v = [np.zeros(3), np.zeros(3)]
        self._out_w = [0.0, 0.0]
        self.stats = {"pinch_lifts": 0, "attempts": 0}

    # ------------------------------------------------------------------ controller interface

    def reset(self, env, obs: dict) -> None:
        self.dt = env.control_dt
        self.yam = env.embodiment.id == "i2rt_yam_bimanual"
        if self.yam:
            self.config["pace"] = 1.8
        else:
            require_reference_robot(env, "aloha_bimanual")
        self._pinch_s = self.config.get("pinch_s_m", 0.0)  # The jig expert never pinches a side wall.
        if self.yam and env.backend_name == "steel" and getattr(self, "demo", None) is not None:
            # A pinch near the free edge lets the pad sink through the board as the second
            # wall closes. Holding 15 mm deeper lowers the peak from 2.5 to 1.4 mm.
            self._pinch_s -= 0.015
        self._obs = obs
        hold = np.asarray(env.hold_action(), dtype=float)
        for i in (LEFT, RIGHT):
            seg = hold[8 * i : 8 * i + 8]
            self._cmd_p[i], self._cmd_q[i], self._grip[i] = seg[:3].copy(), seg[3:7].copy(), -1.0
            self._out_p[i], self._out_q[i] = seg[:3].copy(), seg[3:7].copy()
            self._out_v[i], self._out_w[i] = np.zeros(3), 0.0
        self._hold = None
        self._arm_panel = [-1, -1]
        self._gen = self._episode()
        self.state = "idle"

    def demo_target(self) -> dict:
        """One blank per demo. Each arm targets a PANELS index or -1 when idle."""
        return {"blank": 0, "arm_target": self._arm_panel.copy()}

    def act(self, obs: dict) -> np.ndarray:
        assert self._gen is not None, "reset(env, obs) first"
        self._obs = obs
        next(self._gen)
        if self._hold is not None:
            self._servo_hold()
        for i in (LEFT, RIGHT):
            self._eased(i)
        return np.concatenate(
            [np.concatenate([self._out_p[i], self._out_q[i], [self._grip[i]]]) for i in (LEFT, RIGHT)]
        )

    def _eased(self, arm: int) -> None:
        """Move what is sent toward the commanded pose under a speed and an acceleration limit (``ease``).

        The sequence commands poses in steps: a new target appears at once, a servoed hold moves a clamped distance
        per step, a move ends where the next begins at another speed. Sent as they are, the hand starts and stops
        within one control step. Here the sent position follows the command with a velocity that changes by at
        most ``accel`` per second and never exceeds what still lets it stop at the target; the orientation
        likewise. A limit of 0 switches that axis off (the command is sent as it is)."""
        lim = self.config.get("ease") or {}
        accel, speed = float(lim.get("accel", 0.0)), float(lim.get("speed", 0.0))
        gap = self._cmd_p[arm] - self._out_p[arm]
        dist = float(np.linalg.norm(gap))
        if accel <= 0.0:
            self._out_p[arm], self._out_v[arm] = self._cmd_p[arm].copy(), np.zeros(3)
        else:
            want = np.zeros(3)
            if dist > 1e-6:  # the fastest approach that can still brake at the target; never past it in one step
                want = gap / dist * min(speed, math.sqrt(2.0 * accel * dist), dist / self.dt)
            dv = want - self._out_v[arm]
            n = float(np.linalg.norm(dv))
            if n > accel * self.dt:
                dv *= accel * self.dt / n
            self._out_v[arm] = self._out_v[arm] + dv
            self._out_p[arm] = self._out_p[arm] + self._out_v[arm] * self.dt
        turn_accel, turn_speed = float(lim.get("turn_accel", 0.0)), float(lim.get("turn_speed", 0.0))
        q, goal = self._out_q[arm], self._cmd_q[arm]
        angle = 2.0 * math.acos(min(1.0, abs(float(np.dot(q, goal)))))
        if turn_accel <= 0.0:
            self._out_q[arm], self._out_w[arm] = goal.copy(), 0.0
        else:
            want = min(turn_speed, math.sqrt(2.0 * turn_accel * angle), angle / self.dt)
            w = self._out_w[arm] + max(-turn_accel * self.dt, min(turn_accel * self.dt, want - self._out_w[arm]))
            self._out_w[arm] = max(0.0, w)
            self._out_q[arm] = slerp_step(q, goal, self._out_w[arm] * self.dt)

    # ------------------------------------------------------------------ geometry from the privileged observation

    def _floor_frame(self) -> tuple[np.ndarray, np.ndarray]:
        o = self._obs
        return quat_matrix(np.asarray(o["box_quat"], float)), np.asarray(o["box_pos"], float)

    def _panel(self, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Hinge origin and rotation of panel ``k`` (floor, end_pos, end_neg, front, back, lid, tuck)."""
        o = self._obs
        return np.asarray(o["panel_pos"][k], float), quat_matrix(np.asarray(o["panel_quat"][k], float))

    def _angle(self, crease: int) -> float:
        return float(self._obs["crease_angle"][crease])

    def _locked(self, crease: int) -> bool:
        return bool(self._obs["crease_locked"][crease])

    def _tcp(self, arm: int) -> np.ndarray:
        return np.asarray(self._obs["tcp_pos"][arm], float)

    def _tcp_rot(self, arm: int) -> np.ndarray:
        return quat_matrix(np.asarray(self._obs["tcp_quat"][arm], float))

    def _present(self) -> bool:
        return bool(self._obs["box_present"])

    def _yaw(self) -> float:
        rot = self._floor_frame()[0]
        return math.atan2(rot[1, 0], rot[0, 0])

    def _set(self, arm: int, rot: np.ndarray, pos: np.ndarray) -> None:
        self._cmd_p[arm] = np.asarray(pos, float)
        self._cmd_q[arm] = mat_to_quat(rot)

    # ------------------------------------------------------------------ the holder's visual servo

    def _servo_hold(self) -> None:
        """Move the holding hand by the rigid motion that takes the measured floor pose to its target pose.

        The hand's measured pose carries the pinch's slip and the arm's tracking error, so the floor goes where it is
        asked whatever the pad does (a pinch of 3 cm of board is not a rigid joint)."""
        h = self._hold
        assert h is not None
        arm = h["arm"]
        r_t, p_t = h["target"]
        r_m, p_m = self._floor_frame()
        r_h, p_h = self._tcp_rot(arm), self._tcp(arm)
        dv = _rotvec(r_t @ r_m.T)
        n = float(np.linalg.norm(dv))
        if n > 0.15:
            dv *= 0.15 / n
        d_r = _rodrigues(dv * self.config["servo_gain"])
        dp = p_t - p_m
        norm = float(np.linalg.norm(dp))
        if norm > 0.02:
            dp *= 0.02 / norm
        self._set(arm, d_r @ r_h, p_m + dp + d_r @ (p_h - p_m))

    def _hold_at(self, arm: int, r: np.ndarray, p: np.ndarray) -> None:
        self._hold = {"arm": arm, "target": (r, np.asarray(p, float))}

    # ------------------------------------------------------------------ motion primitives (generators: one yield = one control step)

    def _move(self, arm: int, pos, quat=None, grip=None, speed: float = 0.5, settle: float = 0.02):
        """Straight-line move of the commanded pose at ``speed`` m/s (and 3 rad/s for the orientation), then hold the
        end pose until the measured TCP is within ``settle`` m of it (at most 1.5 s: the arm lags a fast move)."""
        p0, q0 = self._cmd_p[arm].copy(), self._cmd_q[arm].copy()
        pos = np.asarray(pos, float)
        dist = float(np.linalg.norm(pos - p0))
        ang = 0.0 if quat is None else 2 * math.acos(min(1.0, abs(float(np.dot(q0, quat)))))
        # slow approaches are sped up by ``pace``, but never past the YAM expert's free-space speed
        speed = max(speed, min(speed * self.config["pace"], FREE_SPEED))
        n = max(1, math.ceil(max(dist / speed, ang / 3.0) / self.dt))
        if grip is not None:
            self._grip[arm] = float(grip)
        for k in range(1, n + 1):
            u = k / n
            self._cmd_p[arm] = p0 + (pos - p0) * u
            if quat is not None:
                self._cmd_q[arm] = slerp_step(q0, np.asarray(quat, float), ang * u)
            yield
        for _ in range(int(1.5 / self.dt)):
            if float(np.linalg.norm(self._tcp(arm) - pos)) < settle:
                break
            yield

    @staticmethod
    def _both(*gens):
        """Run several motion generators side by side, one control step at a time, until all have ended."""
        live = list(gens)
        while live:
            for g in list(live):
                try:
                    next(g)
                except StopIteration:
                    live.remove(g)
            if live:
                yield

    def _demo_hover(self, targets, speed: float):
        """Align open jaws above the blank, correcting a possible misread before descent."""
        demo = self.demo
        mistake = demo.mistake()
        if mistake:
            # A lateral misalignment in free space. Keep both hands above the
            # blank and at the same spacing, then re-centre on the real edge.
            shift = demo.rng.choice((-1, 1)) * demo.rng.uniform(0.016, 0.024)
            demo.note("mistake", name="missed_edge", offset_y_m=float(shift))
            yield from self._both(
                *(self._move(a, p + [0, shift, 0], q, grip=-1.0, speed=speed, settle=0.005) for a, p, q in targets)
            )
        yield from self._both(*(self._move(a, p, q, grip=-1.0, speed=speed, settle=0.005) for a, p, q in targets))
        if mistake:
            error = max(float(np.linalg.norm(self._tcp(a) - p)) for a, p, _ in targets)
            demo.note("recovery", name="realign_edge", error_m=error, reached=error <= 0.005)
        steps = demo.pause_steps()
        if steps:
            demo.note("pause", name="before_descent", steps=steps)
            for _ in range(steps):
                yield

    def _wait(self, seconds: float):
        for _ in range(max(1, round(seconds / self.dt))):
            yield

    def _park(self, arm: int, x: float):
        """Go up and out to a hover pose (open gripper, tool heading 70 degrees down toward the box)."""
        yaw = (math.pi if arm == RIGHT else 0.0) if self.yam else math.pi / 2
        q = heading_frame(yaw, math.radians(70))[0]
        p = self._tcp(arm)
        yield from self._move(arm, [p[0], p[1], max(p[2], 0.14)], grip=-1.0)
        yield from self._move(arm, [x, -0.15, HOVER_Z], q)

    def _release(self, arm: int, lift: float = 0.12):
        """Open the gripper, wait for the pads to part, withdraw upward."""
        self._arm_panel[arm] = -1
        self._grip[arm] = -1.0
        yield from self._wait(0.4)
        p = self._tcp(arm)
        yield from self._move(arm, [p[0], p[1], p[2] + lift], speed=0.4)

    # ------------------------------------------------------------------ the folding sequence

    def _episode(self):
        """One endless loop: wait for a blank, fold it, wait for it to leave."""
        while True:
            self.state = "wait_blank"
            while not self._present():
                yield
            yield from self._fold_blank()
            self._hold = None
            self._arm_panel = [-1, -1]
            self.state = "done_wait"
            while self._present():
                yield
            yield from self._park(LEFT, -0.2)
            yield from self._park(RIGHT, 0.2)

    def _fold_blank(self):
        """The FEFCO 0427 order: front and back upright (their corner flaps go in), then each side wall over them."""
        self._hold = None
        self.state = "park"
        yield from self._park(LEFT, -0.2)
        yield from self._park(RIGHT, 0.2)
        sides = ((1, 0, RIGHT, LEFT, +1.0), (2, 1, LEFT, RIGHT, -1.0))
        demo = getattr(self, "demo", None)
        if demo is not None:
            if demo.rng.integers(2):
                sides = sides[::-1]
            demo.note("strategy", name="right_first" if sides[0][2] == RIGHT else "left_first")
        first_holder = sides[0][3]
        for attempt in range(self.config["attempts_per_wall"]):  # 1. front wall upright, taken by its top and kept
            if not self._present() or self._locked(2):
                break
            self.state = f"front_try{attempt}"
            x = self.config["hold_x_m"]
            yield from self._pinch_wall(
                first_holder, 3, 2, 0.0 if first_holder == LEFT else math.pi, offset=-x if first_holder == LEFT else x
            )
        if not (self._present() and self._locked(2) and self._locked(3)):
            return
        # 3. the side walls, one hand holding the box by its front wall while the other folds
        for panel, crease, folder, holder, side in sides:
            for attempt in range(self.config["attempts_per_wall"]):
                if not self._present() or self._locked(crease):
                    break
                self.state = f"side{panel}_try{attempt}"
                self.stats["attempts"] += 1
                yield from self._hold_and_fold(panel, crease, holder, folder, side)
            # YAM's narrower pads lose the suspended blank during handover.
            # Rest it on the bench and regrasp from the other side instead.
            if self.yam and holder == first_holder and self._locked(crease):
                if demo is not None:
                    self.state = "handover"
                yield from self._put_down()
        self.state = "place"
        yield from self._put_down()

    def _pinch_wall(self, arm: int, panel: int, crease: int, yaw: float, tries: int = 3, offset: float = 0.0):
        """Pinch the top of an end wall (heading ``yaw``: 0 = +x, pi = -x for a wall whose normal is y; pi/2 for x), tip
        it to vertical until its snap lock engages, stay closed. Returns True when the wall is locked."""
        cfg = self.config
        sign = -1.0 if panel == 3 else 1.0  # the front wall extends along -y of its own frame, the back along +y
        self._arm_panel[arm] = panel
        s = FLAP_LEN - cfg["wall_depth_m"]
        demo = getattr(self, "demo", None)
        pitch = cfg["wall_pitch_deg"]
        if demo is not None:
            pitch += demo.rng.uniform(-1.0, 1.0)
            offset += demo.rng.uniform(-0.002, 0.002)
            s += demo.rng.uniform(-0.001, 0.001)
        q = heading_frame(yaw, math.radians(pitch))[0]
        along_y = abs(math.sin(yaw)) < 0.5  # the wall normal is world y: tip along y, else along x
        for _ in range(tries):
            origin, rot = self._panel(panel)
            top = origin + rot @ np.array([offset, sign * s, 0.0])
            hover = np.array([top[0], top[1], max(top[2] + 0.07, 0.16)])
            if demo is None:
                yield from self._move(arm, hover, q, grip=-1.0)
            else:
                hover[2] += demo.rng.uniform(0.0, 0.018)
                speed = demo.rng.uniform(0.45, 0.50)
                demo.note(
                    "grasp",
                    arm=arm,
                    name="front_wall",
                    pitch_deg=pitch,
                    point=top.tolist(),
                    hover=hover.tolist(),
                    speed_m_s=speed,
                )
                yield from self._demo_hover([(arm, hover, q)], speed)
            yield from self._move(arm, top, q, speed=0.15)
            self._grip[arm] = 1.0
            yield from self._wait(0.6)
            for _ in range(12):  # pull the closed pinch over the hinge line: the wall tips to vertical
                if self._locked(crease) or not self._present():
                    break
                o2, r2 = self._panel(panel)
                t2 = o2 + r2 @ np.array([offset, sign * s, 0.0])
                step = np.zeros(3)
                idx = 1 if along_y else 0
                step[idx] = (o2 - t2)[idx] * 1.5
                self._cmd_p[arm] = self._tcp(arm) + step
                yield
            yield from self._wait(0.3)
            if self._locked(crease) or not self._present():
                return True
            yield from self._move(arm, [top[0], top[1], 0.16], q, grip=-1.0)
        return False

    # ---- 2-4. hold, tilt, pinch, fold

    def _hold_and_fold(self, panel: int, crease: int, holder: int, folder: int, side: float):
        """The holder pinches an end wall and lifts the blank; the folder pinches the free edge of flap ``panel`` and
        turns it up to the vertical. ``side`` is +1 when the flap faces +x (right arm), -1 for -x."""
        cfg = self.config
        # the holder keeps the box by its front wall, at its own side of the middle
        if self._hold is None or self._hold["arm"] != holder:
            other = None if self._hold is None else self._hold["arm"]
            self.state = f"hold{holder}"
            x = -cfg["hold_x_m"] if holder == LEFT else cfg["hold_x_m"]
            if self._grip[holder] < 0:
                yield from self._pinch_wall(holder, 3, 2, 0.0 if holder == LEFT else math.pi, offset=x)
            if not self._present():
                return
            if other is not None:  # hand over: the new holder keeps the floor where it is, the old one lets go
                r_m, p_m = self._floor_frame()
                self._hold_at(holder, r_m, p_m)
                yield from self._wait(0.3)
                self.state = f"handover{other}"
                yield from self._release(other, 0.15)
        r_f, p_f = self._floor_frame()
        yaw = self._yaw()
        c = np.asarray(self._obs["blank_xy"], float)
        p_hold = np.array([c[0] - side * cfg["hold_shift_m"][0 if panel == 1 else 1], c[1], max(p_f[2], BENCH_Z)])
        th = math.radians(cfg["tilt_deg"])
        zc = cfg["hold_z_m"]
        tilt = -side  # raise the flap's side: a flap facing +x needs Ry(-th)
        n = int(2.0 / (cfg["pace"] * self.dt))
        self.state = f"lift{holder}"
        for k in range(1, n + 1):
            u = _smooth(k / n)
            xy = p_f[:2] + (p_hold[:2] - p_f[:2]) * u
            self._hold_at(
                holder,
                _ry(tilt * th * u) @ _rz(yaw),
                np.array([xy[0], xy[1], p_f[2] + (zc - p_f[2]) * u]),
            )
            yield
        yield from self._wait(0.3)
        pinched = yield from self._pinch_flap(folder, panel, crease)
        if not pinched:
            return
        # fold: the holder levels the blank while the folder turns the flap up about its hinge
        self.state = f"fold{panel}"
        r0, p0 = self._floor_frame()
        hinge_local = r0.T @ (self._panel(panel)[0] - p0)
        along = 1.0 if panel == 1 else -1.0
        phi0 = max(0.0, self._angle(crease))
        seconds = cfg["fold_s"]
        demo = getattr(self, "demo", None)
        if demo is not None:
            seconds *= demo.rng.uniform(0.97, 1.05)
        n = int(seconds / (cfg["pace"] * self.dt))
        if demo is not None:
            demo.note("timing", name="fold", arm=folder, steps=n)
        sp = self._pinch_s
        goal = cfg["fold_goal_rad"]
        for k in range(1, n + 1):
            u = _smooth(k / n)
            self._hold_at(holder, _ry(tilt * th * (1 - u)) @ _rz(yaw), np.array([p_hold[0], p_hold[1], zc]))
            phi = phi0 + (goal - phi0) * u
            r_m, p_m = self._floor_frame()
            hinge = p_m + r_m @ hinge_local
            f_l = np.array([along * math.cos(phi), 0.0, math.sin(phi)])
            m_l = np.array([-along * math.sin(phi), 0.0, math.cos(phi)])
            self._set(folder, _tool_matrix(-(r_m @ f_l), r_m @ m_l * cfg["roll_sign"][folder]), hinge + r_m @ f_l * sp)
            yield
        yield from self._wait(0.5)
        locked = self._locked(crease)
        self.state = f"release{folder}"
        yield from self._release_flap(folder, panel)
        if locked:
            yield from self._tuck(folder, panel)
            self.stats["pinch_lifts"] += 1

    def _tuck(self, arm: int, panel: int):
        """Close the jaws and, with their tips, push the side wall's inner leaf back over the ridge and down inside
        the box (the other hand keeps holding the box)."""
        cfg = self.config
        self._arm_panel[arm] = panel
        self.state = f"tuck{arm}"
        side = 1.0 if panel == 1 else -1.0
        q = heading_frame(math.pi if arm == RIGHT else 0.0, math.radians(cfg["tuck_pitch_deg"]))[0]

        def point(theta: float, lift: float = 0.0):
            origin, rot = self._panel(panel)
            up, out = side * rot[:, 0], -rot[:, 2]  # of the standing side wall
            crease = origin + up * FLAP_LEN

            def d(a):
                return -math.sin(a) * out + math.cos(a) * up

            normal = math.cos(2 * theta) * out + math.sin(2 * theta) * up
            return (
                crease + d(theta) * _RIDGE + d(2 * theta) * cfg["tuck_s_m"] + normal * cfg["tuck_gap_m"]
                + np.array([0.0, 0.0, lift])
            )  # fmt: skip

        start = point(0.0) + np.array([side * cfg["tuck_back_m"], 0.0, 0.0])
        yield from self._move(arm, [start[0], start[1], start[2] + 0.07], q, grip=1.0, speed=0.4)
        yield from self._move(arm, start, q, speed=0.15)
        n = int(cfg["tuck_move_s"] / self.dt)
        for k in range(1, n + 1):
            self._cmd_p[arm] = point(math.radians(cfg["tuck_end_deg"]) * k / n)
            yield
        end = self._cmd_p[arm].copy()
        yield from self._move(arm, end - np.array([0.0, 0.0, cfg["tuck_press_m"]]), q, speed=0.1)
        yield from self._wait(0.3)
        yield from self._move(arm, [end[0], end[1], end[2] + 0.12], q, speed=0.25)
        self._arm_panel[arm] = -1
        self._grip[arm] = -1.0  # open again: this hand takes the box next

    def _flap_axes(self, panel: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Hinge origin, direction from the hinge to the free edge and the inner-face normal of a side wall."""
        origin, rot = self._panel(panel)
        along = 1.0 if panel == 1 else -1.0
        return origin, along * rot[:, 0], rot[:, 2]

    def _flap_length(self, panel: int) -> float:
        return SIDE_LEN

    def _pinch_flap(self, arm: int, panel: int, crease: int):
        """Slide the open jaws over the free edge of a flap and close on it (the tool comes from outside along the flap's
        plane, its closing axis along the flap's normal). Returns True when the pinch is closed on the flap."""
        cfg = self.config
        self._arm_panel[arm] = panel
        self.state = f"pinch{arm}"
        length = self._flap_length(panel)
        origin, f, m = self._flap_axes(panel)
        m = m * cfg["roll_sign"][arm]
        rot = _tool_matrix(-f, m)
        q = mat_to_quat(rot)
        stand_off = length + cfg["standoff_m"]
        out = origin + f * stand_off
        yield from self._park(arm, -0.2 if arm == LEFT else 0.2)  # a known wrist pose to start the turn from
        here = self._tcp(arm)
        # turn the tool to its pinch attitude high above the box first, then go to the stand-off (a straight line from a
        # folded wrist pose to the stand-off drives the arm into a singularity)
        yield from self._move(arm, [here[0], here[1], max(here[2], 0.30)], grip=-1.0, speed=0.6)
        here = self._tcp(arm)
        yield from self._move(arm, [here[0], here[1], here[2]], q, speed=0.6)
        hover = out + np.array([0.0, 0.0, cfg["hover_up_m"]])
        demo = getattr(self, "demo", None)
        if demo is not None:
            hover[2] += demo.rng.uniform(0.0, 0.008)
            demo.note("waypoint", name="flap_hover", arm=arm, xyz=hover.tolist())
        yield from self._move(arm, hover, q, speed=0.5)
        yield from self._move(arm, out, q, speed=0.4)
        s_from, s_to = length + 0.06, self._pinch_s
        n = max(1, math.ceil(abs(s_from - s_to) / cfg["slide_speed"] / (cfg["pace"] * self.dt)))
        # first reach the start of the slide, then slide in along the live flap axes (the held blank moves a little)
        o, f, m = self._flap_axes(panel)
        yield from self._move(arm, o + f * s_from, mat_to_quat(_tool_matrix(-f, m * cfg["roll_sign"][arm])), speed=0.3)
        for k in range(1, n + 1):
            s = s_from + (s_to - s_from) * k / n
            o, f, m = self._flap_axes(panel)
            self._set(arm, _tool_matrix(-f, m * cfg["roll_sign"][arm]), o + f * s)
            yield
        for _ in range(6):
            o, f, m = self._flap_axes(panel)
            self._set(arm, _tool_matrix(-f, m * cfg["roll_sign"][arm]), o + f * s_to)
            yield
        self._grip[arm] = 1.0
        yield from self._wait(0.6)
        return True

    def _release_flap(self, arm: int, panel: int):
        """Open the jaws and lift them off the free edge of the standing flap (straight up along the wall)."""
        self._arm_panel[arm] = -1
        self._grip[arm] = -1.0
        yield from self._wait(0.4)
        p = self._tcp(arm)
        up = self._flap_length(panel) + 0.16
        yield from self._move(arm, [p[0], p[1], p[2] + up], speed=0.4)

    # ---- 5. put down

    def _put_down(self):
        """The holder lowers the box onto the bench, opens; both hands go up and away."""
        h = self._hold
        if h is None or not self._present():
            return
        arm = h["arm"]
        r_f, p_f = self._floor_frame()
        yaw = self._yaw()
        n = int(1.6 / (self.config["pace"] * self.dt))
        z0 = p_f[2]
        for k in range(1, n + 1):
            u = _smooth(k / n)
            self._hold_at(arm, _rz(yaw), np.array([p_f[0], p_f[1], z0 + (BENCH_Z - z0) * u]))
            yield
        yield from self._wait(0.3)
        # At the joint velocity cap the TCP can still be centimetres above
        # target. Let the measured floor settle before opening the jaws.
        for _ in range(round(0.5 / self.dt)):
            if not self._present() or self._floor_frame()[1][2] <= BENCH_Z + 0.002:
                break
            yield
        self._hold = None
        yield from self._release(arm, 0.2)
        for a, x in ((LEFT, -0.25), (RIGHT, 0.25)):
            if a != arm:
                yield from self._move(a, [x, -0.05, 0.26], speed=0.5)
        yield from self._move(arm, [-0.25 if arm == LEFT else 0.25, -0.05, 0.26], speed=0.5)
        yield from self._wait(1.5)


def make_expert() -> ScriptedExpert:
    """Registry-style factory: ``"deploybench.tasks.box_folding.expert:make_expert"``."""
    return ScriptedExpert()
