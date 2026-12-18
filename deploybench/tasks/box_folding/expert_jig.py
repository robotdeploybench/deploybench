"""Scripted reference controller of the tool-assisted setup of BoxFolding-v0 (protocol level ``jig``).

Like the bare-bench expert it acts only through the action space and reads the privileged observation; every hold
is a friction pinch of the two fingers, with no weld or constraint between gripper and board. The layout it works in
(feeder, jig, output spot) is the task configuration's.

1. **Take a blank.** Both grippers slide their open jaws over the free edges of the two side leaves of the blank on
   the feeder's forks, close, and lift it.
2. **Lay it on the jig.** Both hands carry the flat blank over the jig, servoing its measured floor pose onto the
   opening, lower it onto the rollers, open, withdraw and go back to rest.
3. **Push.** Both closed grippers press the floor down to the jig's base plate; the rollers turn the four
   walls up and their snap locks engage. A push that leaves a wall unlocked is repeated nearer to that wall.
4. **Inner leaves.** Both grippers, closed, push the inner leaves of the two side walls over their ridges and down
   inside the box at the same time (the bare-bench expert's motion), each 3 cm off the middle of its leaf to its
   own side: on one line the two wrist cameras meet over a box this short.
5. **Take the box out.** The left gripper pinches the top of the front wall between the two front rollers, lifts the
   box out of the jig and puts it down on the bench at the output spot, once the right hand has left the middle.
   Both arms go back to rest.

On YAM the two wrists have less clearance. Keep the blank level between the hands, use one hand to press,
tuck sequentially, then place the box to the left of the jig, within the arm's reach.

On ALOHA two details keep the arms on one joint branch: the tool is rolled the way
the rest pose is (``_tool``), and after the two-hand pinch the last wrist joint is turned back before the arm goes
to rest (``_unroll``). Without them an arm reached the rest pose with forearm and wrist half a turn round, or swung
its fingers into the bench on the way to the next motion.

Development version: its settings were chosen on the public seeds; see ``deploybench/tasks/box_folding/README.md`` for what was run.
"""

from __future__ import annotations

import math

import numpy as np

from deploybench.tasks.box_folding.assets.box_folding_jig import jig_top_z, pick_z, seat_z
from deploybench.tasks.box_folding.expert import (
    _RIDGE,
    BENCH_Z,
    FLAP_LEN,
    LEFT,
    RIGHT,
    SIDE_LEN,
    ScriptedExpert,
    _rodrigues,
    _rotvec,
    _rz,
    _smooth,
    _tool_matrix,
)
from deploybench.tasks.common.control import (
    axis_angle_quat,
    heading_frame,
    mat_to_quat,
    quat_mul,
    slerp_step,
    unit,
)

PANEL_OF = {RIGHT: 1, LEFT: 2}  # the side wall each arm faces: end_pos (+x) for the right arm, end_neg for the left
FRONT, BACK = 2, 3  # crease indices (HINGES order: end_pos, end_neg, front, back, lid, tuck)
FRONT_PANEL = 3  # panel index of the front wall (PANELS order)
SAFE_Z = 0.24  # m: height the hands travel at over the feeder and the jig

# The YAM wrists have a 2 rad/s speed limit and their cameras face inwards on a vertical press.
YAM_SETTINGS = {
    "roll_sign": [-1.0, 1.0],
    "free_speed": 0.30,
    "turn_rate": 1.3,
    "grip_s": 0.4,
    "leaf_standoff_m": 0.015,
    "leaf_slide_speed": 0.10,
    "leaf_pitch_deg": 3.0,
    "carry_speed": 0.22,
    "servo_step_m": 0.012,
    "push_both": False,
    "push_xy_m": [0.01, 0.0],
    "push_pitch_deg": 68.0,
    "tip_r_m": 0.013,
    "tuck_together": False,
    "tuck_y_m": 0.005,
    "tuck_pitch_deg": 68.0,
    "tuck_gap_m": 0.011,
    "tuck_end_deg": 72.0,
    "tuck_move_s": 0.85,
    "tuck_press_m": 0.0,
    "tuck_wait_s": 0.02,
    "wall_pitch_deg": 56.0,
    "wall_depth_m": 0.014,
    "out_lift_m": 0.09,
    "out_speed": 0.12,
    "put_speed": 0.12,
    "wait_at_feeder": False,
}


class JigExpert(ScriptedExpert):
    """Feeder -> jig -> push -> inner leaves -> out, with both arms; the push is repeated until the walls lock."""

    name = "box_folding-jig-expert"

    def __init__(self) -> None:
        super().__init__()
        self.config = {
            # Speeds the joints can follow. Asked for more (twice these were tried: 20.2 s a box instead of 22.7 s, no
            # failure), the arm runs at its joint speed caps behind the command and stops within one control step
            # when it catches up: the hand brakes at up to 19 m/s2. At these it stays under 6 m/s2.
            "free_speed": 0.6,  # m/s of the commanded TCP in free space
            "unroll_rate": 3.0,  # rad/s of the wrist unwinding (the joint's cap is 4 rad/s)
            "rest_speed": 0.45,  # m/s back to the rest pose: faster, the lagging arm folds through itself
            "near_speed": 0.30,  # m/s of the last approach to the board
            "turn_rate": 2.0,  # rad/s of the commanded tool orientation
            "grip_s": 0.18,  # wait for the jaws to close on the board
            "open_s": 0.13,  # wait for the jaws to part
            "roll_sign": [1.0, -1.0],  # per arm: which way the jaws are rolled for the pinch of a flat leaf
            "leaf_pinch_m": 0.080,  # where the jaws close on a side leaf, from the side wall's hinge line
            "leaf_standoff_m": 0.07,  # the open jaws wait this far beyond the leaf's free edge
            "leaf_slide_speed": 0.50,  # m/s while the jaws slide over the leaf
            "carry_lift_m": 0.035,  # the blank is lifted this far off the forks, and carried this far above the jig
            "carry_speed": 0.60,  # m/s of the carried blank
            "lower_speed": 0.40,  # m/s of the blank coming down onto the rollers
            "servo_step_m": 0.03,  # most a servoed hand moves in one control step
            "place_gap_m": 0.0005,  # the blank is released this far above the rollers
            "push_pitch_deg": 78.0,  # tool pitch of the pressing gripper
            "push_both": True,  # both hands press the floor, on a diagonal (see ``_push``)
            "push_xy_m": [0.0, 0.015],  # one hand: where it presses the floor, from its centre (box frame)
            "push_in_speed": 0.6,  # m/s of the two hands coming in over the box: faster, they cut the corner and brush
            "push_x_m": 0.037,  # both hands: each presses this far from the floor's centre line, on its own side
            "push_y_m": [0.026, -0.05],  # ... and this far along y (left toward the back, right toward the front)
            "push_speed": 0.20,  # m/s of the first half of the push
            "push_end_speed": 0.05,  # m/s of its second half, in which the walls come upright
            "push_past_m": 0.006,  # the commanded tip goes this far below the seated floor's top face
            "push_wait_s": 0.08,
            "tip_r_m": 0.008,  # distance of the TCP above a surface the closed finger tips rest on
            "push_tries": 5,
            "wait_at_feeder": True,  # after a box, wait for the next blank beside the feeder, jaws open
            "tuck_together": True,  # both inner leaves at once
            "tuck_y_m": 0.03,  # each hand pushes this far off the middle of its leaf (left toward +y, right -y)
            "tuck_pitch_deg": 75.0,  # tool pitch while pushing an inner leaf over
            "tuck_back_m": 0.025,  # the closed jaws start this far outside the leaf
            "tuck_s_m": 0.03,  # contact point on the inner leaf, from the ridge's second crease
            "tuck_gap_m": 0.006,  # the tip runs this far outside the leaf's surface
            "tuck_end_deg": 90.0,  # ridge angle the push aims at
            "tuck_move_s": 0.6,  # duration of the push of an inner leaf over its ridge
            "tuck_press_m": 0.02,  # last press straight down
            "tuck_wait_s": 0.08,
            "wall_pitch_deg": 80.0,  # tool pitch while pinching the front wall's top
            "wall_depth_m": 0.03,  # how far down the front wall the finger tips reach
            "out_lift_m": 0.075,  # the box's floor is lifted this far above the rollers on the way out
            "out_speed": 0.50,  # m/s of the box on its way out of the jig and to the output spot
            "put_speed": 0.40,  # m/s of the box coming down onto the bench
            "servo_gain": 1.0,
            # limits on what is sent (``ScriptedExpert._eased``), off: a ramp on the output delays the motions that
            # run on time (the press, the leaves) and they fail; the speeds above keep the motion smooth instead
            "ease": {"accel": 0.0, "speed": 0.0, "turn_accel": 0.0, "turn_speed": 0.0},
        }
        self._cfg = None  # the task configuration (layout of feeder, jig and output spot)
        self._base_config = self.config
        self._two: tuple[np.ndarray, np.ndarray] | None = None  # floor pose both hands servo to
        self.stats = {"blanks": 0, "pushes": 0, "stands": 0, "tucks": 0}

    # ------------------------------------------------------------------ controller interface

    def reset(self, env, obs: dict) -> None:
        cfg = env.cfg
        if not cfg.jig.enabled:
            raise ValueError("the jig expert needs the jig setup (protocol level 'jig', task_cfg.jig.enabled)")
        self._cfg = cfg
        self._steel = env.backend_name == "steel"
        jig = cfg.jig_parameters()
        lay = cfg.layout
        self._top = jig_top_z(jig)
        self._seat = seat_z(jig)
        self._pick = pick_z(jig)
        self._jig_xy = np.array([lay.jig_x, lay.jig_y])
        self._out_xy = np.array([lay.out_x, lay.out_y])
        self._two = None
        self._tucked_panels: set[int] = set()  # side walls whose inner leaf this controller has pushed over
        self.config = self._base_config.copy()
        super().reset(env, obs)
        if self.yam:
            self.config.update(YAM_SETTINGS)
            self._out_xy = self._jig_xy + np.array([-0.235, -0.095])
        # the rest pose of each arm: every blank is started from it, so that the arms take the same wrist branch
        self._home = [(self._cmd_p[arm].copy(), self._cmd_q[arm].copy()) for arm in (LEFT, RIGHT)]
        self._rest_q = np.asarray(obs["robot_qpos"], float).copy()

    def act(self, obs: dict) -> np.ndarray:
        self._obs = obs
        if self._two is not None:  # before the sequence's own step, so that a step may end the two-hand hold
            self._servo_two()
        return super().act(obs)

    # ------------------------------------------------------------------ motion primitives

    def _move(self, arm: int, pos, quat=None, grip=None, speed: float | None = None, settle: float = 0.02):
        """Smooth straight-line move of the commanded pose at ``speed`` m/s on average (default ``free_speed``), the
        orientation at ``turn_rate`` rad/s, then hold the end pose until the measured TCP is within ``settle`` m of
        it (at most 1 s: the arm lags a fast move)."""
        cfg = self.config
        speed = cfg["free_speed"] if speed is None else speed
        p0, q0 = self._cmd_p[arm].copy(), self._cmd_q[arm].copy()
        pos = np.asarray(pos, float)
        dist = float(np.linalg.norm(pos - p0))
        ang = 0.0 if quat is None else 2 * math.acos(min(1.0, abs(float(np.dot(q0, quat)))))
        n = max(1, math.ceil(max(dist / speed, ang / cfg["turn_rate"]) / self.dt))
        if grip is not None:
            self._grip[arm] = float(grip)
        for k in range(1, n + 1):
            u = _smooth(k / n)
            self._cmd_p[arm] = p0 + (pos - p0) * u
            if quat is not None:
                self._cmd_q[arm] = slerp_step(q0, np.asarray(quat, float), ang * u)
            yield
        for _ in range(int(1.0 / self.dt)):
            if float(np.linalg.norm(self._tcp(arm) - pos)) < settle:
                break
            yield

    def _tool(self, arm: int, pitch_deg: float) -> np.ndarray:
        """Tool heading toward the other arm, ``pitch_deg`` below horizontal, jaws closing along y, rolled the way
        the arm's rest pose is: reached from rest with small joint motion and without leaving the joint branch. (The
        other roll, half a turn round, asks the last wrist joint for nearly its whole range and swings the fingers
        into the bench on the way.)"""
        yaw = 0.0 if arm == LEFT else math.pi
        if self.yam:
            yaw += math.radians(-15 if arm == LEFT else 15)
        return heading_frame(yaw, math.radians(pitch_deg), not self.yam)[0]

    def _unroll(self, arm: int):
        """Turn the tool about its own approach axis until the last wrist joint is back at its rest angle.

        A pinch can leave that joint most of a half turn from rest; going straight to the rest pose from there, the IK
        may arrive on the arm's other joint branch (forearm and wrist both half a turn round), from which the next
        blank cannot be reached. Turning about the tool's axis moves that one joint only."""
        if self.yam:  # the YAM pinch stays on the rest branch
            return
        j = 6 * arm + 5  # the arm's last joint in ``robot_qpos`` (card order: six joints per arm)

        def off() -> float:
            return float(self._obs["robot_qpos"][j] - self._rest_q[j])

        # the ViperX's last joint turns about the tool's own +z (Menagerie aloha: axis . tool z = +1 on both arms),
        # so turning the commanded tool by -off undoes it; in two passes, the second for what the first left
        for _ in range(2):
            err = off()
            if abs(err) < 0.08:
                return
            n = max(1, math.ceil(abs(err) / self.config["unroll_rate"] / self.dt))
            for _ in range(n):
                self._cmd_q[arm] = unit(
                    quat_mul(self._cmd_q[arm], axis_angle_quat(np.array([0.0, 0.0, 1.0]), -err / n))
                )
                yield
            for _ in range(int(0.6 / self.dt)):  # the joint catches up
                if abs(off()) < 0.08:
                    break
                yield

    def _retreat(self, arm: int):
        """Open and go back to the arm's rest pose.

        From the output spot the hand first leaves sideways, toward its own base and a little up: straight up, the
        arm (near the end of its reach there) runs its elbow into its limit and stays; straight to rest, the hand
        goes through the box's standing lid."""
        p, home = self._tcp(arm), self._home[arm][0]
        self._grip[arm] = -1.0
        if float(np.linalg.norm(p[:2] - home[:2])) > 0.15:
            side = -1.0 if arm == LEFT else 1.0
            yield from self._move(arm, [p[0], p[1], p[2] + 0.04], speed=self.config["near_speed"])
            yield from self._move(arm, [side * 0.22, p[1] + 0.03, max(p[2] + 0.10, 0.16)])
        else:
            yield from self._move(arm, [p[0], p[1], max(p[2], 0.22)])
        yield from self._unroll(arm)
        yield from self._move(arm, *self._home[arm], speed=self.config["rest_speed"])

    # ------------------------------------------------------------------ holds servoed on the measured floor pose

    def _servo_two(self) -> None:
        """Move both hands by the rigid motion that takes the measured floor pose toward its target (clamped)."""
        assert self._two is not None
        r_t, p_t = self._two
        r_m, p_m = self._floor_frame()
        dv = _rotvec(r_t @ r_m.T)
        n = float(np.linalg.norm(dv))
        if n > 0.05:
            dv *= 0.05 / n
        d_r = _rodrigues(dv * 0.5)
        dp = p_t - p_m
        norm = float(np.linalg.norm(dp))
        if norm > self.config["servo_step_m"]:
            dp *= self.config["servo_step_m"] / norm
        for arm in (LEFT, RIGHT):
            if self.yam:
                # A rigid correction of both measured TCP poses lets a small difference in pad
                # slip accumulate into a large wall tilt. Keep the leaf targets symmetric instead.
                f = r_t[:, 0] * (-1 if arm == LEFT else 1)
                span = self._cfg.box.floor_l / 2 + self.config["leaf_pinch_m"]
                self._set(arm, self._leaf_tool(arm, f, r_t[:, 2]), p_m + dp + f * span + [0, 0, 0.003])
            else:
                self._set(arm, d_r @ self._tcp_rot(arm), p_m + dp + d_r @ (self._tcp(arm) - p_m))

    def _servo_hold(self) -> None:
        """The base expert's one-hand servo, with this expert's larger step."""
        h = self._hold
        assert h is not None
        arm = h["arm"]
        r_t, p_t = h["target"]
        r_m, p_m = self._floor_frame()
        dv = _rotvec(r_t @ r_m.T)
        n = float(np.linalg.norm(dv))
        if n > 0.15:
            dv *= 0.15 / n
        d_r = _rodrigues(dv * self.config["servo_gain"])
        dp = p_t - p_m
        norm = float(np.linalg.norm(dp))
        if norm > self.config["servo_step_m"]:
            dp *= self.config["servo_step_m"] / norm
        self._set(arm, d_r @ self._tcp_rot(arm), p_m + dp + d_r @ (self._tcp(arm) - p_m))

    def _carry(self, pos, yaw: float, speed: float, settle: float = 0.004, timeout: float = 3.0):
        """Take the blank held by both hands to floor position ``pos`` with heading ``yaw``, level, in a straight line."""
        _, p0 = self._floor_frame()
        pos = np.asarray(pos, float)
        yaw0 = self._yaw()
        n = max(1, math.ceil(float(np.linalg.norm(pos - p0)) / speed / self.dt))
        for k in range(1, n + 1):
            u = _smooth(k / n)
            self._two = (_rz(yaw0 + (yaw - yaw0) * u), p0 + (pos - p0) * u)
            yield
        for _ in range(int(timeout / self.dt)):
            if float(np.linalg.norm(self._floor_frame()[1] - pos)) < settle or not self._present():
                break
            yield

    def _hold_line(self, arm: int, yaw: float, p0, p1, speed: float, settle: float = 0.006):
        """Take the box held by one hand from floor position ``p0`` to ``p1``, level, in a straight line."""
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        n = max(1, math.ceil(float(np.linalg.norm(p1 - p0)) / speed / self.dt))
        for k in range(1, n + 1):
            self._hold_at(arm, _rz(yaw), p0 + (p1 - p0) * _smooth(k / n))
            yield
        for _ in range(int(1.5 / self.dt)):
            if float(np.linalg.norm(self._floor_frame()[1] - p1)) < settle or not self._present():
                break
            yield

    # ------------------------------------------------------------------ the sequence

    def _episode(self):
        while True:
            self.state = "wait_blank"
            while not self._present():
                yield
            yield from self._wait(0.2)  # the blank settles on the forks
            self._tucked_panels = set()
            self.stats["blanks"] += 1
            yield from self._fold_blank()
            self._hold = self._two = None
            self._arm_panel = [-1, -1]
            self.state = "retreat"  # every blank is started from the rest pose
            yield from self._both(self._retreat(LEFT), self._retreat(RIGHT))
            self.state = "done_wait"
            if self.config["wait_at_feeder"]:  # meet the next blank at the feeder instead of at rest
                yield from self._both(self._to_feeder(LEFT), self._to_feeder(RIGHT))
            while self._present() and self._done():  # until the operator takes the box away
                yield

    def _done(self) -> bool:
        """The blank is finished (out of the jig and erect), so there is nothing left to do but wait for the next."""
        if self.yam:
            return (
                all(self._locked(c) for c in range(4))
                and np.linalg.norm(self._floor_frame()[1][:2] - self._out_xy) < 0.055
            )
        return all(self._locked(c) for c in range(4)) and abs(self._floor_frame()[1][1] - self._jig_xy[1]) > 0.12

    def _seated(self) -> bool:
        _, p = self._floor_frame()
        return bool(np.all(np.abs(p[:2] - self._jig_xy) < 0.02) and p[2] < self._top)

    def _fold_blank(self):
        self._hold = self._two = None
        if self._done():
            return
        if not self._seated():
            self.state = "pick"
            if getattr(self, "demo", None) is not None:
                yield from self._demo_feeder()
            yield from self._both(self._pinch_leaf(LEFT), self._pinch_leaf(RIGHT))
            yield from self._lay_on_jig()
            if not self._present():
                return
            # both hands go to rest (the next motions start from there); the pressing hand presses at once
            if self.config["push_both"]:
                yield from self._both(self._withdraw(LEFT), self._withdraw(RIGHT))
                yield from self._push()
            else:
                yield from self._both(self._withdraw(LEFT), self._chain(self._withdraw(RIGHT), self._push()))
        else:
            yield from self._push()
        if not (self._present() and all(self._locked(c) for c in range(4))):
            return
        # both sides at once, each hand off the middle of its leaf to its own side (``tuck_y_m``): on one line the
        # two wrist cameras meet over a box this short
        self.stats["tucks"] += 2
        if self.config["tuck_together"]:
            yield from self._both(self._tuck_side(RIGHT), self._tuck_side(LEFT))
            yield from self._both(self._retreat(RIGHT), self._chain(self._wait_clear(RIGHT), self._take_out()))
            return
        yield from self._both(self._tuck_side(RIGHT), self._tuck_ready(LEFT))
        yield from self._both(self._tuck_side(LEFT), self._retreat(RIGHT))
        yield from self._take_out()

    # ---- 1. take the blank from the feeder

    def _leaf_tool(self, arm: int, f: np.ndarray, m: np.ndarray) -> np.ndarray:
        pitch = math.radians(self.config.get("leaf_pitch_deg", 0.0))
        return _tool_matrix(-f - math.tan(pitch) * m, m * self.config["roll_sign"][arm])

    def _feeder_standoff(self, arm: int) -> tuple[np.ndarray, np.ndarray]:
        """Where this arm's open jaws wait beside the feeder: tool attitude and position for a blank lying exactly
        on the forks (the layout's numbers; the real blank is met by ``_pinch_leaf``)."""
        cfg, box, lay = self.config, self._cfg.box, self._cfg.layout
        side = 1.0 if arm == RIGHT else -1.0
        f, m = np.array([side, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])
        hinge = np.array([lay.feed_x + side * box.floor_l / 2, lay.feed_y, self._pick + box.board_t / 2])
        rot = _tool_matrix(-f, m * cfg["roll_sign"][arm])
        return rot, hinge + f * (SIDE_LEN + cfg["leaf_standoff_m"]) + np.array([0.0, 0.0, 0.012])

    def _to_feeder(self, arm: int):
        rot, out = self._feeder_standoff(arm)
        q = mat_to_quat(rot)
        here = self._tcp(arm)
        yield from self._move(arm, [here[0], here[1], max(here[2], SAFE_Z)], grip=-1.0)
        yield from self._move(arm, [out[0], out[1], SAFE_Z], q)
        yield from self._move(arm, out, q, settle=0.008)

    def _demo_feeder(self):
        """Stage both hands clear of the feeder before the coordinated pinch."""
        demo = self.demo
        cfg = self.config
        # Match pitch and depth on both sides so the hands keep the board level.
        cfg["leaf_pitch_deg"] = YAM_SETTINGS["leaf_pitch_deg"] + demo.rng.uniform(-0.6, 0.6)
        cfg["leaf_pinch_m"] = self._base_config["leaf_pinch_m"] + demo.rng.uniform(-0.001, 0.001)
        cfg["leaf_slide_speed"] = YAM_SETTINGS["leaf_slide_speed"] * demo.rng.uniform(0.93, 1.02)
        cfg["carry_speed"] = YAM_SETTINGS["carry_speed"] * demo.rng.uniform(0.95, 1.02)
        height = SAFE_Z + demo.rng.uniform(0.0, 0.015)
        targets = []
        for arm in (LEFT, RIGHT):
            o, f, m = self._flap_axes(PANEL_OF[arm])
            out = o + f * (SIDE_LEN + cfg["leaf_standoff_m"])
            out[2] = height
            targets.append((arm, out, mat_to_quat(self._leaf_tool(arm, f, m))))
        lead = int(demo.rng.integers(2))
        demo.note("strategy", name="left_leads" if lead == LEFT else "right_leads")
        # The leading hand moves into position while the other stays high at
        # rest. Both must be aligned before either one slides onto the leaf.
        yield from self._both(
            *(self._move(a, [p[0], p[1], max(p[2], height)], grip=-1.0) for a, p in enumerate(self._obs["tcp_pos"]))
        )
        _, pos, quat = targets[lead]
        self._arm_panel[lead] = PANEL_OF[lead]
        yield from self._move(lead, pos, quat)
        self._arm_panel = [PANEL_OF[LEFT], PANEL_OF[RIGHT]]
        demo.note(
            "grasp",
            name="feeder_leaves",
            pitch_deg=cfg["leaf_pitch_deg"],
            pinch_m=cfg["leaf_pinch_m"],
            hover_z=height,
            slide_m_s=cfg["leaf_slide_speed"],
            carry_m_s=cfg["carry_speed"],
        )
        yield from self._demo_hover(targets, cfg["free_speed"])

    def _pinch_leaf(self, arm: int):
        """Slide the open jaws over the free edge of this arm's side leaf of the flat blank and close on it."""
        cfg = self.config
        panel = PANEL_OF[arm]

        def pose(s: float):
            o, f, m = self._flap_axes(panel)
            return self._leaf_tool(arm, f, m), o + f * s

        s_from, s_to = SIDE_LEN + cfg["leaf_standoff_m"], cfg["leaf_pinch_m"]
        rot, out = pose(s_from)
        q = mat_to_quat(rot)
        here = self._tcp(arm)
        # The demo has already staged both hands above the feeder.
        if getattr(self, "demo", None) is None and float(np.linalg.norm(here - out)) > 0.04:
            yield from self._move(arm, [here[0], here[1], max(here[2], SAFE_Z)], grip=-1.0)
            yield from self._move(arm, [out[0], out[1], SAFE_Z], q)
        yield from self._move(arm, out, q, settle=0.008)
        if self.yam:
            # Hold a steady wrist pitch through the slide as the pad touches the thin leaf.
            yield from self._move(arm, pose(s_to)[1], q, speed=cfg["leaf_slide_speed"], settle=0.004)
            self._grip[arm] = 1.0
            yield from self._wait(cfg["grip_s"])
            return
        n = max(1, math.ceil((s_from - s_to) / cfg["leaf_slide_speed"] / self.dt))
        for k in range(1, n + 1):
            self._set(arm, *pose(s_from + (s_to - s_from) * _smooth(k / n)))  # eased in and out
            yield
        for _ in range(int(1.0 / self.dt)):  # until the jaws are there (the arm lags the slide)
            rot, at = pose(s_to)
            self._set(arm, rot, at)
            if float(np.linalg.norm(self._tcp(arm) - at)) < 0.006:
                break
            yield
        self._grip[arm] = 1.0
        yield from self._wait(cfg["grip_s"])

    # ---- 2. lay it on the jig

    def _lay_on_jig(self):
        cfg = self.config
        t = float(self._cfg.box.board_t)
        self.state = "lift"
        _, p = self._floor_frame()
        self._two = (_rz(self._yaw()), p.copy())
        lift = cfg["carry_lift_m"]
        demo = getattr(self, "demo", None)
        if demo is not None:
            lift += demo.rng.uniform(0.0, 0.005)
            demo.note("waypoint", name="jig_clearance", lift_m=lift)
        yield from self._carry([p[0], p[1], p[2] + lift], self._yaw(), cfg["carry_speed"], settle=0.01)
        self.state = "carry"
        over = np.array([*self._jig_xy, self._top + t / 2 + lift])
        yield from self._carry(over, 0.0, cfg["carry_speed"], settle=0.006)
        self.state = "lower"
        yield from self._carry(
            [over[0], over[1], self._top + t / 2 + cfg["place_gap_m"]], 0.0, cfg["lower_speed"], settle=0.003
        )
        self._two = None
        self.state = "release"
        self._arm_panel = [-1, -1]
        self._grip[LEFT] = self._grip[RIGHT] = -1.0
        yield from self._wait(cfg["open_s"])

    def _withdraw(self, arm: int):
        """Pull the open jaws back off the leaf along its plane, go up, unwind the wrist and return to rest."""
        _, f, _ = self._flap_axes(PANEL_OF[arm])
        back = self._tcp(arm) + f * 0.07
        yield from self._move(arm, back, speed=self.config["near_speed"])
        yield from self._move(arm, [back[0], back[1], SAFE_Z])
        yield from self._unroll(arm)
        # turn to the rest attitude where the hand is, then go: turned on the way, the elbow folds onto the upper arm
        yield from self._move(arm, self._cmd_p[arm].copy(), self._home[arm][1])
        yield from self._move(arm, *self._home[arm], speed=self.config["rest_speed"])

    @staticmethod
    def _chain(*gens):
        for g in gens:
            yield from g

    # ---- 3. push the floor down

    def _push(self):
        """Both closed grippers press the floor down on a diagonal: the left one toward the back-left corner, the
        right one toward the front-right (``push_x_m``, ``push_y_m``), so that the two fit inside the box without
        touching and each ends beside the leaf it pushes over next. Bias the pair toward the front to leave room
        for the rigid lid wings. Nearer the corners than that the grippers stop
        the walls from coming up; on one line across the box they brush each other. Without ``push_both`` the right
        gripper presses alone near the middle."""
        cfg = self.config
        t = float(self._cfg.box.board_t)
        arms = (LEFT, RIGHT) if cfg["push_both"] else (RIGHT,)
        q = {arm: self._tool(arm, cfg["push_pitch_deg"]) for arm in arms}
        dy = 0.0
        for attempt in range(cfg["push_tries"]):
            if not self._present() or all(self._locked(c) for c in range(4)):
                break
            both_locked = self._locked(FRONT) and self._locked(BACK)
            if both_locked and self._seated():
                # Reaching across an outward-leaning wall can drive the YAM
                # wrist camera into the leaf. Seat the floor before trying
                # to straighten walls that have swung past upright.
                underfold = (
                    self.yam
                    and self._steel
                    and any(not self._locked(c) and self._angle(c) < math.pi / 2 for c in (0, 1))
                )
                if not underfold:
                    for side_arm in (RIGHT, LEFT):
                        if not self._locked(PANEL_OF[side_arm] - 1):
                            yield from self._stand_wall(side_arm)
                    continue
            self._arm_panel = [0 if a in arms else -1 for a in (LEFT, RIGHT)]
            self.state = f"push{attempt}"
            self.stats["pushes"] += 1
            if attempt:  # an unlocked long wall after a push: press nearer to it
                dy = 0.02 if not self._locked(BACK) else (-0.02 if not self._locked(FRONT) else 0.0)
            rot, p = self._floor_frame()
            spot = {}
            for arm in arms:
                side = 1.0 if arm == RIGHT else -1.0
                if cfg["push_both"]:
                    off = np.array([side * cfg["push_x_m"], cfg["push_y_m"][arm] + dy, 0.0])
                else:
                    x, y = cfg["push_xy_m"]
                    # As the opposite leaf stands up it enters the inward
                    # camera's path. Keep 3 mm more clearance on the press.
                    if self.yam and self._steel and (both_locked or self._angle(PANEL_OF[LEFT] - 1) > math.radians(80)):
                        x += 0.003
                    off = np.array([x, y + dy, 0.0])
                spot[arm] = p + rot @ off
            high = self._top + 0.12
            # each hand comes in over its own side wall, already turned: met in the middle on the way down from rest,
            # the two grippers brush each other
            yield from self._both(
                *(
                    self._chain(
                        self._move(
                            a,
                            [p[0] + (0.13 if a == RIGHT else -0.13), spot[a][1], max(high, self._tcp(a)[2])],
                            q[a],
                            grip=1.0,
                            speed=cfg["push_in_speed"],
                            settle=0.01,
                        ),
                        self._move(a, [spot[a][0], spot[a][1], high], q[a], speed=cfg["push_in_speed"]),
                    )
                    for a in arms
                )
            )
            z_near = p[2] + t / 2 + cfg["tip_r_m"] + 0.01
            yield from self._both(*(self._move(a, [spot[a][0], spot[a][1], z_near], q[a], settle=0.006) for a in arms))
            goal = self._seat + t / 2 + cfg["tip_r_m"] - cfg["push_past_m"]
            # fast down to half depth, then slowly: the walls come upright in the second half, and a side wall that
            # arrives fast goes past upright before the long walls have locked and stays leaning inward
            half = (z_near + goal) / 2
            for z_from, z_to, speed in ((z_near, half, cfg["push_speed"]), (half, goal, cfg["push_end_speed"])):
                n = max(1, math.ceil((z_from - z_to) / speed / self.dt))
                for k in range(1, n + 1):
                    for a in arms:
                        self._cmd_p[a] = np.array([spot[a][0], spot[a][1], z_from + (z_to - z_from) * k / n])
                    yield
            yield from self._wait(cfg["push_wait_s"])
            yield from self._both(*(self._move(a, [spot[a][0], spot[a][1], high], q[a]) for a in arms))

    def _stand_wall(self, side_arm: int):
        """The side wall on ``side_arm``'s side leans inward, past upright: the other arm reaches across and, with
        the tips of its closed jaws inside the box, pushes the wall back out against the jig's posts; its lock
        engages as it passes upright."""
        cfg = self.config
        arm = LEFT if side_arm == RIGHT else RIGHT
        self._arm_panel = [-1, -1]
        self._arm_panel[arm] = PANEL_OF[side_arm]
        self.state = f"stand{side_arm}"
        self.stats["stands"] += 1
        side = 1.0 if side_arm == RIGHT else -1.0
        q = self._tool(arm, cfg["tuck_pitch_deg"])
        origin, _ = self._panel(PANEL_OF[side_arm])  # the wall's hinge line, at the floor
        z = origin[2] + 0.6 * FLAP_LEN
        inside = np.array([origin[0] - side * 0.05, origin[1], z])
        yield from self._move(arm, [inside[0], inside[1], self._top + 0.12], q, grip=1.0)
        yield from self._move(arm, inside, q, speed=cfg["near_speed"], settle=0.006)
        yield from self._move(arm, [origin[0] - side * cfg["tip_r_m"], origin[1], z], q, speed=0.08, settle=0.004)
        yield from self._wait(0.15)
        yield from self._move(arm, inside, q, speed=cfg["near_speed"])
        yield from self._move(arm, [inside[0], inside[1], self._top + 0.12], q)

    # ---- 4. inner leaves

    def _wait_clear(self, arm: int, x_min: float = 0.17):
        """Until ``arm``'s hand has left the middle of the bench (at most 1 s): the other hand then crosses it."""
        for _ in range(int(1.0 / self.dt)):
            if abs(float(self._tcp(arm)[0])) > x_min and float(self._tcp(arm)[2]) > 0.18:
                break
            yield

    def _tuck_ready(self, arm: int):
        """Closed jaws, pushing attitude, above and outside this arm's side wall: where its push starts from."""
        self._arm_panel[arm] = PANEL_OF[arm]
        origin, _ = self._panel(PANEL_OF[arm])
        side = 1.0 if arm == RIGHT else -1.0
        q = self._tool(arm, self.config["tuck_pitch_deg"])
        yield from self._move(arm, [origin[0] + side * 0.07, origin[1], self._top + 0.17], q, grip=1.0)

    def _tuck_side(self, arm: int):
        panel = PANEL_OF[arm]
        self._arm_panel[arm] = panel
        yield from self._tuck(arm, panel)
        self._arm_panel[arm] = -1
        self._tucked_panels.add(panel)

    def _tuck(self, arm: int, panel: int):
        """The bare-bench expert's push of the inner leaf over the ridge and down inside the box, with ``_tool``."""
        cfg = self.config
        self.state = f"tuck{arm}"
        side = 1.0 if panel == 1 else -1.0
        q = self._tool(arm, cfg["tuck_pitch_deg"])

        def point(theta: float):
            origin, rot = self._panel(panel)
            up, out = side * rot[:, 0], -rot[:, 2]  # of the standing side wall
            crease = origin + up * FLAP_LEN + rot[:, 1] * (cfg["tuck_y_m"] if arm == LEFT else -cfg["tuck_y_m"])

            def d(a):
                return -math.sin(a) * out + math.cos(a) * up

            normal = math.cos(2 * theta) * out + math.sin(2 * theta) * up
            return crease + d(theta) * _RIDGE + d(2 * theta) * cfg["tuck_s_m"] + normal * cfg["tuck_gap_m"]

        start = point(0.0) + np.array([side * cfg["tuck_back_m"], 0.0, 0.0])
        yield from self._move(arm, [start[0], start[1], start[2] + 0.07], q, grip=1.0)
        yield from self._move(arm, start, q, speed=cfg["near_speed"], settle=0.006)
        n = max(1, int(cfg["tuck_move_s"] / self.dt))
        for k in range(1, n + 1):
            self._cmd_p[arm] = point(math.radians(cfg["tuck_end_deg"]) * _smooth(k / n))  # eased in and out
            yield
        end = self._cmd_p[arm].copy()
        yield from self._move(arm, end - np.array([0.0, 0.0, cfg["tuck_press_m"]]), q, speed=cfg["near_speed"])
        yield from self._wait(cfg["tuck_wait_s"])
        yield from self._move(arm, [end[0], end[1], end[2] + 0.12], q)

    # ---- 5. take the box out

    def _take_out(self):
        cfg = self.config
        arm = LEFT
        self._arm_panel[arm] = FRONT_PANEL
        self.state = "take_out"
        if self.yam:
            yield from self._take_out_yam()
            return
        yield from self._grasp_front(arm)
        if not self._present():
            return
        r_m, p_m = self._floor_frame()
        yaw = self._yaw()
        self._hold_at(arm, r_m, p_m)
        up = np.array([p_m[0], p_m[1], self._top + cfg["out_lift_m"]])
        yield from self._hold_line(arm, yaw, p_m, up, cfg["out_speed"], settle=0.012)
        over = np.array([*self._out_xy, up[2]])
        yield from self._hold_line(arm, yaw, up, over, cfg["out_speed"], settle=0.012)
        self.state = "place"
        yield from self._hold_line(arm, yaw, over, [*self._out_xy, BENCH_Z], cfg["put_speed"], settle=0.004)
        self._hold = None
        self._grip[arm] = -1.0
        yield from self._wait(cfg["open_s"])

    def _take_out_yam(self):
        """Keep the wrist level in yaw. Following the swinging box instead can overextend joint 4."""
        cfg = self.config
        q = heading_frame(0.0, math.radians(cfg["wall_pitch_deg"]))[0]
        origin, rot = self._panel(FRONT_PANEL)
        top = origin + rot @ np.array([0.0, -(FLAP_LEN - cfg["wall_depth_m"]), 0.0])
        # Keep the lower finger strut clear of the left bracket.
        top[0] += 0.015
        gap = -0.8  # partial opening for the slot between rollers
        yield from self._move(LEFT, [top[0], top[1], self._top + 0.085], q, grip=gap)
        yield from self._move(LEFT, top, q, speed=0.13, settle=0.005)
        self._grip[LEFT] = 1.0
        yield from self._wait(cfg["grip_s"])
        lifted = top + [0, 0, cfg["out_lift_m"]]
        yield from self._move(LEFT, lifted, q, speed=0.09, settle=0.008)
        over = lifted.copy()
        over[:2] += self._out_xy - self._jig_xy
        yield from self._move(LEFT, over, q, speed=cfg["out_speed"], settle=0.01)
        self.state = "place"
        place = over.copy()
        place[2] = top[2] - self._cfg.jig.base_h + 0.003
        yield from self._move(LEFT, place, q, speed=cfg["put_speed"], settle=0.008)
        self._arm_panel[LEFT] = -1
        self._grip[LEFT] = gap
        yield from self._wait(0.25)
        yield from self._move(LEFT, place + [0, 0, 0.065], q, speed=0.15, settle=0.01)
        yield from self._wait(self._cfg.judge.hold_s + self._cfg.judge.remove_s)

    def _grasp_front(self, arm: int):
        """Pinch the top of the front wall at its middle, between the two front rollers (jaws closing along y)."""
        cfg = self.config
        q = self._tool(arm, cfg["wall_pitch_deg"])
        origin, rot = self._panel(FRONT_PANEL)
        top = origin + rot @ np.array([0.0, -(FLAP_LEN - cfg["wall_depth_m"]), 0.0])
        yield from self._move(arm, [top[0], top[1], self._top + 0.12], q, grip=-1.0)
        yield from self._move(arm, top, q, speed=cfg["near_speed"], settle=0.005)
        self._grip[arm] = 1.0
        yield from self._wait(cfg["grip_s"])


def make_expert() -> JigExpert:
    """Registry-style factory: ``"deploybench.tasks.box_folding.expert_jig:make_expert"``."""
    return JigExpert()
