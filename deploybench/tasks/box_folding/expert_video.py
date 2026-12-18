"""Video-faithful scripted controller of BoxFolding-v0 (``"expert_video"``): the sim robot repeats the real run.

The reliable baseline (``expert.py``) pinch-carries the blank by a raised end wall, turns it 90 degrees and folds the
flaps in the air, which the real robot never does (``datasets/aloha_box_folding/STUDY2.md``, local and gitignored).
This controller follows the recipe of STUDY2 section 3 in order, with its arm roles, tool attitudes, timing
(descend 1-1.5 s, dwell about 1 s, fast retreat) and gripper commands. It acts only through the action space (per arm
TCP position, wxyz orientation, gripper) and reads the privileged observation (panel and floor poses, crease angles
and locks). Every grasp is a friction pinch of the two ViperX pads on 2.5 mm board; a closed gripper is a prod or pin
(no weld, no constraint, contact forces only). Select it with ``make_controller("expert_video")``.

What runs (``VIDEO_STEPS`` is the table; ``pace`` stretches the video times, default 1 = real tempo):

* 0 rest; 1-3 both arms reach over the back-wall ears, dwell, lift off, reach over the front ears (tips hover);
* 4-5 the LEFT arm slides its open jaws (jaws vertical, tool 55 degrees below horizontal) under the back wall next to
  its left edge, closes (0.5 s) and lifts, turning the hand rigidly about the wall's crease (closed loop on the measured
  crease angle); 6 it holds the wall up as a fixture;
* 7-8 the RIGHT arm, closed prod 60 degrees below horizontal, pins the floor and presses;
* 10 once the wall stands high enough the right arm straddles its free edge with open jaws (closing axis across the
  wall) and pushes it over until the snap lock engages; an end wall below the lock window is pushed in the same way by
  the arm that is free (left before its hook);
* 11 the right prod presses the floor again; the left hand lowers the locked body onto the bench, opens, and the same
  hook-and-lift is repeated on the front wall; both arms then retreat so the judge sees no contact.

Deviations from the real run (each is a property of the sim model, not of the robot)
-------------------------------------------------------------------------------------
1. Steps 1-3 touch nothing (tips hover 3-10 cm above the board): the ears are not modelled and pressing the real
   memory-lifted walls flat would destroy the handle of step 4. The tips are 5 cm inboard of the ears: the hands are
   13 cm long and the 8 cm end walls are in the way.
2. The sim has no narrow strip: the hook takes the back wall 6 cm from its crease at the left edge, where it stands
   1-2 cm proud of the bench (memory lift 0.1-0.25 rad). The finger plates are 12-23 mm thick, so a steeper tool
   (55 degrees, video 25-45 in the image plane) is needed to get the lower pad under it.
3. The back wall is raised to 85 degrees, not 70-80: the snap lock needs 90 degrees within 0.14 rad. The floor and
   front panel do not stand up around the lid (the sim floor stays on the bench: the judge asks for it), so the right
   prod pins the floor near the back crease BEFORE the lift (a pin at the corner or the front has no lever; the real one
   arrives 3 s after the lift and the blank slid 2-4 cm).
4. The hand cannot turn the wall past about 70 degrees alone (it meets the standing end wall), so the right arm
   finishes it with the straddling push of step 10, which in the clip is the end wall.
5. The front wall is raised by the left arm with the same hook (the real front panel stands by itself around the held
   lid). The back lock needs both end walls locked first (they start at 80-90 degrees and lock at 82).
6. Steps 12-13 and 15-16 (pinch-lift of the formed box, flip, press, carry, unproductive pushing) are not performed:
   the judge removes a folded box 2 s after it stood released for 1 s, and contact would hold the fold.
7. An end wall below the lock window is pushed in by the free arm (the video's right wall is).

Result: the video route plateaus low (see ``deploybench/tasks/box_folding/README.md``): the hook only works on some blanks and the
arm cannot turn the wall past about 70 degrees alone. The baseline stays the reliable expert. No change was made to
the blank's pose sampling, the pads, the judge or the metrics. Tuned on seeds 200-215 and 400-407 only.
"""

from __future__ import annotations

import math

import numpy as np

from deploybench.tasks.box_folding.expert import (
    LEFT,
    LOCK_ANGLE,
    RIGHT,
    ScriptedExpert,
    _smooth,
    _tool_matrix,
)
from deploybench.tasks.common.control import heading_frame, mat_to_quat, slerp_step

# (id, video start s, video end s, arm, what), STUDY2 section 3 (steps 12-13 and 15-16 are not performed: deviation 6)
VIDEO_STEPS = (
    (0, 0.0, 2.3, "both", "rest"),
    (1, 2.3, 3.55, "both", "reach the ears"),
    (2, 3.55, 5.8, "both", "press the back-wall ears (hover)"),
    (3, 6.0, 9.3, "both", "front-wall ears (hover)"),
    (4, 9.5, 11.1, "L", "reach the lid chain, hook under it"),
    (5, 11.1, 11.8, "L", "close and lift the lid corner"),
    (6, 11.8, 21.5, "L", "hold the lid up"),
    (7, 13.2, 14.0, "R", "reach the floor's right-near corner"),
    (8, 14.0, 15.6, "R", "pin the corner"),
    (9, 15.7, 17.3, "R", "retreat, re-approach the right end wall"),
    (10, 17.3, 19.7, "R", "straddle the end wall, push down and in"),
    (11, 19.7, 21.5, "R", "press the corner"),
    (14, 23.6, 28.5, "L", "re-grasp, raise the front wall (adapted)"),
)
TOOL_Z = 0.029  # half opening of the open jaws (m): the pads sit this far either side of the TCP


def _rx(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


class VideoExpert(ScriptedExpert):
    """The real run's recipe, both arms in their roles, friction-only grasps (see the module docstring)."""

    name = "box_folding-expert-video"

    def __init__(self) -> None:
        super().__init__()
        self.config = {
            # overrides the base expert's ``pace`` (a speed-up there, a time stretch here): 1.0 leaves both unscaled
            "pace": 1.0,  # video seconds -> sim seconds (1 = the real tempo, 1.5-2.5 is what a controller may use)
            "rehearse": True,  # steps 1-3 (hover over the ears) before the lift
            "pitch_left_deg": 55.0,  # left tool below horizontal while hooking (video: 25-45 real, see the docstring: the finger plate needs a steep tool to get under a board 1-2 cm off the bench)
            "hook_from_behind": False,  # True: the left tool comes from behind the lid, heading -y
            "hook_on_lid": False,  # pinch the lid (higher off the bench than the wall) and turn the whole chain about the back crease
            "peel": False,  # pinch the lid, fold it back over the wall first (the video: the lid ends above the wall)
            "peel_y_m": 0.035,  # the pinch on the lid, from its crease
            "peel_goal_rad": 2.5,
            "settle": False,  # wait for the pin and null the TCP error before closing (tuning knob)
            "hook_auto": True,  # derive the TCP offsets of the hook from the pitch (lower pad 0.029 m from the TCP)
            "hook_in_m": 0.030,  # the TCP is this far inside the board edge: the lower pad (0.029 sin(pitch) behind) lands under it
            "hook_dz_m": 0.012,  # TCP height above the board plane at the hook
            "lid_y_m": 0.060,  # the hook sits this far from the back crease along the back wall (a pull on the lid alone peels it)
            "front_y_m": 0.020,  # distance of the front hook from the front free edge
            "lift_goal_rad": 1.50,  # back / front wall angle commanded (lock window 1.43-1.71)
            "lift_s": 1.2,  # video: 0.7 s (the arm model lags a faster arc)
            "prod_pitch_deg": 60.0,  # right tool pitch for the pin (video 60-85)
            "pin_u_m": 0.0,  # x from the floor centre
            "pin_v_m": 0.02,  # y from the floor centre (near the back crease: a pin at the front has no lever)
            "pin_press_m": 0.010,  # the commanded tip goes this far below the board
            "end_push_m": 0.030,  # how far past the wall top's start the straddling hand pushes
            "aim_z_m": 0.26,  # height at which the tool is turned to its working attitude
            "attempts": 3,
        }
        self.steplog: list[tuple[int, str, float]] = []
        self.attempts: list[
            tuple
        ] = []  # (t, panel, crease angle after the lift, locked, (TCP error, board z) at the close)
        self.close_err = (0.0, 0.0)
        self._t_blank = 0.0
        self.history: list[dict] = []  # per blank folded or abandoned: the step log and the hook attempts
        self.flags: dict[str, bool] = {}

    # ------------------------------------------------------------------ bookkeeping

    def reset(self, env, obs: dict) -> None:
        if env.embodiment.id != "aloha_bimanual":
            raise ValueError("The video expert requires aloha_bimanual")
        super().reset(env, obs)
        self._off = [np.zeros(3), np.zeros(3)]
        self._rest_p = [self._cmd_p[i].copy() for i in (LEFT, RIGHT)]
        self._rest_q = [self._cmd_q[i].copy() for i in (LEFT, RIGHT)]
        self.steplog = []
        self.attempts = []
        self.history = []
        self.flags = {}

    def _now(self) -> float:
        return float(self._obs["time"]) - self._t_blank

    def _step(self, idx: int, arm: str) -> None:
        self.steplog.append((idx, arm, self._now()))
        self.state = f"video{idx}"

    def _at(self, video_t: float):
        """Wait until the blank clock reaches the video time ``video_t`` (scaled by the pace)."""
        while self._now() < video_t * self.config["pace"]:
            yield

    def _par(self, *gens):
        gens = list(gens)
        while gens:
            for g in list(gens):
                try:
                    next(g)
                except StopIteration:
                    gens.remove(g)
            yield

    # ------------------------------------------------------------------ primitives (generators)

    def _goto(self, arm: int, pos, quat=None, dur: float = 1.0, grip=None, track: bool = False):
        """Smooth move of the commanded pose over ``dur`` s; ``pos`` / ``quat`` may be callables re-evaluated each
        step (they follow the board). With ``track`` the command carries a bounded integral of the measured TCP
        error (the IK of a wrist-heavy tool pose lags by a few cm and the lag is steady), so the TCP, not the
        command, arrives at ``pos``."""
        p0, q0 = self._cmd_p[arm].copy(), self._cmd_q[arm].copy()
        p0 = p0 - self._off[arm]
        n = max(1, round(dur / self.dt))
        if grip is not None:
            self._grip[arm] = float(grip)
        for k in range(1, n + 1):
            u = _smooth(k / n)
            p1 = np.asarray(pos() if callable(pos) else pos, float)
            want = p0 + (p1 - p0) * u
            if track:
                err = want - self._tcp(arm)
                err[2] *= 0.3  # the height barely: a finger on the bench would wind it up
                self._off[arm] = np.clip(self._off[arm] + 0.15 * err, -0.05, 0.05)
            else:
                self._off[arm] = self._off[arm] * 0.9
            self._cmd_p[arm] = want + self._off[arm]
            if quat is not None:
                q1 = np.asarray(quat() if callable(quat) else quat, float)
                d = float(np.dot(q0, q1))
                ang = 2 * math.acos(min(1.0, abs(d)))
                self._cmd_q[arm] = slerp_step(q0, q1, ang * u)
            yield

    def _aim(self, arm: int, quat, where, dur: float = 1.0, grip=None):
        """Reach ``where`` with the tool attitude ``quat`` by way of the card's staging pose: the arm first goes to a
        hover over its own side of the bench with the tool 70 degrees down heading +y (the pose the baseline expert
        parks in), then moves and turns to the target at once. A wrist turn in place at the rest pose, or a straight
        line from it to a low pose, can drive the arm into a singularity where the IK lags far behind the command."""
        stage_q = heading_frame(0.0 if arm == LEFT else math.pi, math.radians(45))[0]
        stage_p = np.array([-0.2 if arm == LEFT else 0.2, -0.15, 0.20])
        here = self._cmd_p[arm]
        if abs(float(here[0])) < abs(stage_p[0]) - 0.02 or here[2] < 0.15:
            yield from self._goto(arm, stage_p, stage_q, 0.8 * dur, grip=grip)
        yield from self._goto(arm, where, quat, 0.8 * dur)

    def _hook_in(self) -> float:
        """How far inside the board edge the TCP sits: the lower pad trails it by 0.029 sin(pitch)."""
        c = self.config
        if not c["hook_auto"]:
            return c["hook_in_m"]
        return TOOL_Z * math.sin(math.radians(c["pitch_left_deg"])) + 0.012

    def _hook_dz(self) -> float:
        """TCP height above the board plane: the lower pad passes about 13 mm below the TCP's own pad height."""
        c = self.config
        if not c["hook_auto"]:
            return c["hook_dz_m"]
        return max(0.002, TOOL_Z * math.cos(math.radians(c["pitch_left_deg"])) - 0.013)

    def _left_wall_loose(self) -> bool:
        return not self._locked(1) and self._angle(1) < LOCK_ANGLE

    def _hover(self, arm: int, dur: float):
        for _ in range(max(1, round(dur / self.dt))):
            yield

    # ------------------------------------------------------------------ geometry

    def _floor_local(self, v) -> np.ndarray:
        r, p = self._floor_frame()
        return p + r @ np.asarray(v, float)

    def _ex(self) -> np.ndarray:
        r, _ = self._floor_frame()
        e = r[:, 0].copy()
        e[2] = 0.0
        return e / np.linalg.norm(e)

    def _hook_rot(self, pitch_deg: float, behind: bool = False) -> np.ndarray:
        """Tool of the left hook: approach along the floor's +x (or, ``behind``, along -y) pitched below horizontal,
        jaws vertical."""
        p = math.radians(pitch_deg)
        ex = self._ex()
        if behind:
            r, _ = self._floor_frame()
            ex = -np.array([r[0, 1], r[1, 1], 0.0])
            ex = ex / np.linalg.norm(ex)
        z = ex * math.cos(p) + np.array([0.0, 0.0, -math.sin(p)])
        y = ex * math.sin(p) + np.array([0.0, 0.0, math.cos(p)])
        return _tool_matrix(z, y)

    def _prod_rot(self, pitch_deg: float, yaw: float = 0.0) -> np.ndarray:
        """Near vertical tool (closing axis horizontal), leaning its heading ``yaw`` (0 = approach toward +x)."""
        p = math.radians(pitch_deg)
        z = np.array([math.cos(yaw) * math.cos(p), math.sin(yaw) * math.cos(p), -math.sin(p)])
        y = np.array([math.sin(yaw), -math.cos(yaw), 0.0])
        return _tool_matrix(z, y)

    def _park_pose(self, arm: int) -> tuple[np.ndarray, np.ndarray]:
        """The arm's rest pose of this recipe (high, behind the blank; the reset pose of the card)."""
        return self._rest_p[arm], self._rest_q[arm]

    # ------------------------------------------------------------------ the arms' parts

    def _rehearse(self, arm: int, video_steps: tuple[float, ...]):
        """Steps 1-3 of one arm: reach the back-wall ear, dwell 1 cm above the board, lift off, front-wall ear."""
        cfg = self.config
        pace = cfg["pace"]
        side = -1.0 if arm == LEFT else 1.0
        rot = self._prod_rot(45.0, 0.0 if arm == LEFT else math.pi)
        q = mat_to_quat(rot)
        for k, (v, w) in enumerate(((0.030, 0.100), (-0.115, 0.060))):  # back corner (ear), then front free corner
            t0 = video_steps[k]
            yield from self._at(t0)
            pt = lambda v=v, w=w: self._floor_local([side * 0.050, v, w])  # noqa: E731
            hi = lambda pt=pt: pt() + np.array([0.0, 0.0, 0.07])  # noqa: E731
            self._step(1 if k == 0 else 3, "L" if arm == LEFT else "R")
            yield from self._aim(arm, q, hi, 1.25 * pace, grip=-1.0)
            yield from self._goto(arm, pt, q, 0.7 * pace)
            yield from self._hover(arm, 0.9 * pace)
            yield from self._goto(arm, hi, q, 0.3 * pace)
        yield from self._goto(arm, self._cmd_p[arm] + np.array([0.0, 0.0, 0.10]), None, 0.3 * pace)
        yield from self._goto(arm, self._rest_p[arm], self._rest_q[arm], 1.2 * pace)  # retreat up and back (clip 9.5 s)

    def _hook_and_lift(
        self, panel: int, crease: int, hinge_y: float, sign: float, local_pt, goal: float, peel: bool = False
    ):
        """Left arm: slide the lower pad under ``panel`` at ``local_pt`` (panel frame), close, lift by rotating the
        panel about its crease (floor-local axis x through y = ``hinge_y``, rotation ``sign * angle``).

        Returns True when the panel stands within the lock window."""
        cfg = self.config
        pace = cfg["pace"]
        rot = self._hook_rot(cfg["pitch_left_deg"], cfg["hook_from_behind"])
        q = mat_to_quat(rot)

        zt = rot[:, 2]

        def pinch_point() -> np.ndarray:
            """TCP of the pinch: the lower pad slides under the board, the upper pad rides over it."""
            o, r = self._panel(panel)
            return o + r @ np.array([local_pt[0], local_pt[1], self._hook_dz()])

        for _ in range(cfg["attempts"]):
            if self._angle(crease) >= LOCK_ANGLE and self._locked(crease):
                return True
            self._step(4, "L")
            above = lambda: pinch_point() - zt * 0.09 + np.array([0.0, 0.0, 0.03])  # noqa: E731
            yield from self._goto(LEFT, above, q, 1.2 * pace, grip=-1.0)  # reach from above and behind, tool turning
            yield from self._goto(LEFT, lambda: pinch_point() - zt * 0.04, q, 0.5 * pace)
            yield from self._goto(LEFT, pinch_point, q, 0.5 * pace)
            if cfg["settle"]:
                while not self.flags.get("pinned"):  # deviation 4: the pin comes before the lift
                    yield
                yield from self._hover(LEFT, 0.3)  # the pin's press moves the blank a little: let it rest
                # settle on the point: the TCP, not the command, is brought to it (a few cm of IK lag after the reach)
                for _ in range(round(1.5 / self.dt)):
                    err = pinch_point() - self._tcp(LEFT)
                    if float(np.linalg.norm(err)) < 0.006:
                        break
                    self._cmd_p[LEFT] = self._cmd_p[LEFT] + 0.5 * err
                    yield
            yield from self._hover(LEFT, 0.3 * pace)  # dwell 0.3 s
            self.close_err = (
                round(float(np.linalg.norm(self._tcp(LEFT) - pinch_point())), 3),
                round(float(self._panel(panel)[0][2]), 3),
            )
            self._step(5, "L")
            self._grip[LEFT] = 1.0
            yield from self._hover(LEFT, 0.5)  # closes in 0.4 s
            if peel:  # the lid first: fold it back over the wall about its own crease (the weaker one)
                o5, _ = self._panel(5)
                rf, pf = self._floor_frame()
                hl5 = rf.T @ (o5 - pf)
                yield from self._arc(hl5, 1, 4, cfg["peel_goal_rad"])
            yield from self._arc(np.array([0.0, hinge_y, 0.0]), sign, crease, goal)
            yield from self._hover(LEFT, 0.5)
            self.attempts.append(
                (
                    round(self._now(), 1),
                    panel,
                    round(self._angle(crease), 2),
                    bool(self._locked(crease)),
                    self.close_err,
                )
            )
            if self._angle(crease) > 0.7:
                self._step(6, "L")
                return True
            # missed: open, back off and try again
            yield from self._unhook()
        return False

    def _arc(self, hl: np.ndarray, sign: float, crease: int, goal: float):
        """Turn the closed hand rigidly about the floor-local axis (x direction through ``hl``) until crease ``crease``
        reaches ``goal``: a ramp of ``lift_s`` s, then a closed loop (the arm lags the arc) of at most 4 s more."""
        cfg = self.config
        rf, pf = self._floor_frame()
        rel_p, rel_r = rf.T @ (self._tcp(LEFT) - pf), rf.T @ self._tcp_rot(LEFT)
        a0 = max(0.0, self._angle(crease))
        n = max(1, round(cfg["lift_s"] * cfg["pace"] / self.dt))

        def put(d: float) -> None:
            rd = _rx(d)
            rf, pf = self._floor_frame()
            self._cmd_p[LEFT] = pf + rf @ (hl + rd @ (rel_p - hl))
            self._cmd_q[LEFT] = mat_to_quat(rf @ rd @ rel_r)

        for k in range(1, n + 1):
            put(sign * (goal - a0) * _smooth(k / n))
            yield
        d_end = sign * (goal - a0)
        for _ in range(round(4.0 / self.dt)):
            lag = float(np.linalg.norm(self._tcp(LEFT) - self._cmd_p[LEFT]))
            if (
                self._locked(crease)
                or self._angle(crease) >= goal - 0.03
                or abs(d_end) > abs(goal - a0) + 0.4
                or lag > 0.05
            ):
                break
            d_end += sign * 0.03
            put(d_end)
            yield

    def _set_down(self):
        """The hand still holds the locked box body by the back wall: lower it until the floor rests on the bench."""
        for _ in range(round(4.0 / self.dt)):
            if float(self._obs["box_pos"][2]) < 0.004:
                break
            self._cmd_p[LEFT] = self._cmd_p[LEFT] + np.array([0.0, 0.0, -0.004])
            yield
        yield from self._hover(LEFT, 0.4)

    def _unhook(self):
        self._grip[LEFT] = -1.0
        yield from self._hover(LEFT, 0.5)
        p = self._tcp(LEFT)
        yield from self._goto(LEFT, np.array([p[0] - 0.03, p[1], p[2] + 0.10]), None, 0.5)

    def _prod_pin(self, down_s: float = 0.8):
        """Right arm: closed prod, near vertical, descends onto the floor's right-near corner and presses."""
        cfg = self.config
        pace = cfg["pace"]
        q = mat_to_quat(self._prod_rot(cfg["prod_pitch_deg"], math.pi))
        tip = lambda dz: self._floor_local([cfg["pin_u_m"], cfg["pin_v_m"], dz])  # noqa: E731
        yield from self._aim(RIGHT, q, tip(0.10), 1.0 * pace, grip=1.0)
        self._step(7, "R")
        yield from self._goto(RIGHT, lambda: tip(0.006), q, down_s * pace)
        self._step(8, "R")
        yield from self._goto(RIGHT, lambda: tip(-cfg["pin_press_m"]), q, 0.3 * pace, track=False)
        self.flags["pinned"] = True

    def _end_wall_push(self, arm: int, panel: int, crease: int):
        """Straddle the top edge of an end wall with open jaws (one finger inside the box) and push it down and in."""
        cfg = self.config
        pace = cfg["pace"]
        sign = 1.0 if panel == 1 else -1.0  # the wall stands at +x (end_pos) or -x (end_neg)
        tilt = 0.25  # the tool's approach leans toward the box (its top over the wall)
        ex = self._ex()
        z = -sign * ex * math.sin(tilt) - np.array([0.0, 0.0, math.cos(tilt)])
        y = sign * ex  # closing axis across the wall's thickness
        q = mat_to_quat(_tool_matrix(z, y))

        def top() -> np.ndarray:
            o, r = self._panel(panel)
            return o + r @ np.array([0.08, 0.0, 0.0])

        def at(depth: float, inset: float) -> np.ndarray:
            return top() - np.array([0.0, 0.0, depth]) - sign * ex * inset

        self._step(9, "R" if arm == RIGHT else "L")
        yield from self._aim(arm, q, at(-0.06, 0.03), 1.0 * pace, grip=-1.0)
        self._step(10, "R" if arm == RIGHT else "L")
        yield from self._goto(arm, lambda: at(0.012, 0.030), q, 1.0 * pace)
        yield from self._hover(arm, 0.3 * pace)
        # push down and in: the hand moves toward the box until the wall locks (at most cfg["end_push_m"] + 3 cm)
        for k in range(1, 25):
            if self._locked(crease) or self._angle(crease) >= LOCK_ANGLE + 0.1:
                break
            inset = 0.030 + cfg["end_push_m"] * min(1.0, k / 12) + 0.002 * max(0, k - 12)
            yield from self._goto(arm, lambda inset=inset: at(0.012, inset), q, 0.1 * pace)
        yield from self._hover(arm, 0.2 * pace)

    def _wall_top_push(self, arm: int, panel: int, crease: int):
        """Straddle the free edge of a leaning long wall with open jaws (closing axis across the wall) and push it over
        toward the box until its snap lock engages (adapted step 10: the end wall of the clip is already locked here)."""
        cfg = self.config
        pace = cfg["pace"]
        ex = self._ex()
        tilt = math.radians(25.0)

        def frame():
            o, r = self._panel(panel)
            n = r[:, 2].copy()
            h = np.array([n[0], n[1], 0.0])
            h = h / max(np.linalg.norm(h), 1e-6)
            z = -np.array([0.0, 0.0, math.cos(tilt)]) + ex * math.sin(tilt) * (-1.0 if arm == RIGHT else 1.0)
            return o, r, h, _tool_matrix(z, h)

        def pose(push: float, depth: float):
            o, r, h, rot = frame()
            p = o + r @ np.array([0.04 if arm == RIGHT else -0.04, 0.08 - depth, 0.0])
            return p + h * (TOOL_Z - 0.002 + push), mat_to_quat(rot)

        self._step(10, "R" if arm == RIGHT else "L")
        high = lambda: pose(-0.01, -0.07)[0]  # noqa: E731
        yield from self._aim(arm, pose(-0.01, 0.0)[1], high, 1.2 * pace, grip=-1.0)
        yield from self._goto(arm, lambda: pose(-0.01, 0.018)[0], lambda: pose(-0.01, 0.018)[1], 1.0 * pace)
        yield from self._hover(arm, 0.3 * pace)
        for k in range(1, 40):
            if self._locked(crease):
                break
            push = min(0.05, 0.002 * k)
            p, q = pose(push, 0.018)
            self._cmd_p[arm], self._cmd_q[arm] = p, q
            yield
        yield from self._hover(arm, 0.3 * pace)

    # ------------------------------------------------------------------ the recipe

    def _episode(self):
        while True:
            self.state = "wait_blank"
            while not self._present():
                yield
            self._t_blank = float(self._obs["time"])
            self.steplog = []
            self.attempts = []
            self.flags = {}
            self._step(0, "both")
            yield from self._fold_blank()
            self.history.append({"steps": list(self.steplog), "attempts": list(self.attempts)})
            self.state = "done_wait"
            while self._present():
                yield
            yield from self._par(
                self._goto(LEFT, self._rest_p[LEFT], self._rest_q[LEFT], 1.5, grip=-1.0),
                self._goto(RIGHT, self._rest_p[RIGHT], self._rest_q[RIGHT], 1.5, grip=-1.0),
            )

    def _left_part(self):
        cfg = self.config
        pace = cfg["pace"]
        # an end wall below the lock window is pushed in first (deviation 7)
        if self._left_wall_loose():
            yield from self._at(6.0)
            yield from self._end_wall_push(LEFT, 2, 1)
            yield from self._goto(LEFT, self._cmd_p[LEFT] + np.array([0.0, 0.0, 0.12]), None, 0.5)
        yield from self._at(9.5)
        lx = -0.03 if cfg["hook_from_behind"] else -0.0938 + self._hook_in()
        if cfg["peel"]:
            ok = yield from self._hook_and_lift(
                5, 3, 0.045, +1.0, [lx, cfg["peel_y_m"]], cfg["lift_goal_rad"], peel=True
            )
        elif cfg["hook_on_lid"]:
            ok = yield from self._hook_and_lift(5, 3, 0.045, +1.0, [lx, cfg["peel_y_m"]], cfg["lift_goal_rad"])
        else:
            ok = yield from self._hook_and_lift(4, 3, 0.045, +1.0, [lx, cfg["lid_y_m"]], cfg["lift_goal_rad"])
        self.flags["lid_up"] = bool(ok)
        self.flags["lifted"] = True
        # step 6: hold until the right arm has seated the end wall and the back wall has locked (or give up)
        t_limit = self._now() + 30.0 * pace
        while not (self.flags.get("end_done") and (self._locked(3) or self._now() > t_limit)):
            yield
        yield from self._set_down()
        yield from self._unhook()
        yield from self._at(23.6)
        ok = yield from self._hook_and_lift(3, 2, -0.045, -1.0, [lx, -0.08 + cfg["front_y_m"]], cfg["lift_goal_rad"])
        t_limit = self._now() + 12.0 * pace
        while not (self._locked(2) or self._now() > t_limit):
            yield
        yield from self._unhook()
        self.flags["front_done"] = True

    def _right_part(self):
        pace = self.config["pace"]
        yield from self._at(9.7)
        yield from self._prod_pin()
        yield from self._at(15.6)
        while not self.flags.get("lifted") and self._now() < 30.0 * pace:
            yield
        if self._angle(3) > 0.5 and not self._locked(3):
            yield from self._wall_top_push(RIGHT, 4, 3)
        if not self._locked(0):
            yield from self._end_wall_push(RIGHT, 1, 0)
        self._step(11, "R")
        yield from self._prod_pin(0.4)
        yield from self._hover(RIGHT, 1.8 * pace)
        self.flags["end_done"] = True
        while not self.flags.get("front_done"):
            yield
        yield from self._goto(RIGHT, self._cmd_p[RIGHT] + np.array([0.0, 0.0, 0.15]), None, 0.5)

    def _fold_blank(self):
        cfg = self.config

        def left():
            if cfg["rehearse"]:
                yield from self._rehearse(LEFT, (2.3, 6.0))
            yield from self._left_part()

        def right():
            if cfg["rehearse"]:
                yield from self._rehearse(RIGHT, (2.3, 6.0))
            yield from self._right_part()

        yield from self._par(left(), right())
        # both arms go back up and away; the judge needs no contact for 1 s
        yield from self._par(
            self._goto(LEFT, self._rest_p[LEFT], self._rest_q[LEFT], 1.0, grip=-1.0, track=False),
            self._goto(RIGHT, self._rest_p[RIGHT], self._rest_q[RIGHT], 1.0, grip=-1.0, track=False),
        )


def make_expert() -> VideoExpert:
    """Registry-style factory: ``"deploybench.tasks.box_folding.expert_video:make_expert"``."""
    return VideoExpert()
