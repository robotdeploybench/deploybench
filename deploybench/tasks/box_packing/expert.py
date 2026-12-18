"""Oracle policy of BoxPacking-v0: a scripted controller on privileged simulator state (Track C reference).

Each arm runs the same pick-and-place cycle on its own side: the supply block on its side of the
carton and the half of the carton's width on its side. Both arms hold the closing axis along -y (the
only roll the YAM wrist reaches everywhere on the bench, measured). One cycle:

1. pick the top-most flat box of the supply (nearest column first) and hover over it with the tool
   leaning towards the far end of the box, the jaws across the box width, opened just wider than it;
2. wait until the measured tool is over the box (the real tool trails its command), then descend
   slowly so the fingers go down the gaps beside the box, and pinch it at mid-thickness: the jaw
   target closes at ``close_speed`` to a position 4 mm inside each face (the pad force is the servo's
   kp times that shortfall; a full-force or stepped close slammed a finger 5 mm into the box);
3. lift straight up (if the box does not come along, open, retreat and skip that box for a while),
   carry it high over the carton rim, turning the tool so the held box is aligned with the carton;
4. lower it onto the next free slot of the arm's half of the carton (bottom layer first; the arms never work in the same row of the carton at once), open 3 mm per side (the finger
   backs stay clear of the neighbouring boxes) and retreat straight up.

Grip contact (measured over 120 s runs, robot geoms against boxes): the deepest penetration is about
1.1-1.3 mm, single 5 ms steps while lowering or lifting; 99 % of the held steps stay below 0.9 mm.

On the reference YAM pair, ``reset`` runs a kinematic reach check (``reach_shortfalls``) for the
supply and far carton row. Alternate cards require their own trajectories.

Privileged: it reads box poses and slot occupancy from the simulator. It acts only through the env's
action space; it never moves a body. It is not a vision policy. It exists as a reference and as a
demonstration source. The arms reserve carton rows and can re-grasp an accessible misplaced box
before the rework assist is due.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace

import numpy as np

from deploybench.embodiments.catalog import FRANKA_FR3_DUO_ROBOTIQ2F85, UR5E_PAIR
from deploybench.tasks.box_packing.env import BoxPackingEnv
from deploybench.tasks.common import robotiq
from deploybench.tasks.common.control import mat_to_quat, quat_matrix, slerp_step, unit
from deploybench.tasks.common.controllers import require_reference_robot

_UP = np.array([0.0, 0.0, 1.0])
_DOWN = np.array([0.0, 0.0, -1.0])
# finger joint range of the YAM linear_4310 gripper: open (m, pad inner face from the tool centre) to closed
_OPEN_HALF, _CLOSED_HALF = 0.0475, -0.005
# At the packing tilt the YAM housing extends 51 mm sideways and starts 52 mm above the TCP.
# Allow for lateral tracking error and a little vertical clearance at the rim.
_WRIST_WALL_MARGIN = 0.060
_WRIST_ABOVE_TCP = 0.050
# Offset the TCP above the box centre so the moving 2F-85 pad tip grabs
# the top box alone. Keep the wider four-bar linkage clear of the carton.
_PAD_OFFSET = 0.026
_RIM_CLEARANCE = 0.125


@dataclass(frozen=True)
class ExpertConfig:
    speed: float = 0.50  # m/s: TCP command speed in free space
    carry_speed: float = 0.40  # m/s with a box held (faster rattles the box between the pads: 0.5 gave 2 mm)
    descend_speed: float = 0.10  # m/s: final approach with the fingers in the gaps
    slow_zone: float = 0.03  # m: the last stretch of a descent (pick or place) runs at descend_speed
    turn_speed: float = 1.5  # rad/s: tool orientation command speed
    travel_z: float = 0.17  # m: tool height when moving sideways with a box (box bottom clears the carton rim)
    lift_above: float = 0.045  # m: a box from high in the supply stack is first lifted at least this far
    hover_above: float = 0.075  # m: hover this far above the grasp height before descending
    approach_clearance: float = 0.0065  # m per side between a pad and the box while approaching
    release_clearance: float = 0.003  # m per side when letting go in the carton (the finger backs clear the neighbours)
    align_tol: float = 0.0035  # m: measured tool must be this close (xy) before descending onto a box
    place_align_tol: float = 0.004  # m: the same before lowering a held box into the carton
    align_timeout_s: float = 2.0
    tilt_deg: float = 25.0  # lean of the tool about the closing axis (tip towards +x, the far end of the boxes)
    squeeze: float = 0.004  # m: each pad is commanded this far inside the box face (a position servo, kp 2000 N/m)
    close_speed: float = 0.04  # m/s per pad: the jaw target closes at this speed (a step slams a finger into the box)
    close_s: float = 0.35  # s from the start of closing to the lift (the jaw ramp takes about 0.26 s of it)
    open_s: float = 0.20
    settle_s: float = 0.08
    place_lift: float = 0.0045  # m: keep the pads clear of the layer underneath at release
    retreat_z: float = 0.14  # m: tool height after a release before the next cycle
    skip_s: float = 6.0  # a box that failed a grasp is left alone for this long
    max_yaw_deg: float = 25.0  # boxes yawed further than this are left for later
    regrasp: bool = True  # pick up a box that landed badly (flat but misaligned or off the pattern) and place it again
    stray_max_yaw_deg: float = (
        45.0  # strays yawed further than this are left to the human (the wrist cannot roll that far)
    )


def tool_down_quat(closing_axis: np.ndarray, tilt_deg: float = 0.0) -> np.ndarray:
    """Tool pointing down with its y (closing) axis along the given horizontal direction.

    ``tilt_deg`` leans the approach axis about the closing axis (the pads stay vertical planes across
    the box width). With the closing axis along -y, a lean of 25 degrees towards +x lets both YAM arms
    reach the far row of the carton at travel height (measured with the commanded pose, ``expert`` docs).
    """
    y = unit(np.array([closing_axis[0], closing_axis[1], 0.0]))
    lean = np.cross(y, _DOWN)
    p = math.radians(tilt_deg)
    z = math.cos(p) * _DOWN + math.sin(p) * lean
    return mat_to_quat(np.stack([np.cross(y, z), y, z], axis=1))


def _gripper_cmd_for_half_opening(half: float) -> float:
    """Gripper command (-1 open ... +1 closed) that puts the pad inner faces ``half`` m from the tool centre."""
    return float(np.clip(2.0 * (_OPEN_HALF - half) / (_OPEN_HALF - _CLOSED_HALF) - 1.0, -1.0, 1.0))


HOVER_MIN = (0.12, 0.16)  # m: lowest hover height, lowest height of the waypoint above the grasp


class _Arm:
    """State machine of one arm (side 0 = left, +y; side 1 = right, -y)."""

    def __init__(
        self,
        side: int,
        index: int,
        cfg: ExpertConfig,
        env: BoxPackingEnv,
    ) -> None:
        self.side, self.index, self.cfg, self.env = side, index, cfg, env
        self.demo = None
        self.base_cfg = cfg
        self.outer_first = False
        self.rise_first = False  # clear tall supply columns before crossing them
        self.contact_shift = 0.0
        self.pause = 0
        # carton slots this arm fills, as (slot side, k): its own half
        self.slots = [(side, k) for k in range(env.cfg.carton.cols)]
        self.state = "start"
        self.cmd_pos = np.zeros(3)
        self.cmd_quat = np.array([1.0, 0, 0, 0])
        self.gripper = -1.0
        self.box: int | None = None
        self.slot: tuple[int, int] | None = None  # (layer, k) of the target carton slot
        self.slot_xy: tuple[float, float] | None = None  # its world x, y (read by the other arm)
        self.peers: list[_Arm] = []
        self.timer = 0
        self.skip: dict[int, float] = {}
        self.stats = {"picks": 0, "grasp_failures": 0, "releases": 0}
        bc = env.cfg.box
        self.robotiq = env.embodiment.id in (FRANKA_FR3_DUO_ROBOTIQ2F85.id, UR5E_PAIR.id)
        if self.robotiq:
            self.approach = robotiq.command(bc.width + 2 * cfg.approach_clearance)
            self.hold = robotiq.command(bc.width - 2 * cfg.squeeze)
            self.let_go = robotiq.command(bc.width + 2 * cfg.release_clearance)
        else:
            self.approach = _gripper_cmd_for_half_opening(bc.width / 2 + cfg.approach_clearance)
            self.let_go = _gripper_cmd_for_half_opening(bc.width / 2 + cfg.release_clearance)
            self.hold = _gripper_cmd_for_half_opening(bc.width / 2 - cfg.squeeze)
        self.pick_pos = np.zeros(3)
        self.place_pos = np.zeros(3)
        self.pick_quat = self.cmd_quat
        self.place_quat = self.cmd_quat

    # ------------------------------------------------------------------ helpers

    def _closing_axis(self, width_axis: np.ndarray) -> np.ndarray:
        """Closing axis along the box width, signed towards -y (the roll both wrists reach everywhere)."""
        w = unit(np.array([width_axis[0], width_axis[1], 0.0]))
        return w if w[1] < 0 else -w

    def _move(self, goal: np.ndarray, speed: float) -> bool:
        d = goal - self.cmd_pos
        n = float(np.linalg.norm(d))
        step = speed * self.env.control_dt
        if n <= step:
            self.cmd_pos = goal.copy()
            return True
        self.cmd_pos = self.cmd_pos + d / n * step
        return False

    def _turn(self, goal: np.ndarray) -> bool:
        self.cmd_quat = slerp_step(self.cmd_quat, goal, self.cfg.turn_speed * self.env.control_dt)
        return bool(abs(float(np.dot(self.cmd_quat, goal))) > 1.0 - 1e-9)

    def _descent_speed(self, z: float, z_goal: float) -> float:
        """Fast while well above the goal, slow for the last ``slow_zone`` (fingers going down the gaps)."""
        return self.cfg.speed * 0.6 if z - z_goal > self.cfg.slow_zone else self.cfg.descend_speed

    def _close_jaws(self) -> bool:
        """Move the jaw target towards the squeeze target at ``close_speed``; True once it is there."""
        step = (
            self.cfg.close_speed * self.env.control_dt * 2.0 / (_OPEN_HALF - _CLOSED_HALF)
        )  # command units per control step
        gap = self.hold - self.gripper
        if abs(gap) <= step:
            self.gripper = self.hold
            return True
        self.gripper += math.copysign(step, gap)
        return False

    def _grasp_error(self, obs: dict, snap) -> float:
        """Distance from the intended pinch centre, including Robotiq fingertip travel."""
        delta = obs["tcp_pos"][self.index] - snap.pos[self.box]
        if self.robotiq:
            delta[2] -= _PAD_OFFSET
        return float(np.linalg.norm(delta))

    def _measured_error(self, obs: dict) -> np.ndarray:
        return obs["tcp_pos"][self.index] - self.cmd_pos

    def _steps(self, seconds: float) -> int:
        return max(1, math.ceil(seconds / self.env.control_dt - 1e-9))

    def _step_aside(self) -> None:
        """Without work, wait beside the carton: an arm left over it blocks the other one at the middle columns."""
        c = self.env.cfg
        sign = 1.0 if self.side == 0 else -1.0
        y = c.layout.carton_y + sign * (c.carton.inner_y / 2 + 0.06)
        if sign * (self.cmd_pos[1] - y) < 0:
            self._move(np.array([c.layout.carton_x - 0.08, y, self.cfg.travel_z]), self.cfg.speed)

    # ------------------------------------------------------------------ choosing work

    def _free_slot(self, snap, lifting: int | None = None) -> tuple[int, int] | None:
        """Next (layer, k) of the carton pattern this arm can fill: empty, supported, and not in the peer's row."""
        c = self.env.cfg
        n_k = len(self.slots)
        inside = np.flatnonzero(snap.in_carton)
        # A recovery pick vacates its own slot. It cannot support the next layer
        # and might be the only vacant slot if the final placement went wrong.
        if lifting is not None:
            inside = inside[inside != lifting]

        def occupied(layer: int, k: int) -> bool:
            x, y, z = c.carton_slot(*self.slots[k], layer)
            return any(
                abs(snap.pos[i][0] - x) < 0.06
                and abs(snap.pos[i][1] - y) < c.carton.pitch / 2
                and abs(snap.pos[i][2] - z) < (0.014 if self.robotiq else 0.016)
                for i in inside
            )

        busy = [p.slot_xy[0] for p in self.peers if p.slot_xy is not None]  # rows the other arm is working in

        # the two middle columns are one pitch apart: both wrists there at once collide
        def middle(y: float) -> bool:
            return abs(y - c.layout.carton_y) < c.carton.pitch

        peer_in_middle = any(p.slot_xy is not None and middle(p.slot_xy[1]) for p in self.peers)
        for layer in range(c.carton.layers):
            for k in range(n_k):
                x, y, _ = c.carton_slot(*self.slots[k], layer)
                if any(abs(x - bx) < 0.1 for bx in busy) or (peer_in_middle and middle(y)):
                    continue
                if not occupied(layer, k) and (layer == 0 or occupied(layer - 1, k)):
                    return layer, k
            # strictly layer by layer: a slot left behind becomes a narrow well between stacked boxes
            if not all(occupied(layer, k) for k in range(n_k)):
                return None
        return None

    def _choose_box(self, snap, t: float) -> int | None:
        best, best_key = None, None
        cy = self.env.cfg.layout.carton_y
        for i in np.flatnonzero(snap.supply_side == self.side):
            if self.skip.get(int(i), -1.0) > t or not snap.at_rest[i]:
                continue
            r = quat_matrix(snap.quat[i])
            if abs(r[2, 2]) < math.cos(math.radians(15.0)):
                continue  # not lying flat
            width_axis = r[:, 0]
            yaw = math.degrees(math.atan2(width_axis[0], abs(width_axis[1])))  # off the y axis
            if abs(yaw) > self.cfg.max_yaw_deg:
                continue
            # Keep top-layer precedence even when a demonstration starts at the outer edge.
            distance = abs(float(snap.pos[i][1]) - cy)
            key = (-round(float(snap.pos[i][2]), 3), -distance if self.outer_first else distance)
            if best_key is None or key < best_key:
                best, best_key = int(i), key
        return best

    def _choose_stray(self, snap, t: float) -> int | None:
        """A box lying flat at rest that is not packed and not in a supply: misplaced in the carton or loose on the bench.

        The process takes such a box out as an assist after a few seconds, so re-grasping it is worth it only if
        it is quick; the nearest stray on this arm's side of the carton is taken first.
        """
        cfg, lay = self.cfg, self.env.cfg.layout
        c_top = self.env.cfg.carton.floor_t + self.env.cfg.carton.wall_h
        held = {p.box for p in self.peers if p.box is not None}
        best, best_d = None, None
        astray = (snap.in_carton & (~snap.placed_ok | self._off_pattern(snap))) | snap.loose
        for i in np.flatnonzero(snap.active & snap.at_rest & astray):
            i = int(i)
            if i in held or self.skip.get(i, -1.0) > t:
                continue
            p = snap.pos[i]
            if (p[1] >= lay.carton_y) != (self.side == 0) or p[2] > c_top or not 0.38 < p[0] < 0.74:
                continue
            if self.robotiq and snap.in_carton[i] and p[2] + _PAD_OFFSET < _RIM_CLEARANCE:
                # A deep recovery near the wall wedges the four-bar linkage
                # against the rim even when the open fingertips fit.
                gap = self.env.cfg.carton.inner_y / 2 - abs(p[1] - lay.carton_y)
                if gap < _WRIST_WALL_MARGIN:
                    continue
            r = quat_matrix(snap.quat[i])
            if abs(r[2, 2]) < math.cos(math.radians(15.0)):
                continue  # on its edge or leaning: not graspable from above
            width_axis = r[:, 0]
            yaw = math.degrees(math.atan2(width_axis[0], abs(width_axis[1])))
            if abs(yaw) > cfg.stray_max_yaw_deg:
                continue
            d = float(np.linalg.norm(p[:2] - self.cmd_pos[:2]))
            if best_d is None or d < best_d:
                best, best_d = i, d
        return best

    def _off_pattern(self, snap) -> np.ndarray:
        """Boxes that count as packed but straddle two slots, with nothing on them: they block a neighbour slot."""
        c = self.env.cfg
        slots = np.array([c.carton_slot(side, k, 0)[:2] for side in (0, 1) for k in range(c.carton.cols)], dtype=float)
        out = np.zeros(len(snap.pos), dtype=bool)
        inside = np.flatnonzero(snap.in_carton)
        for i in inside:
            p = snap.pos[i]
            d = np.abs(slots - p[:2])
            if ((d[:, 0] < 0.03) & (d[:, 1] < 0.018)).any():
                continue
            out[i] = not any(
                snap.pos[j][2] > p[2] + 0.014
                and abs(snap.pos[j][0] - p[0]) < c.box.length
                and abs(snap.pos[j][1] - p[1]) < c.box.width
                for j in inside
            )
        return out

    # ------------------------------------------------------------------ the cycle

    def _sample_pick(self, stray: bool) -> None:
        """Change the approach each cycle while keeping the jaws parallel to the box faces."""
        demo, base = self.demo, self.base_cfg
        rng = demo.rng
        self.cfg = replace(
            base,
            speed=base.speed * rng.uniform(0.85, 1.03),
            carry_speed=base.carry_speed * rng.uniform(0.9, 1.0),
            travel_z=base.travel_z + rng.uniform(0, 0.006),
            tilt_deg=base.tilt_deg + rng.uniform(-1.5, 1.5),
        )
        self.contact_shift = rng.uniform(-0.002, 0.002)
        self.pause = demo.pause_steps()
        order = "outer_first" if self.outer_first else "inner_first"
        demo.note("strategy", arm=self.index, target=self.box, name="regrasp" if stray else order)
        demo.note(
            "grasp",
            arm=self.index,
            target=self.box,
            tilt_deg=self.cfg.tilt_deg,
            shift_m=self.contact_shift,
            travel_z=self.cfg.travel_z,
            speed=self.cfg.speed,
            carry_speed=self.cfg.carry_speed,
        )

    def act(self, obs: dict, snap, t: float) -> tuple[np.ndarray, np.ndarray, float]:
        c, cfg = self.env.cfg, self.cfg
        if self.state == "start":
            self.cmd_pos = obs["tcp_pos"][self.index].copy()
            self.cmd_quat = obs["tcp_quat"][self.index].copy()
            self.state = "idle"
        # The assist clock can expire while travelling to an ungrasped stray.
        # Never chase a recycled body into its hidden park slot or new supply.
        if self.state in ("to_hover", "wrong_hover", "realign", "align", "descend", "settle_pick", "close") and (
            not snap.active[self.box] or np.linalg.norm(snap.pos[self.box] - self.pick_pos) > 0.035
        ):
            if self.state in ("wrong_hover", "realign"):
                self.demo.note("recovery", arm=self.index, target=self.box, name="target_lost", reached=False)
            self.state, self.timer = "abort", 0
        if self.state == "idle":
            if obs["carton_present"]:
                stray = self._choose_stray(snap, t) if cfg.regrasp else None
                box = stray if stray is not None else self._choose_box(snap, t)
                slot = self._free_slot(snap, lifting=stray)
                if box is not None and slot is not None:
                    self.box, self.slot = box, slot
                    if self.demo is not None:
                        self._sample_pick(stray is not None)
                        cfg = self.cfg
                    r = quat_matrix(snap.quat[box])
                    p = snap.pos[box]
                    self.pick_pos = np.array([p[0], p[1], p[2]])  # tool centre at the box centre
                    sx, sy, sz = c.carton_slot(*self.slots[slot[1]], slot[0])
                    self.place_pos = np.array([sx, sy, sz + cfg.place_lift])
                    # Track the same point along the long side when rotating into the carton.
                    if self.contact_shift:
                        self.pick_pos[:2] += self.contact_shift * np.cross(_UP, self._closing_axis(r[:, 0]))[:2]
                        self.place_pos[0] += self.contact_shift
                    tilt_pick = tilt_place = cfg.tilt_deg
                    self.pick_quat = tool_down_quat(self._closing_axis(r[:, 0]), tilt_pick)
                    self.slot_xy = (sx, sy)
                    self.place_quat = tool_down_quat(np.array([0.0, -1.0, 0.0]), tilt_place)
                    if self.robotiq:
                        # The pad extends 18.75 mm past its centre and advances
                        # another 11 mm at the 45 mm product width.
                        self.pick_pos[2] += _PAD_OFFSET
                        self.place_pos[2] += _PAD_OFFSET
                        self.place_pos[2] = max(self.place_pos[2], _RIM_CLEARANCE if abs(sy) > 0.12 else 0.099)
                        if self.side == 1:
                            self.pick_quat = tool_down_quat(-self._closing_axis(r[:, 0]), -tilt_pick)
                            self.place_quat = tool_down_quat(np.array([0.0, 1.0, 0.0]), -tilt_place)
                    self.gripper = self.approach
                    self.state = "to_hover"
                    if self.demo is not None and stray is None and self.demo.mistake():
                        self.state = "wrong_hover"
                        self.demo.note("mistake", arm=self.index, target=self.box, name="off_center_hover")
            if self.state == "idle":
                self._step_aside()
        elif self.state in ("to_hover", "wrong_hover"):
            hover = self.pick_pos + np.array([0.0, 0.0, cfg.hover_above])
            hover[2] = max(hover[2], HOVER_MIN[0])
            # Keep the long Robotiq fingers above the carton until the
            # measured wrist has crossed the rim on its way back to supply.
            high_z = 0.20 if self.robotiq else HOVER_MIN[1]
            high = np.array([hover[0], hover[1], max(hover[2], high_z)])
            if self.state == "wrong_hover":
                # Aim toward the near end of the box, then recenter before descending.
                high[0] -= 0.035
            if self.rise_first and self.cmd_pos[2] < high[2] - 0.005:
                # An outer pick crosses the inner columns. Climb beside them, not through them.
                self._move(np.array([*self.cmd_pos[:2], high[2]]), cfg.speed)
                arrived = False
            else:
                arrived = self._move(high, cfg.speed)
            turned = self._turn(self.pick_quat)
            if arrived and turned:
                self.state, self.timer = ("realign" if self.state == "wrong_hover" else "align"), 0
        elif self.state in ("align", "realign"):
            self.timer += 1
            # follow the box (it can shift when something touches the block)
            if self.box is not None:
                p = snap.pos[self.box]
                self.pick_pos = np.array([p[0], p[1], p[2] + (_PAD_OFFSET if self.robotiq else 0)])
                if self.contact_shift:
                    axis = self._closing_axis(quat_matrix(snap.quat[self.box])[:, 0])
                    self.pick_pos[:2] += self.contact_shift * np.cross(_UP, axis)[:2]
                if self.state == "realign":
                    goal = self.cmd_pos.copy()
                    goal[:2] = self.pick_pos[:2]
                    if not self._move(goal, cfg.speed):
                        return self.cmd_pos, self.cmd_quat, self.gripper
                else:
                    self.cmd_pos[:2] = self.pick_pos[:2]
            self._turn(self.pick_quat)
            err = self._measured_error(obs)
            if (
                np.linalg.norm(err[:2]) < cfg.align_tol and self.timer >= 3
            ) or self.timer * self.env.control_dt > cfg.align_timeout_s:
                if self.state == "realign":
                    error = float(np.linalg.norm(err[:2]))
                    reached = error < cfg.align_tol
                    self.demo.note(
                        "recovery", arm=self.index, target=self.box, name="recenter", reached=reached, error_m=error
                    )
                    if not reached:
                        self.state, self.timer = "abort", 0
                        return self.cmd_pos, self.cmd_quat, self.gripper
                self.state = "descend"
        elif self.state == "descend":
            goal = self.pick_pos.copy()
            arrived = self._move(goal, self._descent_speed(self.cmd_pos[2], goal[2]))
            self.cmd_pos[:2] = goal[:2]
            if arrived:
                self.state, self.timer = "settle_pick", 0
        elif self.state == "settle_pick":
            self.timer += 1
            if self.pause and self.timer == 1:
                self.demo.note("pause", arm=self.index, target=self.box, steps=self.pause)
            if self.timer >= self._steps(cfg.settle_s) + self.pause:
                self.state, self.timer = "close", 0
        elif self.state == "close":
            self.timer += 1
            if self._close_jaws() and self.timer >= self._steps(cfg.close_s):
                self.stats["picks"] += 1
                self.state = "lift"
        elif self.state == "lift":
            top = max(cfg.travel_z, self.pick_pos[2] + cfg.lift_above)
            arrived = self._move(np.array([self.cmd_pos[0], self.cmd_pos[1], top]), cfg.carry_speed)
            near = self._grasp_error(obs, snap)
            if near > 0.035 and self.cmd_pos[2] > self.pick_pos[2] + 0.03:
                self.stats["grasp_failures"] += 1
                self.skip[int(self.box)] = t + cfg.skip_s
                self.state, self.timer = "abort", 0
            elif arrived:
                self.state = "carry"
        elif self.state == "carry":
            goal = np.array([self.place_pos[0], self.place_pos[1], cfg.travel_z])
            arrived = self._move(goal, cfg.carry_speed)
            turned = self._turn(self.place_quat)
            near = self._grasp_error(obs, snap)
            if near > 0.045:  # dropped on the way
                self.stats["grasp_failures"] += 1
                self.state, self.timer = "abort", 0
            elif arrived and turned:
                self.state, self.timer = "align_place", 0
        elif self.state == "align_place":
            self.timer += 1
            err = self._measured_error(obs)
            if (
                np.linalg.norm(err[:2]) < cfg.place_align_tol and self.timer >= 3
            ) or self.timer * self.env.control_dt > cfg.align_timeout_s:
                self.state, self.timer = "lower", 0
        elif self.state == "lower":
            goal = self.place_pos.copy()
            arrived = self._move(goal, self._descent_speed(self.cmd_pos[2], goal[2]))
            if arrived:
                self.state, self.timer = "settle_place", 0
        elif self.state == "settle_place":
            self.timer += 1
            if self.timer >= self._steps(cfg.settle_s):
                self.state, self.timer = "release", 0
        elif self.state == "release":
            self.gripper = self.let_go
            self.timer += 1
            if self.timer >= self._steps(cfg.open_s):
                self.stats["releases"] += 1
                self.state = "retreat"
        elif self.state == "retreat":
            # A fast vertical withdrawal swings the wrist outwards. Keep the approach speed
            # beside a wall until the measured TCP puts the housing above the rim.
            wall_gap = c.carton.inner_y / 2 - abs(self.cmd_pos[1] - c.layout.carton_y)
            wrist_z = obs["tcp_pos"][self.index, 2] + _WRIST_ABOVE_TCP
            speed = cfg.speed * 0.6
            if 0 <= wall_gap < _WRIST_WALL_MARGIN and wrist_z < c.inner_floor_z + c.carton.wall_h:
                speed = min(speed, cfg.descend_speed)
            arrived = self._move(np.array([self.cmd_pos[0], self.cmd_pos[1], cfg.retreat_z]), speed)
            if arrived:
                self.box = self.slot = self.slot_xy = None
                self.state = "idle"
        elif self.state == "abort":
            self.gripper = self.approach
            self.timer += 1
            if self.timer >= self._steps(cfg.open_s):
                self.state = "retreat"
        return self.cmd_pos, self.cmd_quat, self.gripper


REACH_TOL = 0.010  # m: a work point counts as reachable when the kinematic IK ends this close to it


def reach_shortfalls(env: BoxPackingEnv, cfg: ExpertConfig) -> dict[str, float]:
    """Kinematic reach check of two extreme points per arm: ``{"arm: point": residual in m}`` for those out of reach.

    The points are the grasp point of the supply box nearest the carton and the carton slot farthest from the robot
    (tool at the slot, in the expert's pose). IK only, no collision check; it moves nothing.
    """
    c = env.cfg
    robotiq = env.embodiment.id in (FRANKA_FR3_DUO_ROBOTIQ2F85.id, UR5E_PAIR.id)
    out = {}
    for side, arm in enumerate(env.arm_names):
        sign = -1 if robotiq and side == 1 else 1
        quat = tool_down_quat(np.array([0.0, -float(sign), 0.0]), sign * cfg.tilt_deg)
        far = max((c.carton_slot(side, k, 0) for k in range(c.carton.cols)), key=lambda s: s[0])
        points = {
            "supply box": c.supply_slot(side, 0, 0),
            "far carton slot": (far[0], far[1], far[2] + cfg.place_lift),
        }
        for label, xyz in points.items():
            position = np.array(xyz)
            if robotiq:
                position[2] += _PAD_OFFSET
                if label == "far carton slot":
                    position[2] = max(position[2], _RIM_CLEARANCE)
            pos, rot = env._to_mount(position, quat)
            q = env._q_cmd.copy() if robotiq else env.ik.home.copy()
            for _ in range(300):
                q = env.ik.solve(q, {arm: (pos, rot)})
            miss = float(np.linalg.norm(env.ik.tcp_poses(q)[arm][0] - pos))
            if miss > REACH_TOL:
                out[f"{arm}: {label}"] = miss
    return out


class BoxPackingExpert:
    """Each arm packs its own half with the gripper calibration for the mounted robot."""

    name = "box_packing_expert"
    kind = "scripted"
    version = "0.7"

    def __init__(self, config: ExpertConfig | None = None) -> None:
        self._default_cfg = ExpertConfig()
        self.cfg = config or self._default_cfg
        self.config = asdict(self.cfg)
        self.state = "idle"
        self.arms: list[_Arm] = []

    def reset(self, env: BoxPackingEnv, obs: dict) -> None:
        if env.arm_names != ("left", "right"):
            raise ValueError("the box-packing expert supports two arms named left and right")
        if env.embodiment.id in (FRANKA_FR3_DUO_ROBOTIQ2F85.id, UR5E_PAIR.id):
            ur_steel = env.embodiment.id == UR5E_PAIR.id and env.backend_name == "steel"
            default = ExpertConfig(
                approach_clearance=0.002 if ur_steel else 0.003,
                carry_speed=0.26 if ur_steel else 0.4,
                descend_speed=0.075 if ur_steel else 0.1,
                place_lift=0.034,
                tilt_deg=0,
                travel_z=0.215,
                retreat_z=0.205,
                squeeze=0.003,
                close_s=0.4,
                open_s=0.25,
                settle_s=0.15,
            )
        else:
            require_reference_robot(env)
            default = ExpertConfig()
        # Respect an explicit cfg assigned before reset. A controller reused
        # with another mount should only replace the previous automatic preset.
        if self.cfg is self._default_cfg:
            self.cfg = default
        self._default_cfg = default
        self.config = asdict(self.cfg)
        short = reach_shortfalls(env, self.cfg)
        if short:
            detail = ", ".join(f"{k} short by {v * 1000:.0f} mm" for k, v in short.items())
            raise ValueError(
                f"robot {env.embodiment.id!r} cannot reach the work points of this bench (kinematics only: {detail}); "
                "check the mount and gripper configuration"
            )
        self.env = env
        self.arms = [_Arm(side, side, self.cfg, env) for side in (0, 1)]
        for arm in self.arms:
            arm.peers = [a for a in self.arms if a is not arm]
            arm.demo = getattr(self, "demo", None)
            if arm.demo is not None:
                arm.outer_first = bool(arm.demo.rng.integers(2))
                arm.rise_first = env.backend_name == "steel"
        self.state = "idle"

    def act(self, obs: dict) -> np.ndarray:
        snap = self.env.process.snapshot()
        t = float(obs["time"])
        out = []
        for arm in self.arms:
            pos, quat, grip = arm.act(obs, snap, t)
            out += [*pos, *quat, grip]
        self.state = "/".join(a.state for a in self.arms)
        return np.array(out)

    def annotate(self) -> dict:
        return {
            "arm_state": [a.state for a in self.arms],
            "arm_target": [a.box if a.box is not None else -1 for a in self.arms],
            "arm_slot": [a.slot if a.slot is not None else (-1, -1) for a in self.arms],
        }

    def stats(self) -> dict:
        return {f"{('left', 'right')[a.side]}_{k}": v for a in self.arms for k, v in a.stats.items()}


def make_expert() -> BoxPackingExpert:
    return BoxPackingExpert()


def make_demo_expert() -> BoxPackingExpert:
    """Reduce box swing and settle within 2 mm before the curved transfer descends."""
    return BoxPackingExpert(ExpertConfig(carry_speed=0.32, place_align_tol=0.002, descend_speed=0.08))
