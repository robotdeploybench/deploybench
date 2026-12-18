"""Privileged one-transfer lookahead for the YAM rotary loader.

A private solver world tests grasp and withdrawal paths. The real session only
receives ordinary 16-D TCP and jaw commands, one at a time. Both worlds use the
same peeler clock and release judge. Planning time counts as controller latency.
"""

from __future__ import annotations

import copy
import math
from collections import deque
from dataclasses import dataclass, replace
from types import SimpleNamespace

import mujoco
import numpy as np

from deploybench.sim.mujoco_backend import MujocoBackend
from deploybench.tasks.artichoke.config import PROTOCOL
from deploybench.tasks.artichoke.dynamics import _quat_z_axis
from deploybench.tasks.artichoke.expert import ExpertConfig, ScriptedExpert, tool_quat
from deploybench.tasks.common.control import quat_matrix
from deploybench.tasks.common.controllers import require_reference_robot


def _profiles():
    # Pitch in degrees, yaw offset in radians and whether to check for a regrasp during lift.
    directions = (
        (35, 0, False),
        (35, -0.35, False),
        (35, 0.35, False),
        (30, 0, True),
        (30, 0.4, True),
        (30, -0.4, True),
        (40, 0, True),
        (27, 0, False),
        (22, 0.15, True),
        (22, -0.15, True),
    )
    # Aim below the head centre, jaw clearance and depth past centre (metres).
    for offsets in ((0.008, 0.002, 0.005), (0.004, 0.006, 0.012), (0.014, -0.002, 0.008), (0.008, 0, 0.021)):
        for direction in directions:
            yield (*direction, *offsets)
    # Shallow approaches reach behind the lip without swinging the camera into it.
    for pitch in (20, 25, 30, 15):
        for offsets in ((0.016, 0, 0.013), (0.010, 0.002, 0.016), (0.008, 0.003, 0.024), (0.012, 0.003, 0.008)):
            for yaw in (0, -0.1, 0.1, -0.2, 0.2):
                yield (pitch, yaw, True, *offsets)


@dataclass(frozen=True)
class _Approach:
    """Sample once per transfer. Every candidate previews the same entry and timing."""

    speed_scale: float
    mouth_x: float
    arc_height: float
    pause: int
    mistake: bool


class _Transfer(ScriptedExpert):
    """Give one arm exclusive access to the window until it releases and clears the hole."""

    def __init__(self, env, obs, item, side, profile, *, settle, approach=None):
        pitch, yaw, self.check_lift, aim, clearance, depth = profile
        super().__init__(
            ExpertConfig(
                grasp_depth=depth,
                check_feasible=False,
                aim_below=aim,
                jaw_clearance=clearance,
                release_z=0.055,
                place_angle_deg=(10.0, 1.0),
                hole_horizon_s=3.3 if settle else 3.6,
                hole_lead_s=1.6 if settle else 1.3,
                lead_margin_s=0.30 if settle else 0.14,
                steepen_deg=0,
            )
        )
        self.demo_entry = approach
        self.entry_ready = False
        self.pause = 0
        self.profile = profile
        self.note = None
        if approach:
            self.config = replace(
                self.config,
                speed=self.config.speed * approach.speed_scale,
                mouth_x=approach.mouth_x,
            )
        self.reset(env, obs)
        self.side = side
        self.item = item
        self.started = False
        self.bias = np.zeros(3)
        heading = self._station_yaw(self.arms[side], env.process.snapshot().head[item])
        self.approach = tool_quat(heading + yaw, math.radians(pitch))

    def _choose_target(self, arm, snap):
        if self.started:
            return False
        if self.demo_entry and not self.entry_ready:
            entry = self.demo_entry
            self.entry_ready = True
            self.pause = entry.pause
            if entry.mistake:
                self._go(arm, "wrong_entry")
                self.note = ("mistake", {"name": "wrong_entry"})
                return False
            if self.pause:
                self._go(arm, "pause")
                return False
        self.started = True
        if self.demo_entry:
            pitch, yaw, _, aim, _, depth = self.profile
            self.note = (
                "grasp",
                dict(
                    pitch_deg=pitch,
                    yaw_offset_rad=yaw,
                    aim_m=aim,
                    depth_m=depth,
                    mouth_x=self.config.mouth_x,
                    arc_height_m=self.demo_entry.arc_height,
                    speed=self.config.speed,
                ),
            )
        arm.target = self.item
        quat, axis, _ = self.approach
        arm.path = {"quat": quat, "axis": axis}
        return True

    def _step_arm(self, arm, obs, snap):
        if arm.index != self.side:
            arm.grip = -1.0
            self._move(arm, *self._gate(arm), self.config.speed)
        elif arm.state == "mouth" and self.demo_entry and snap.in_pile[arm.target]:
            # Bend the open approach inside the predictor. The final mouth pose and
            # the measured arrival check still belong to the feedback controller.
            start, _ = self._gate(arm)
            delta = arm.path["mouth"] - start
            duration = 1.5 * np.linalg.norm(delta) / self.config.speed
            u = (self.t - arm.since) / max(self.env.control_dt, duration)
            if u < 1.0:
                point = start + delta * (u * u * (3 - 2 * u))
                s = 1 - abs(2 * u - 1)
                point[2] += self.demo_entry.arc_height * s * s * (3 - 2 * s)
                self._move(arm, point, arm.path["quat"], self.config.speed)
            else:
                super()._step_arm(arm, obs, snap)
        elif arm.state in ("wrong_entry", "realign"):
            # Approach too far outboard and correct at the gate, clear of the heap.
            pos, quat = self._gate(arm)
            if arm.state == "wrong_entry":
                pos[1] += arm.side * 0.035
            if self._move(arm, pos, quat, self.config.speed * 0.5):
                if arm.state == "wrong_entry":
                    self._go(arm, "realign")
                elif np.linalg.norm(obs["tcp_pos"][self.side] - pos) <= 0.008:
                    self._go(arm, "pause" if self.pause else "gate")
                    self.note = (
                        "recovery",
                        {
                            "name": "recenter_at_gate",
                            "reached": True,
                            "error_m": float(np.linalg.norm(obs["tcp_pos"][self.side] - pos)),
                        },
                    )
        elif arm.state == "pause":
            if self.pause == self.demo_entry.pause:
                self.note = ("pause", {"steps": self.pause})
            self.pause -= 1
            if not self.pause:
                self._go(arm, "gate")
        else:
            super()._step_arm(arm, obs, snap)

    # Only bias the servo-lag-compensated target during descent and release.
    # Hole selection and judging use the physical centre.
    def _servo_target(self, hole):
        return super()._servo_target(hole) + self.bias


def _overlap(a, b, depth):
    """Reject non-finger strikes and arm crossings in either predictor."""
    if b.startswith("robot/"):
        a, b = b, a
    if not a.startswith("robot/"):
        return 0.0
    if b.startswith("robot/") and a.split("/")[1] == b.split("/")[1] and a.endswith("_pad") and b.endswith("_pad"):
        return 0.0
    if not a.endswith(("_pad", "_finger")) or b.startswith("robot/"):
        return math.inf
    return 0.0 if b.startswith("art") else depth


class _Preview(MujocoBackend):
    """Reject arm strikes at physics rate. Allow small compliant finger contact with the bin."""

    mutable_fields = ("geom_group", "geom_contype", "geom_conaffinity", "geom_rgba")

    def __init__(self, model):
        super().__init__(model)
        self._robot = tuple(name.startswith("robot/") for name in self._geom_bodies)

    def restore(self, source):
        for field in self.mutable_fields:
            np.copyto(getattr(self.model, field), getattr(source.model, field))
        self._hidden = source._hidden.copy()
        self._kin_stale = source._kin_stale
        self._fwd_stale = source._fwd_stale
        mujoco.mj_copyData(self.data, self.model, source.data)
        self.overlap = 0.0

    def step(self, n=1):
        for _ in range(n):
            super().step(1)
            if not self.data.ncon or self.overlap == math.inf:
                continue
            c = self.data.contact
            for g, h, excluded, dist in zip(
                c.geom1.tolist(), c.geom2.tolist(), c.exclude.tolist(), c.dist.tolist(), strict=True
            ):
                if excluded or not (self._robot[g] or self._robot[h]):
                    continue
                a, b = self._geom_bodies[g], self._geom_bodies[h]
                self.overlap = max(self.overlap, _overlap(a, b, -dist))
                if self.overlap == math.inf:
                    break


class BatchExpert:
    """Plan from the current heap after each transfer. Use the reactive expert with resupply."""

    name = "artichoke_batch_expert"
    kind = "scripted"
    version = "2.4"
    max_repositions = 7
    grasp_variant = None  # Optional demonstration sampler. Always preview the sampled pose before execution.
    state = "init"

    def reset(self, env, obs):
        require_reference_robot(env)
        self.env = env
        self.state = "init"
        self.reactive = None
        self.queue = deque()
        self.annotation = {"arm_state": ["gate"] * 2, "arm_target": [-1] * 2, "arm_hole": [-1] * 2}
        self.preferred = 0
        self.entry = None
        demo = getattr(self, "demo", None)
        self.highest_first = demo is not None and bool(demo.rng.integers(2))
        self.trials = 0
        self.retries = 0
        self.settle = False
        self.moves = [0, 0]
        self.done = False
        if env.cfg.artichoke.pile_target:
            self.reactive = ScriptedExpert()
            self.reactive.reset(env, obs)
            return
        self.preview = copy.copy(env)
        if getattr(env.sim, "preview_port", None) is not None:
            from .lane_preview import SteelLanePreview

            self.preview.sim = SteelLanePreview(env.sim)
        elif env.backend_name == "steel":
            from .steel_preview import SteelPreview

            self.preview.sim = SteelPreview(env.sim)
        else:
            self.preview.sim = _Preview(env.sim.model)
        self.preview._init_robot(env.control_dt)

    def _begin(self, source):
        """Restore a private world, including its heap, active bodies and machine clock."""
        env = self.preview
        env.sim.restore(source.sim)
        env._control_tick, env._physics_ticks = source._control_tick, source._physics_ticks
        env._events = []
        env.process = copy.deepcopy(source.process, {id(source.sim): env.sim, id(source): env})
        env.process.emit = env._events.append
        env._q_cmd = source._q_cmd.copy()
        env._gripper_cmd = source._gripper_cmd.copy()
        return env

    def _branch(self, ctrl):
        """Checkpoint just before descent. Each release starts with exactly this grasp.

        Only the visibility and collision arrays are mutable on the peeler model.
        Share the read-only probes, which reference the same private simulation.
        """
        env = self.preview
        if self.env.backend_name == "steel":
            env.sim.checkpoint()
        src = copy.copy(env)
        src.sim = copy.copy(env.sim)
        src.sim.model = SimpleNamespace(**{key: getattr(env.sim.model, key).copy() for key in env.sim.mutable_fields})
        src.sim.data = copy.copy(env.sim.data)
        src.sim._hidden = env.sim._hidden.copy()
        src.process = copy.deepcopy(env.process, {id(env.sim): src.sim, id(env): src})
        src._q_cmd = env._q_cmd.copy()
        src._gripper_cmd = env._gripper_cmd.copy()

        def restart():
            self._begin(src)
            env.sim.overlap = src.sim.overlap
            return copy.deepcopy(ctrl, {id(env): env, id(ctrl.probes): ctrl.probes})

        return restart

    def _step(self, ctrl, obs, steps):
        ctrl.note = None
        action = ctrl.act(obs)
        events = self.preview._advance(action)
        annotation = ctrl.annotate()
        # Never write a note to the episode from a speculative solver branch.
        if ctrl.note:
            kind, fields = ctrl.note
            annotation["demo_note"] = (kind, dict(fields, arm=ctrl.side, target=ctrl.item))
        steps.append((action, ctrl.state, annotation))
        if self.preview.sim.overlap > 0.0012 or any(e["type"] in ("spilled", "dropped") for e in events):
            return None, None
        load = next((e for e in events if e["type"] == "hole" and e.get("result") == "loaded"), None)
        # The transfer reads the pile directly from the private process. Only
        # the live session needs a second copy of every body and hole label.
        return self.preview._robot_obs(), load

    def _drop(self, ctrl, obs, steps):
        """Require a single upright placement and a clean withdrawal.

        The head centre lies 42% up the head. Its 4 mm allowance above the plate
        filters out pieces balanced on the rim even when the task awards credit.
        """
        env = self.preview
        item = ctrl.item
        side = ctrl.side
        arm = ctrl.arms[side]
        ok = False
        for _ in range(math.ceil(4.25 / env.control_dt)):
            obs, load = self._step(ctrl, obs, steps)
            if obs is None:
                return None
            if load:
                snap = env.process.snapshot()
                if not load["upright"] or load["n"] != 1 or snap.hole_of[item] != load["hole"]:
                    return None
                # Leave five degrees for settling on the moving plate before discharge.
                if _quat_z_axis(snap.quat[item])[2] < math.cos(math.radians(25)):
                    return None
                if snap.local[item, 2] > env.cfg.geom.plate_top + 0.004:
                    return None
                ok = True
            if arm.state in ("exit", "recover"):
                return None
            if arm.target < 0:
                if not ctrl._stats["releases"]:
                    return None
                if ok:
                    return steps
                if env.process.snapshot().in_pile[item] or obs["time"] > ctrl.attempts[-1]["released_t"] + 3:
                    return None
        return None

    def _deliver(self, ctrl, obs, steps):
        """Track the measured head axis, then test small offsets for jaw slip."""
        env = self.preview
        arm = ctrl.arms[ctrl.side]
        for _ in range(math.ceil(4.75 / env.control_dt)):
            obs, load = self._step(ctrl, obs, steps)
            if obs is None or load or arm.target < 0 or arm.state == "recover":
                return None
            if arm.state == "drop":
                break
        else:
            return None
        snap = env.process.snapshot()
        t = ctrl._head_axis(snap, ctrl.item)[2]
        if t < 0.65 or snap.head[ctrl.item, 2] > 0.16:
            return None
        fork = self._branch(ctrl)
        # Offsets in metres relative to the moving seat. Approach from both sides
        # and vary the opening height for stems of different lengths.
        for x, y, z in [
            (0, 0, -0.008),
            (0.007, -0.002, 0),
            (-0.006, 0.003, 0),
            (0.003, 0.007, -0.014),
            (0.003, -0.008, 0.005),
            (0.012, 0.001, -0.01),
            (0, 0, 0.017),
            (0.006, -0.004, 0.022),
            (-0.005, 0.002, 0.012),
            (0.01, 0.007, 0.009),
            (-0.01, -0.009, 0.007),
        ]:
            test = fork()
            test.bias = np.array([x, y, z])
            path = self._drop(test, obs, steps.copy())
            if path:
                return path
        return None

    def _try(self, obs, item, side, profile):
        """Preview an approach, retaining useful withdrawals for a second grasp."""
        self.trials += 1
        env = self._begin(self.env)
        ctrl = _Transfer(env, obs, item, side, profile, settle=self.settle, approach=self.entry)
        arm = ctrl.arms[side]
        steps = []
        exiting = False
        for _ in range(math.ceil(5.75 / env.control_dt)):
            obs, load = self._step(ctrl, obs, steps)
            if obs is None or load or arm.state == "recover":
                return None
            if (
                arm.state == "pull"
                and ctrl.t - arm.since > 0.32
                and not exiting
                and ctrl.check_lift
                and not self.settle
            ):
                snap = env.process.snapshot()
                in_tool = quat_matrix(obs["tcp_quat"][side]).T @ ctrl._head_axis(snap, item)
                if in_tool[0] < -0.15 or in_tool[2] > 0.4:
                    ctrl._abort(arm, "exit", "turn")
            if arm.state == "exit":
                if not ctrl.attempts:
                    return None
                exiting = True
            if exiting and arm.state == "gate":
                snap = env.process.snapshot()
                if np.all(snap.in_pile[self.start.in_pile]):
                    travel = np.linalg.norm(snap.head[item] - self.start.head[item])
                    gain = self.start.head[item, 0] - snap.head[item, 0]
                    axis = ctrl._head_axis(snap, item)
                    better = axis[2] - ctrl._head_axis(self.start, item)[2]
                    desirability = abs(snap.head[item, 0] - 0.64) + 0.4 * max(0, abs(snap.head[item, 1]) - 0.20)
                    score = min(0.03, travel) + axis[2] * 0.2 + better * 0.045 - desirability - env.sim.overlap
                    if (travel > 0.012 or better > 0.15) and gain > -0.073 and score > self.best_gain:
                        self.best_gain = score
                        self.retreat = steps
                return None
            if arm.state == "carry":
                if self.settle:
                    return self._deliver(ctrl, obs, steps)
                snap = env.process.snapshot()
                in_tool = quat_matrix(obs["tcp_quat"][side]).T @ ctrl._head_axis(snap, item)
                if in_tool[0] < -0.5 or in_tool[2] > 0.60:
                    return None
                return self._deliver(ctrl, obs, steps)
        return None

    def _candidates(self, items):
        """Try ordinary grasps, then an exposed crown or a side pinch before disturbing the heap."""
        start = self.trials
        budget = 75 if self.settle else 48
        machine = self.env.cfg.machine
        discharge = machine.discharge_steps * machine.index_period_s
        remaining = PROTOCOL["session_s"] - self.env.process.time - discharge
        # A transfer takes about 9 s. When slack is short, try more grasps
        # before spending another 3–5 s repositioning a head in the tray.
        if remaining < 9 * len(items) + 5:
            budget = 110
        for profile in _profiles():
            if self.trials - start >= budget and self.retreat and self.retries < self.max_repositions:
                break
            for item in items:
                yield item, profile, False

        g = self.env.cfg.geom
        lip = g.tray_floor + g.tray_lip_h
        for i in items:
            # A shallow approach clears the lip when the aim point is above it.
            # Let the piece settle through the full lift before judging its axis.
            if self.start.local[i, 2] - 0.008 > lip and _quat_z_axis(self.start.quat[i])[2] > math.cos(math.pi / 4):
                for yaw in (0.15, -0.15):
                    yield i, (22, yaw, False, 0.008, 0.002, 0.005), True

        # With no neighbours and little time, search more widely around the stem.
        if len(items) == 1 and remaining < 12.0:
            for pitch in (30, 35, 25, 20, 40):
                for yaw in (0, -0.18, 0.18, -0.35, 0.35, -0.52, 0.52):
                    yield items[0], (pitch, yaw, False, 0.010, -0.002, 0.006), False

    def _plan(self, obs):
        snap = self.start = self.env.process.snapshot()
        self.best_gain = -1.0
        self.retreat = None

        def priority(i):
            x, y, z = snap.head[i]
            if self.highest_first:
                return -z, x
            return x - 1.8 * z + 0.08 * ((y < 0) != self.preferred)

        items = sorted(map(int, np.flatnonzero(snap.in_pile)), key=priority)
        if not items:
            return
        demo = getattr(self, "demo", None)
        if demo is not None:
            self.entry = _Approach(
                speed_scale=demo.rng.uniform(0.90, 1.05),
                mouth_x=demo.rng.uniform(0.494, 0.506),
                arc_height=demo.rng.uniform(0.002, 0.006),
                pause=demo.pause_steps(),
                mistake=demo.mistake(),
            )
        sampled = set()
        for item, profile, full_lift in self._candidates(items):
            side = int(snap.head[item, 1] < 0)
            steps = None
            # Vary the first proposed grasp per head, then retain the calibrated
            # fallback search if the preview rejects it.
            if self.grasp_variant is not None and item not in sampled:
                sampled.add(item)
                steps = self._try(obs, item, side, self.grasp_variant(profile))
            if not steps:
                steps = self._try(obs, item, side, profile)
            if steps:
                # If a shallow full lift rescued a grasp, allow the remaining heads
                # to settle in the jaws too. Reserve more travel time to the hole.
                self.settle |= full_lift
                self.queue = deque(steps)
                self.preferred = 1 - side
                self.moves[side] += 1
                return

        if self.retreat and self.retries < self.max_repositions:
            self.retries += 1
            self.queue = deque(self.retreat)

    def act(self, obs):
        if self.reactive:
            action = self.reactive.act(obs)
            self.state = self.reactive.state
            return action
        if not self.queue and not self.done:
            self._plan(obs)
            self.done = not self.queue
            if self.queue and self.entry:
                self.demo.note("strategy", name="highest_first" if self.highest_first else "alternate_sides")
        if self.done:
            self.state = "hold"
            return None
        action, self.state, self.annotation = self.queue.popleft()
        note = self.annotation.pop("demo_note", None)
        if note:
            kind, fields = note
            self.demo.note(kind, **fields)
        return action

    def annotate(self):
        return self.reactive.annotate() if self.reactive else self.annotation

    def stats(self):
        if self.reactive:
            return {"mode": "reactive", **self.reactive.stats()}
        return {
            "mode": "lookahead",
            "predictor": self.env.backend_name,
            "trials": self.trials,
            "planned_transfers": self.moves,
            "repositions": self.retries,
        }


def make_expert() -> BatchExpert:
    return BatchExpert()
