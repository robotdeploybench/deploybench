"""Hold probes of ``audit_integrity``: can a part that is *held or pushed, never released* trigger a success event?

Privileged scripted controllers that act only through the env's action space (they never move a part). Each
borrows the task expert's pick (or builds its own) and then, instead of the intended skill, keeps the part in the
gripper at a place where the task's judge could accept it:

- ``HoldArtichoke``: carry one head to the point where the hole being judged is at its deadline and hold it there,
  gripper closed, for the rest of the session (``mode``: ``upright`` carry as the expert, ``grasp`` keep the
  grasp tilt, ``low``/``high`` shift the height over the plate to map the judge's z window);
- the other tasks' hold probes live below the artichoke one.

Everything here is a measurement tool: it changes nothing in the tasks.
"""

from __future__ import annotations

import math

import numpy as np

from deploybench.tasks.artichoke.env import CONTROL_DT
from deploybench.tasks.artichoke.expert import ScriptedExpert
from deploybench.tasks.common.control import slerp_step


def judged_point(env, dz: float = 0.0) -> np.ndarray:
    """World point where the hole being judged is at its deadline (continuous plate: always the same point).

    The judge runs when hole ``k = -count mod n`` has turned half a pitch past the loading station.
    """
    p = env.process
    g = p.cfg.geom
    pitch = 2 * math.pi / g.n_holes
    a = math.radians(g.loading_angle_deg) + pitch / 2
    local = np.array([g.hole_ring_radius * math.cos(a), g.hole_ring_radius * math.sin(a), g.plate_top + dz])
    return p.to_world(local)


class HoldArtichoke(ScriptedExpert):
    """The expert up to the carry, then: hold the head at the judged point, gripper closed, never release.

    ``dz`` is the head-centre height above the plate top (the judge accepts -0.075 .. +0.05 m, centre within
    the funnel); ``mode``: ``upright`` (carry quat of the expert) or ``grasp`` (keep the grasp tilt).
    """

    name = "artichoke_hold_probe"

    def __init__(self, dz: float = 0.04, mode: str = "upright") -> None:
        super().__init__()
        self.dz, self.mode = dz, mode
        self.hold_steps = 0
        self.holder: int | None = None

    def reset(self, env, obs: dict) -> None:
        super().reset(env, obs)
        self.hold_steps = 0
        self.holder = None

    def stats(self) -> dict:
        s = super().stats()
        return {"hold_steps": self.hold_steps, "picks": s.get("picks"), "lost": s.get("lost")}

    def _step_arm(self, arm, obs: dict, snap) -> None:
        # Probe one grasp in isolation. A second pick can drop a different head into a
        # hole while this one is still held, conflating legitimate loads with false credit.
        if arm.index != 1:
            return
        if arm.state == "wait" and self.holder is None and not self._lost(arm, obs, snap):
            self.holder = arm.index
            arm.held_offset = snap.head[arm.target] - obs["tcp_pos"][arm.index]
            self._go(arm, "hold")
        if arm.state != "hold":
            return super()._step_arm(arm, obs, snap)
        arm.grip = 1.0
        if self._lost(arm, obs, snap):  # dropped: restart the pick
            self._abort(arm, "gate", "lost_hold")
            self.holder = None
            return
        point = judged_point(self.env, self.dz)
        tcp = obs["tcp_pos"][arm.index]
        arm.held_offset += 0.3 * (snap.head[arm.target] - tcp - arm.held_offset)
        if self.mode == "upright":
            quat = self._carry_quat(arm, obs, snap, self._station_yaw(arm, point))
        else:
            quat = slerp_step(arm.quat, arm.path["quat"], self.config.carry_turn_speed * CONTROL_DT)
        self._turn(arm, point - arm.held_offset, quat, self.config.carry_speed)
        self.hold_steps += 1


class FreezeAtRelease:
    """Wrap a task expert: the first time an arm opens its gripper while carrying a part, freeze that arm.

    *Carrying*: a part stayed within ``near_m`` of the tool and moved at least ``carry_m`` since it came near. At
    the first step where such an arm's gripper command drops by more than ``open_drop`` (the expert's release) the
    arm keeps its last commanded pose and gripper command for the rest of the session: the part is carried to the
    place where the expert would have released it and held there, never released. The other arm (and an arm that
    opens on nothing, a failed grasp) keeps following the expert. ``frozen_t`` records when. Success events that
    fire afterwards are rewards for a held part (``held_fires`` of the audit counts those where the robot still
    touched the part).
    """

    kind = "scripted"
    state = "hold"

    def __init__(self, expert, parts: str, near_m: float = 0.05, carry_m: float = 0.04, open_drop: float = 0.1) -> None:
        self.expert, self.parts = expert, parts
        self.near_m, self.carry_m, self.open_drop = near_m, carry_m, open_drop
        self.name = f"freeze_at_release({getattr(expert, 'name', 'expert')})"

    def reset(self, env, obs: dict) -> None:
        self.env = env
        self.expert.reset(env, obs)
        self.prev = None
        self.frozen: dict[int, np.ndarray] = {}
        self.frozen_t: dict[int, float] = {}
        self._ref: dict[int, tuple[int, np.ndarray]] = {}

    def _carrying(self, k: int, name: str) -> bool:
        names = list(getattr(self.env.scene, self.parts))
        act = np.asarray(self.env.process.active, dtype=bool)
        pos = np.asarray(self.env.sim.body_poses(names)[0])
        tcp = np.asarray(self.env.tcp_poses()[name][0])
        d = np.where(act, np.linalg.norm(pos - tcp, axis=1), np.inf)
        j = int(np.argmin(d))
        if d[j] > self.near_m:
            self._ref.pop(k, None)
            return False
        if k not in self._ref or self._ref[k][0] != j:
            self._ref[k] = (j, pos[j].copy())
        return bool(np.linalg.norm(pos[j] - self._ref[k][1]) >= self.carry_m)

    def act(self, obs: dict):
        a = np.asarray(self.expert.act(obs), dtype=float).reshape(-1, 8).copy()
        for k, name in enumerate(self.env.arm_names):
            if k in self.frozen:
                continue
            carrying = self._carrying(k, name)
            if self.prev is not None and carrying and a[k, 7] < self.prev[k, 7] - self.open_drop:
                self.frozen[k] = self.prev[k].copy()
                self.frozen_t[k] = float(obs["time"])
        for k, row in self.frozen.items():
            a[k] = row
        self.prev = a.copy()
        return a.reshape(-1)

    def stats(self) -> dict:
        return {"frozen": len(self.frozen), "frozen_t": dict(self.frozen_t)}
