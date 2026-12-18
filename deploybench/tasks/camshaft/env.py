"""``CamshaftTending-v0`` environment: a camshaft line, a Menagerie robot and IK on a simulation backend.

The API follows Gymnasium (``reset(seed) -> obs, info``; ``step(action) -> obs, reward,
terminated, truncated, info``) without depending on it.

- **Task:** take camshafts out of the two racks (where they stand on end) and lay them across the
  pockets of the moving slat conveyor, collar end towards the robot.
- **Control:** 20 Hz (``CONTROL_DT``). Each step converts the action's tool-pose targets to joint
  targets with the robot's IK (mink, joint-speed limited), commands the grippers, then advances
  ``CONTROL_DT / dt`` physics steps of the line. The conveyor never waits: its slats move on their
  own schedule whatever the robot does.
- **Action:** a flat array, per arm in card order: target TCP position (3, world frame, m),
  orientation (4, wxyz quaternion, world frame) and gripper command (1, -1 = open, +1 = closed).
  ``None`` holds the current pose. Use :meth:`CamshaftTendingEnv.tcp_poses` to start from the
  current pose.
- **Observation:** a dict of arrays; ``part_*`` rows follow the part pool (``part_active`` marks
  the ones in play), ``carrier_xy`` is the world position of each slat, ``slat_parts`` the part lying
  on each slat (-1 none) and ``rack_stock`` the part standing in each rack socket (-1 empty).
- **Reward:** the number of slats judged ``loaded`` at the judging line during the step (a camshaft
  seated in the slat's pockets). It includes the warm-up. The benchmark summary filters the
  event log to the scored window.
- **Termination:** none. A session has no horizon and no implicit reset (``terminated`` and
  ``truncated`` stay False); the caller decides how long it lasts. Benchmark metrics come from the
  event log (``info["events"]``, see ``docs/evaluation.md#run-files``) and ``metrics.summarize``.
- **Latency:** ``paused_world``: the world waits while the controller computes.
- **Arm servo model:** as in ``deploybench.tasks.common.env``: position servos with gravity
  compensation, IK integrating from the last commanded joint targets.
"""

from __future__ import annotations

import numpy as np

from deploybench.embodiments import get
from deploybench.embodiments.catalog import KUKA_PAIR
from deploybench.tasks.camshaft import TASK_ID
from deploybench.tasks.camshaft.config import CamshaftTaskConfig
from deploybench.tasks.camshaft.dynamics import TendingProcess
from deploybench.tasks.camshaft.envspec import ENV_SPEC
from deploybench.tasks.camshaft.scene import build_scene, facing_robot, rest_pose
from deploybench.tasks.common.assets.appearance import Appearance
from deploybench.tasks.common.env import TaskEnv
from deploybench.tasks.common.process import CHECK_DT as CONTROL_DT

REFERENCE_ROBOT = "i2rt_yam_bimanual"  # two i2rt YAM arms on the robot station


class CamshaftTendingEnv(TaskEnv):
    """One conveyor, two supply racks, one robot (selectable embodiment), on the selected backend."""

    reward_spec = ENV_SPEC.reward

    def __init__(
        self,
        robot: str | None = None,
        task_cfg: CamshaftTaskConfig | None = None,
        backend: str = "mujoco",
        render_size: tuple[int, int] = (640, 480),
        appearance: Appearance | None = None,
        control_mode: str = "eef_abs_pose",
        control_dt: float = CONTROL_DT,
    ) -> None:
        super().__init__(TASK_ID, task_cfg or CamshaftTaskConfig(), backend, render_size)
        self.embodiment = facing_robot(get(robot or REFERENCE_ROBOT), self.cfg)
        emb = self.embodiment
        model, self.scene = build_scene(self.cfg, robot=emb, robot_rest=rest_pose(emb))
        self._start_sim(
            model,
            TendingProcess,
            appearance=appearance,
            journal_support=self._journal_support if self.cfg.require_end_journals else None,
        )
        self._init_robot(control_dt, control_mode)

    def _journal_support(self, part: int, carrier: int) -> bool:
        """At the crossing, the same carrier must contact both end journals."""
        m, d = self.sim.model, self.sim.data
        name = self.scene.bindings.parts[part]
        ends = {m.geom(f"{name}/journal{i}").id for i in (0, 4)}
        body = m.body(self.scene.bindings.carrier_bodies[carrier]).id
        if self.backend_name == "steel":
            # Speculative pairs across a small gap do not prove load-bearing support.
            pairs = ((a, b) for a, b, _, force in self.sim.geom_contact_metrics() if force > 0)
        else:
            pairs = (contact.geom for contact in d.contact if not contact.exclude)
        for a, b in pairs:
            if m.geom_bodyid[a] == body:
                ends.discard(b)
            elif m.geom_bodyid[b] == body:
                ends.discard(a)
        return not ends

    # ----------------------------------------------------------------- Gymnasium-style API

    def _reset_robot_commands(self) -> None:
        super()._reset_robot_commands()
        if self.embodiment.id == KUKA_PAIR.id:
            self._filtered = self._q_cmd.copy()
            self._servo_target = self._q_cmd.copy()

    def _advance(self, action: np.ndarray | None) -> list[dict]:
        # Ramp 20 Hz IK targets at the iiwa servo rate. Two cascaded low-pass
        # filters smooth changes in commanded velocity during loaded turns.
        interpolate = self.embodiment.id == KUKA_PAIR.id
        start = self._q_cmd.copy() if interpolate else None
        self._apply_action(action)
        steps = self._control_steps()
        for index in range(steps):
            if interpolate:
                goal = start + (self._q_cmd - start) * ((index + 1) / steps)
                self._filtered += 0.24 * (goal - self._filtered)
                self._servo_target += 0.24 * (self._filtered - self._servo_target)
                self.sim.set_robot_joint_targets(self.robot_joints, self._servo_target)
            self.process.physics_step()
        events = list(self._events)
        self._events.clear()
        return events

    def _obs(self) -> dict:
        p = self.process
        snap = p.snapshot()
        return {
            **self._robot_obs(),
            "carrier_xy": p.carrier_xy(),
            "time_to_next_judgement": p.time_to_next_judgement,
            "slat_parts": p.slat_parts(snap),
            "rack_stock": p.rack_stock,
            "part_pos": snap.pos.copy(),
            "part_quat": snap.quat.copy(),
            "part_active": p.active.copy(),
        }


def make_env(robot: str | None = None, task_cfg: CamshaftTaskConfig | None = None, **kwargs) -> CamshaftTendingEnv:
    """Registry entry point of ``CamshaftTending-v0``."""
    return CamshaftTendingEnv(robot=robot, task_cfg=task_cfg, **kwargs)
