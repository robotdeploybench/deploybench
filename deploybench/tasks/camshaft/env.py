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
  event log (``info["events"]``, see ``docs/guide/development.md``) and ``metrics.summarize``.
- **Latency:** ``paused_world``: the world waits while the controller computes.
- **Arm servo model:** as in ``deploybench.tasks._robot_env``: position servos with gravity
  compensation, IK integrating from the last commanded joint targets.
"""

from __future__ import annotations

import numpy as np

from deploybench.appearance import Appearance
from deploybench.embodiments import get
from deploybench.embodiments.catalog import KUKA_PAIR
from deploybench.sim import BACKENDS, make_backend
from deploybench.tasks._robot_env import RobotControlMixin
from deploybench.tasks.camshaft import TASK_ID
from deploybench.tasks.camshaft.config import CamshaftTaskConfig
from deploybench.tasks.camshaft.process import TendingProcess
from deploybench.tasks.camshaft.scene import build_scene, facing_robot, rest_pose, robot_contacts, set_robot_rest

CONTROL_DT = 0.05  # s (20 Hz), the process's check cadence
REFERENCE_ROBOT = "i2rt_yam_bimanual"  # two i2rt YAM arms on the robot station


class CamshaftTendingEnv(RobotControlMixin):
    """One conveyor, two supply racks, one robot (selectable embodiment), on the selected backend."""

    metadata = {"render_modes": ["rgb_array"], "control_hz": round(1 / CONTROL_DT)}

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
        if backend not in BACKENDS:
            raise NotImplementedError(f"backend {backend!r} is not available yet (available: {', '.join(BACKENDS)})")
        self.task_id = TASK_ID
        self.cfg = task_cfg or CamshaftTaskConfig()
        self.embodiment = facing_robot(get(robot or REFERENCE_ROBOT), self.cfg)
        self.backend_name = backend
        self.render_size = render_size
        emb = self.embodiment
        model, self.scene = build_scene(self.cfg, robot=emb, robot_rest=rest_pose(emb))
        self.appearance = appearance or Appearance()
        if appearance is not None:
            appearance.apply(model)
        self.sim = make_backend(backend, model, take_ownership=True)
        self._events: list[dict] = []
        self.process = TendingProcess(
            self.cfg,
            self.sim,
            self.scene.bindings,
            self._events.append,
            check_dt=CONTROL_DT,
            journal_support=self._journal_support if self.cfg.require_end_journals else None,
        )
        self._init_robot(control_dt, control_mode)
        self._seed: int | None = None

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

    def reset(self, seed: int | None = None, options: dict | None = None) -> tuple[dict, dict]:
        """Robot to its rest pose, both racks stocked and settled, all slats empty, clock at 0."""
        self._seed = 0 if seed is None else int(seed)
        self._events.clear()
        self.sim.reset()
        set_robot_rest(self.sim, self.scene)
        self._reset_robot_commands()
        self.process.reset(np.random.default_rng(self._seed))
        info = {
            "seed": self._seed,
            "events": list(self._events),
            "robot_contacts": robot_contacts(self.sim, self.scene),
        }
        self._events.clear()
        if self.embodiment.id == KUKA_PAIR.id:
            self._filtered = self._q_cmd.copy()
            self._servo_target = self._q_cmd.copy()
        return self._obs(), info

    def step(self, action: np.ndarray | None) -> tuple[dict, float, bool, bool, dict]:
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
        reward = float(sum(1 for e in events if e["type"] == "slot" and e["result"] == "loaded"))
        return self._obs(), reward, False, False, {"events": events}

    def render(self, camera: str | None = None, width: int | None = None, height: int | None = None) -> np.ndarray:
        w, h = width or self.render_size[0], height or self.render_size[1]
        return self.sim.render(camera or self.scene.cameras[0], w, h)

    def close(self) -> None:
        self.sim.close()

    def _obs(self) -> dict:
        p = self.process
        snap = p.snapshot()
        tcp = self.tcp_poses()
        return {
            "time": p.time,
            "robot_qpos": self.sim.robot_joint_positions(self.robot_joints),
            "robot_qpos_cmd": self._q_cmd.copy(),
            "tcp_pos": np.stack([v[0] for v in tcp.values()]),
            "tcp_quat": np.stack([v[1] for v in tcp.values()]),
            "gripper_cmd": self._gripper_cmd.copy(),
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
