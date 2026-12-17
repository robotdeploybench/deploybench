"""``ScrewSorting-v0`` environment: the sorting process, a Menagerie robot and IK on a simulation backend.

The API follows Gymnasium (``reset(seed) -> obs, info``; ``step(action) -> obs, reward,
terminated, truncated, info``) without depending on it, exactly as ``ArtichokeLoading-v0``.

- **Control:** 20 Hz (``CONTROL_DT``). Each step converts the action's tool-pose targets to joint
  targets with the robot's IK (mink, joint-speed limited), commands the grippers, then advances
  ``CONTROL_DT / dt`` physics steps of the sorting process.
- **Action:** a flat array, per arm in card order: target TCP position (3, world frame, m),
  orientation (4, wxyz quaternion, world frame) and gripper command (1, -1 = open, +1 = closed;
  values in between set the opening). ``None`` holds the current pose. Use
  :meth:`ScrewSortingEnv.tcp_poses` to start from the current pose.
- **Observation:** a dict. Proprioception: ``time``, ``robot_qpos``, ``robot_qpos_cmd``,
  ``tcp_pos``, ``tcp_quat``, ``gripper_cmd``. Privileged simulator state (not a policy input unless
  an evaluation track allows it): ``screw_pos``, ``screw_quat``, ``screw_kind``, ``screw_active``,
  ``screw_region`` (0 box, 1 compartment, 2 bench, 3 air, 4 fallen, -1 parked), ``compartment_xy``,
  ``compartment_kind`` and ``box_xy``. Camera images come from :meth:`ScrewSortingEnv.render`.
- **Reward:** the number of parts judged correctly sorted during the step, minus one for each correct
  part removed from its compartment again (events only, no shaping;
  the benchmark metrics come from the event log, ``info["events"]``, and ``metrics.summarize``).
- **Termination:** ``terminated`` becomes True once every part of the batch is judged or dropped;
  there is no implicit reset and no truncation here: the caller decides the time limit (the frozen
  protocol: 180 s of machine time).
- **Determinism:** all randomness comes from ``reset(seed)``; the same seed and actions give the same
  events (tested).
- **Latency:** ``paused_world``: the world waits while the controller computes.
"""

from __future__ import annotations

import numpy as np

from deploybench.appearance import Appearance
from deploybench.embodiments import get
from deploybench.sim import BACKENDS, make_backend
from deploybench.tasks._robot_env import RobotControlMixin
from deploybench.tasks.screw_sorting import TASK_ID
from deploybench.tasks.screw_sorting.config import ScrewSortingConfig
from deploybench.tasks.screw_sorting.envspec import ENV_SPEC
from deploybench.tasks.screw_sorting.process import SortingProcess
from deploybench.tasks.screw_sorting.scene import (
    build_scene,
    rest_pose,
    robot_contacts,
    set_robot_rest,
)

CONTROL_DT = 0.05  # s (20 Hz), the process's check cadence
REFERENCE_ROBOT = "i2rt_yam_bimanual"  # two i2rt YAM arms on the robot station


class ScrewSortingEnv(RobotControlMixin):
    """One sorting station, one YAM pair, on the selected backend."""

    metadata = {"render_modes": ["rgb_array"], "control_hz": round(1 / CONTROL_DT)}

    def __init__(
        self,
        robot: str | None = None,
        task_cfg: ScrewSortingConfig | None = None,
        backend: str = "mujoco",
        render_size: tuple[int, int] = (640, 480),
        appearance: Appearance | None = None,
        control_mode: str = "eef_abs_pose",
        control_dt: float = CONTROL_DT,
    ) -> None:
        if backend not in BACKENDS:
            raise NotImplementedError(f"backend {backend!r} is not available yet (available: {', '.join(BACKENDS)})")
        self.task_id = TASK_ID
        self.cfg = task_cfg or ScrewSortingConfig()
        if robot not in (None, REFERENCE_ROBOT):
            raise ValueError(f"{TASK_ID} supports only {REFERENCE_ROBOT}, got {robot!r}")
        self.embodiment = get(REFERENCE_ROBOT)
        self.backend_name = backend
        self.render_size = render_size
        emb = self.embodiment
        model, self.scene = build_scene(self.cfg, robot=emb, robot_rest=rest_pose(emb))
        if backend == "steel":
            # Resolve the 3 mm shank at 400 Hz without changing the 20 Hz
            # controller, settling duration or the judge's clock.
            model.opt.timestep *= 0.5
        self.appearance = appearance or Appearance()
        if appearance is not None:
            appearance.apply(model)
        self.sim = make_backend(backend, model, take_ownership=True)
        self._events: list[dict] = []
        self.process = SortingProcess(self.cfg, self.sim, self.scene.bindings, self._events.append, check_dt=CONTROL_DT)
        self._init_robot(control_dt, control_mode)
        self._seed: int | None = None

    # ----------------------------------------------------------------- Gymnasium-style API

    def reset(self, seed: int | None = None, options: dict | None = None) -> tuple[dict, dict]:
        """Robot to its rest pose, the batch settled in the box, the bin empty, clock at 0."""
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
        return self._obs(), info

    def step(self, action: np.ndarray | None) -> tuple[dict, float, bool, bool, dict]:
        self._apply_action(action)
        for _ in range(self._control_steps()):
            self.process.physics_step()
        events = list(self._events)
        self._events.clear()
        reward = ENV_SPEC.reward.of(events)
        return self._obs(), reward, self.process.done, False, {"events": events}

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
            "screw_pos": snap.pos,
            "screw_quat": snap.quat,
            "screw_kind": np.asarray(self.scene.bindings.kinds),
            "screw_active": p.active.copy(),
            "screw_region": snap.region,
            "compartment_xy": p.compartment_xy,
            "compartment_kind": p.compartment_kind,
            "box_xy": p.box_xy,
        }


def make_env(robot: str | None = None, task_cfg: ScrewSortingConfig | None = None, **kwargs) -> ScrewSortingEnv:
    """Registry entry point of ``ScrewSorting-v0``."""
    return ScrewSortingEnv(robot=robot, task_cfg=task_cfg, **kwargs)
