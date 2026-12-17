"""``BoxPacking-v0`` environment: the packing station, a Menagerie robot and IK on a simulation backend.

The API follows Gymnasium (``reset(seed) -> obs, info``; ``step(action) -> obs, reward,
terminated, truncated, info``) without depending on it, exactly like ``ArtichokeLoadingEnv``.

- **Control:** 20 Hz (``CONTROL_DT``). Each step converts the action's tool-pose targets to joint
  targets with the robot's IK (mink, joint-speed limited), commands the grippers, then advances
  ``CONTROL_DT / dt`` physics steps. The station is pull-driven: nothing happens unless the robot moves a box.
- **Action:** a flat array, per arm in card order: target TCP position (3, world frame, m),
  orientation (4, wxyz quaternion, world frame) and gripper command (1, -1 = open, +1 = closed).
  ``None`` holds the current pose. Use :meth:`BoxPackingEnv.hold_action` to start from the current pose.
- **Observation:** a dict of arrays, see :meth:`BoxPackingEnv._obs`: robot proprioception, the TCP poses,
  the pose of every box of the pool (``box_active`` marks the ones in play), whether the carton is present and
  how many boxes are packed. There is no declared space object (as in the artichoke env).
- **Reward:** the number of boxes newly packed during the step minus the number unpacked: ``packed`` minus
  ``unpacked`` events, no shaping. Benchmark metrics come from the event log (``info["events"]``) and
  ``metrics.summarize``, never from the reward.
- **Termination:** ``terminated`` becomes True ``finish_s`` after the carton holds all the boxes of the batch;
  ``truncated`` stays False and there is no implicit reset.
- **Determinism:** the seed fixes the initial scatter of the supply blocks and which pool boxes are used;
  the same seed and actions give the same events and poses on the same CPU.
- **Latency:** ``paused_world``: the world waits while the controller computes.
"""

from __future__ import annotations

import numpy as np

from deploybench.appearance import Appearance
from deploybench.embodiments import get
from deploybench.sim import BACKENDS, make_backend
from deploybench.tasks._robot_env import RobotControlMixin
from deploybench.tasks.box_packing import TASK_ID
from deploybench.tasks.box_packing.config import BoxPackingTaskConfig
from deploybench.tasks.box_packing.process import PackingProcess
from deploybench.tasks.box_packing.scene import (
    build_scene,
    rest_pose,
    robot_contacts,
    set_robot_rest,
)

CONTROL_DT = 0.05  # s (20 Hz), the process's check cadence
REFERENCE_ROBOT = "i2rt_yam_bimanual"  # two i2rt YAM arms on the robot station


class BoxPackingEnv(RobotControlMixin):
    """One packing station, one robot (selectable embodiment), on the selected backend."""

    metadata = {"render_modes": ["rgb_array"], "control_hz": round(1 / CONTROL_DT)}
    stop_on_terminated = True  # sessions and the viewer end with the task

    def __init__(
        self,
        robot: str | None = None,
        task_cfg: BoxPackingTaskConfig | None = None,
        backend: str = "mujoco",
        render_size: tuple[int, int] = (640, 480),
        appearance: Appearance | None = None,
        control_mode: str = "eef_abs_pose",
        control_dt: float = CONTROL_DT,
    ) -> None:
        if backend not in BACKENDS:
            raise NotImplementedError(f"backend {backend!r} is not available yet (available: {', '.join(BACKENDS)})")
        self.task_id = TASK_ID
        self.cfg = task_cfg or BoxPackingTaskConfig()
        self.embodiment = get(robot or REFERENCE_ROBOT)
        self.backend_name = backend
        self.render_size = render_size
        emb = self.embodiment
        model, self.scene = build_scene(self.cfg, robot=emb, robot_rest=rest_pose(emb))
        self.appearance = appearance or Appearance()
        if appearance is not None:
            appearance.apply(model)
        self.sim = make_backend(backend, model, take_ownership=True)
        self._events: list[dict] = []
        self.process = PackingProcess(self.cfg, self.sim, self.scene.bindings, self._events.append, check_dt=CONTROL_DT)
        self._init_robot(control_dt, control_mode)
        self._seed: int | None = None

    # ----------------------------------------------------------------- Gymnasium-style API

    def reset(self, seed: int | None = None, options: dict | None = None) -> tuple[dict, dict]:
        """Robot to its rest pose, both supplies full (the whole batch), an empty carton, clock at 0."""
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
        reward = float(
            sum(1 for e in events if e.get("type") == "packed") - sum(1 for e in events if e.get("type") == "unpacked")
        )
        return self._obs(), reward, self.process.done, False, {"events": events}

    def render(self, camera: str | None = None, width: int | None = None, height: int | None = None) -> np.ndarray:
        w, h = width or self.render_size[0], height or self.render_size[1]
        return self.sim.render(camera or self.scene.cameras[0], w, h)

    def close(self) -> None:
        self.sim.close()

    def _obs(self) -> dict:
        p = self.process
        pos, quat = self.sim.body_poses(self.scene.boxes)
        tcp = self.tcp_poses()
        return {
            "time": p.time,
            "robot_qpos": self.sim.robot_joint_positions(self.robot_joints),
            "robot_qpos_cmd": self._q_cmd.copy(),
            "tcp_pos": np.stack([v[0] for v in tcp.values()]),
            "tcp_quat": np.stack([v[1] for v in tcp.values()]),
            "gripper_cmd": self._gripper_cmd.copy(),
            "carton_present": p.carton_present,
            "carton_count": p.carton_count,
            "box_pos": pos,
            "box_quat": quat,
            "box_active": p.active.copy(),
        }


def make_env(robot: str | None = None, task_cfg: BoxPackingTaskConfig | None = None, **kwargs) -> BoxPackingEnv:
    """Registry entry point of ``BoxPacking-v0``."""
    return BoxPackingEnv(robot=robot, task_cfg=task_cfg, **kwargs)
