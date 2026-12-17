"""``BoxFolding-v0`` environment: the bench, a Menagerie robot and IK on a simulation backend.

The API follows Gymnasium (``reset(seed) -> obs, info``; ``step(action) -> obs, reward, terminated, truncated,
info``) without depending on it; ``deploybench.gym`` is the optional adapter with declared spaces. The layout of the
observation, the action, the reward and the termination is declared in ``envspec.py`` and shown on the task page.

- **Control:** 20 Hz (``CONTROL_DT``). Each step converts the action's tool-pose targets to joint targets with the
  robot's IK (mink, joint-speed limited), commands the grippers, then advances ``CONTROL_DT / dt`` physics steps. The
  station is pull-driven: nothing happens unless the robot moves the box.
- **Action:** a flat array, per arm in card order (``aloha_bimanual``: left at x = -0.469 first, then right): target
  TCP position (3, world frame, m), orientation (4, wxyz quaternion, world frame) and gripper command (1, -1 = open,
  +1 = closed). ``None`` holds the current pose.
- **Reward:** new folds minus folds disturbed before removal (``envspec.ENV_SPEC.reward``). Benchmark metrics come from the
  event log (``info["events"]``) and ``metrics.summarize``, never from the reward.
- **Termination:** a session has no horizon and no implicit reset (``terminated`` and ``truncated`` stay False).
- **Latency:** ``paused_world``: the world waits while the controller computes.
"""

from __future__ import annotations

import numpy as np

from deploybench.appearance import Appearance
from deploybench.embodiments import get
from deploybench.models.scenes.box_folding_workcell import folding_mount
from deploybench.sim import BACKENDS, make_backend
from deploybench.tasks._robot_env import RobotControlMixin
from deploybench.tasks.box_folding import TASK_ID
from deploybench.tasks.box_folding.config import BoxFoldingConfig
from deploybench.tasks.box_folding.envspec import ENV_SPEC
from deploybench.tasks.box_folding.process import BoxFoldingProcess
from deploybench.tasks.box_folding.scene import (
    build_scene,
    rest_pose,
    robot_contacts,
    set_robot_rest,
)

CONTROL_DT = 0.05  # s (20 Hz), the process's check cadence
REFERENCE_ROBOT = "aloha_bimanual"  # two ViperX 300 6DOF arms on the bench, as in the video


class BoxFoldingEnv(RobotControlMixin):
    """One station, one robot (selectable embodiment), on the selected backend."""

    metadata = {"render_modes": ["rgb_array"], "control_hz": round(1 / CONTROL_DT)}

    def __init__(
        self,
        robot: str | None = None,
        task_cfg: BoxFoldingConfig | None = None,
        backend: str = "mujoco",
        render_size: tuple[int, int] = (640, 480),
        appearance: Appearance | None = None,
        control_mode: str = "eef_abs_pose",
        control_dt: float = CONTROL_DT,
    ) -> None:
        if backend not in BACKENDS:
            raise NotImplementedError(f"backend {backend!r} is not available yet (available: {', '.join(BACKENDS)})")
        self.task_id = TASK_ID
        self.cfg = task_cfg or BoxFoldingConfig()
        self.embodiment = folding_mount(get(robot or REFERENCE_ROBOT), jig=self.cfg.jig.enabled)
        self.backend_name = backend
        self.render_size = render_size
        emb = self.embodiment
        model, self.scene = build_scene(self.cfg, robot=emb, robot_rest=rest_pose(emb))
        self.appearance = appearance or Appearance()
        if appearance is not None:
            appearance.apply(model)
        self.sim = make_backend(backend, model, take_ownership=True)
        self._events: list[dict] = []
        self.process = BoxFoldingProcess(
            self.cfg, self.sim, self.scene.bindings, self._events.append, check_dt=CONTROL_DT
        )
        self._init_robot(control_dt, control_mode)
        self._seed: int | None = None

    # ----------------------------------------------------------------- Gymnasium-style API

    def reset(self, seed: int | None = None, options: dict | None = None) -> tuple[dict, dict]:
        """Robot to its rest pose, one flat blank on the bench (seeded jitter), clock at 0."""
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
        return self._obs(), float(ENV_SPEC.reward.of(events)), False, False, {"events": events}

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
            "blank_xy": self.scene.blank_pos[:2].copy(),
            "box_present": snap.active,
            "box_pos": snap.pos,
            "box_quat": snap.quat,
            "panel_pos": snap.panel_pos,
            "panel_quat": snap.panel_quat,
            "crease_angle": snap.angles,
            "crease_locked": snap.locked,
            "box_progress": snap.progress,
        }


def make_env(robot: str | None = None, task_cfg: BoxFoldingConfig | None = None, **kwargs) -> BoxFoldingEnv:
    """Registry entry point of ``BoxFolding-v0``."""
    return BoxFoldingEnv(robot=robot, task_cfg=task_cfg, **kwargs)
