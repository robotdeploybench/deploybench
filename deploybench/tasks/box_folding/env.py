"""``BoxFolding-v0`` environment: the bench, a Menagerie robot and IK on a simulation backend.

The API follows Gymnasium (``reset(seed) -> obs, info``; ``step(action) -> obs, reward, terminated, truncated,
info``) without depending on it; ``deploybench.integrations.gymnasium`` is the optional adapter with declared spaces. The layout of the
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

from deploybench.embodiments import get
from deploybench.tasks.box_folding import TASK_ID
from deploybench.tasks.box_folding.assets.workcell import folding_mount
from deploybench.tasks.box_folding.config import BoxFoldingConfig
from deploybench.tasks.box_folding.dynamics import BoxFoldingProcess
from deploybench.tasks.box_folding.envspec import ENV_SPEC
from deploybench.tasks.box_folding.scene import (
    build_scene,
    rest_pose,
)
from deploybench.tasks.common.assets.appearance import Appearance
from deploybench.tasks.common.env import TaskEnv
from deploybench.tasks.common.process import CHECK_DT as CONTROL_DT

REFERENCE_ROBOT = "aloha_bimanual"  # two ViperX 300 6DOF arms on the bench, as in the video


class BoxFoldingEnv(TaskEnv):
    """One station, one robot (selectable embodiment), on the selected backend."""

    reward_spec = ENV_SPEC.reward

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
        super().__init__(TASK_ID, task_cfg or BoxFoldingConfig(), backend, render_size)
        self.embodiment = folding_mount(get(robot or REFERENCE_ROBOT), jig=self.cfg.jig.enabled)
        emb = self.embodiment
        model, self.scene = build_scene(self.cfg, robot=emb, robot_rest=rest_pose(emb))
        self._start_sim(model, BoxFoldingProcess, appearance=appearance)
        self._init_robot(control_dt, control_mode)

    # ----------------------------------------------------------------- Gymnasium-style API

    def _obs(self) -> dict:
        p = self.process
        snap = p.snapshot()
        return {
            **self._robot_obs(),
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
