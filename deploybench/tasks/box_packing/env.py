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

from deploybench.embodiments import get
from deploybench.tasks.box_packing import TASK_ID
from deploybench.tasks.box_packing.config import BoxPackingTaskConfig
from deploybench.tasks.box_packing.dynamics import PackingProcess
from deploybench.tasks.box_packing.envspec import ENV_SPEC
from deploybench.tasks.box_packing.scene import (
    build_scene,
    rest_pose,
)
from deploybench.tasks.common.assets.appearance import Appearance
from deploybench.tasks.common.env import TaskEnv
from deploybench.tasks.common.process import CHECK_DT as CONTROL_DT

REFERENCE_ROBOT = "i2rt_yam_bimanual"  # two i2rt YAM arms on the robot station


class BoxPackingEnv(TaskEnv):
    """One packing station, one robot (selectable embodiment), on the selected backend."""

    reward_spec = ENV_SPEC.reward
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
        super().__init__(TASK_ID, task_cfg or BoxPackingTaskConfig(), backend, render_size)
        self.embodiment = get(robot or REFERENCE_ROBOT)
        emb = self.embodiment
        model, self.scene = build_scene(self.cfg, robot=emb, robot_rest=rest_pose(emb))
        self._start_sim(model, PackingProcess, appearance=appearance)
        self._init_robot(control_dt, control_mode)

    # ----------------------------------------------------------------- Gymnasium-style API

    def _obs(self) -> dict:
        p = self.process
        pos, quat = self.sim.body_poses(self.scene.boxes)
        return {
            **self._robot_obs(),
            "carton_present": p.carton_present,
            "carton_count": p.carton_count,
            "box_pos": pos,
            "box_quat": quat,
            "box_active": p.active.copy(),
        }


def make_env(robot: str | None = None, task_cfg: BoxPackingTaskConfig | None = None, **kwargs) -> BoxPackingEnv:
    """Registry entry point of ``BoxPacking-v0``."""
    return BoxPackingEnv(robot=robot, task_cfg=task_cfg, **kwargs)
