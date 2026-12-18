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

from deploybench.embodiments import get
from deploybench.tasks.common.assets.appearance import Appearance
from deploybench.tasks.common.env import TaskEnv
from deploybench.tasks.common.process import CHECK_DT as CONTROL_DT
from deploybench.tasks.screw_sorting import TASK_ID
from deploybench.tasks.screw_sorting.config import ScrewSortingConfig
from deploybench.tasks.screw_sorting.dynamics import SortingProcess
from deploybench.tasks.screw_sorting.envspec import ENV_SPEC
from deploybench.tasks.screw_sorting.scene import (
    build_scene,
    rest_pose,
)

REFERENCE_ROBOT = "i2rt_yam_bimanual"  # two i2rt YAM arms on the robot station


class ScrewSortingEnv(TaskEnv):
    """One sorting station, one YAM pair, on the selected backend."""

    reward_spec = ENV_SPEC.reward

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
        super().__init__(TASK_ID, task_cfg or ScrewSortingConfig(), backend, render_size)
        if robot not in (None, REFERENCE_ROBOT):
            raise ValueError(f"{TASK_ID} supports only {REFERENCE_ROBOT}, got {robot!r}")
        self.embodiment = get(REFERENCE_ROBOT)
        emb = self.embodiment
        model, self.scene = build_scene(self.cfg, robot=emb, robot_rest=rest_pose(emb))
        if backend == "steel":
            # Resolve the 3 mm shank at 400 Hz without changing the 20 Hz
            # controller, settling duration or the judge's clock.
            model.opt.timestep *= 0.5
        self._start_sim(model, SortingProcess, appearance=appearance)
        self._init_robot(control_dt, control_mode)

    # ----------------------------------------------------------------- Gymnasium-style API

    def _obs(self) -> dict:
        p = self.process
        snap = p.snapshot()
        return {
            **self._robot_obs(),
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
