"""``ArtichokeLoading-v0`` environment: the peeler process, a Menagerie robot and IK on a simulation backend.

The API follows Gymnasium (``reset(seed) -> obs, info``; ``step(action) -> obs, reward,
terminated, truncated, info``) without depending on it.

- **Control:** 20 Hz (``CONTROL_DT``). Each step converts the action's tool-pose targets to joint
  targets with the robot's IK (mink, joint-speed limited), commands the grippers, then advances
  ``CONTROL_DT / dt`` physics steps of the peeler process. The machine never waits: the plate
  indexes on its own schedule whatever the robot does.
- **Action:** a flat array, per arm in card order: target TCP position (3, world frame, m),
  orientation (4, wxyz quaternion, world frame) and gripper command (1, -1 = open, +1 = closed).
  ``None`` holds the current pose. Use :meth:`ArtichokeLoadingEnv.tcp_poses` to start from the
  current pose.
- **Episodes:** a session has no horizon and no implicit reset (``terminated`` and ``truncated``
  stay False); the caller decides how long it lasts. ``reward`` is the number of holes loaded
  during the step, for convenience; benchmark metrics come from the event log
  (``info["events"]``, see ``docs/evaluation.md#run-files``) and ``metrics.summarize``.
- **Latency:** ``paused_world``: the world waits while the controller computes.
- **Arm servo model:** the robot tracks joint positions
  with gravity compensation (set on every robot body when the scene is built), and the IK integrates from
  the last commanded joint targets, so holding a pose does not drift.
"""

from __future__ import annotations

from deploybench.embodiments import get
from deploybench.tasks.artichoke import TASK_ID
from deploybench.tasks.artichoke.config import ArtichokeTaskConfig
from deploybench.tasks.artichoke.dynamics import PeelerProcess
from deploybench.tasks.artichoke.envspec import ENV_SPEC
from deploybench.tasks.artichoke.scene import (
    build_scene,
    rest_pose,
)
from deploybench.tasks.common.env import TaskEnv
from deploybench.tasks.common.process import CHECK_DT as CONTROL_DT

REFERENCE_ROBOT = "i2rt_yam_bimanual"  # two i2rt YAM arms on the robot station


class ArtichokeLoadingEnv(TaskEnv):
    """One peeler, one YAM pair, on the selected backend."""

    reward_spec = ENV_SPEC.reward

    def __init__(
        self,
        robot: str | None = None,
        task_cfg: ArtichokeTaskConfig | None = None,
        backend: str = "mujoco",
        render_size: tuple[int, int] = (640, 480),
        release_gate_s: float | None = None,
        control_mode: str = "eef_abs_pose",
        control_dt: float = CONTROL_DT,
    ) -> None:
        super().__init__(TASK_ID, task_cfg or ArtichokeTaskConfig(), backend, render_size)
        if robot not in (None, REFERENCE_ROBOT):
            raise ValueError(f"{TASK_ID} supports only {REFERENCE_ROBOT}, got {robot!r}")
        self.embodiment = get(REFERENCE_ROBOT)
        emb = self.embodiment
        # the robot mounts on the task's robot station, its root at station ⊕ emb.mount
        model, self.scene = build_scene(self.cfg, robot=emb, robot_rest=rest_pose(emb))
        # the release gate is part of the task definition (cfg.artichoke.release_untouched_s); release_gate_s overrides it
        # for audits and ablations (0 turns it off), see dynamics.ReleaseGate
        gate = {} if release_gate_s is None else {"release_gate_s": release_gate_s}
        self._start_sim(
            model,
            PeelerProcess,
            robot_bodies=frozenset(self.scene.robot_bodies),
            seat_contact=self._seat_contact if self.cfg.seat_radius_m is not None else None,
            **gate,
        )
        self._init_robot(control_dt, control_mode)

    # ----------------------------------------------------------------- Gymnasium-style API

    def _seat_contact(self, part: int, hole: int) -> bool:
        """Only collision facets of the judged funnel qualify, not the flat plate."""
        model = self.sim.model
        body = model.body(self.scene.bindings.bodies[part]).id
        if self.backend_name == "steel":
            pairs = ((a, b) for a, b, _, force in self.sim.geom_contact_metrics() if force > 0)
        else:
            pairs = (c.geom for c in self.sim.data.contact if not c.exclude and c.dist <= 0)
        for a, b in pairs:
            if model.geom_bodyid[b] == body:
                a, b = b, a
            if model.geom_bodyid[a] == body and model.geom_dataid[b] >= 0:
                if model.mesh(model.geom_dataid[b]).name.startswith(f"machine/pfn{hole}_"):
                    return True
        return False

    def _obs(self) -> dict:
        p = self.process
        snap = p.snapshot()
        pos, quat = self.sim.body_poses(self.scene.artichokes)
        return {
            **self._robot_obs(),
            "plate_angle": p.plate_angle,
            "plate_moving": p.plate_moving,
            "loading_hole": p.loading_hole,
            "time_to_next_index": p.time_to_next_index,
            "loading_station": p.loading_station(),
            "hole_occupancy": snap.occupancy(self.cfg.geom.n_holes),
            "artichoke_pos": pos,
            "artichoke_quat": quat,
            "artichoke_active": p.active.copy(),
        }


def make_env(robot: str | None = None, task_cfg: ArtichokeTaskConfig | None = None, **kwargs) -> ArtichokeLoadingEnv:
    """Registry entry point of ``ArtichokeLoading-v0``."""
    return ArtichokeLoadingEnv(robot=robot, task_cfg=task_cfg, **kwargs)
