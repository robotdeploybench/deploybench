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
  (``info["events"]``, see ``docs/guide/development.md``) and ``metrics.summarize``.
- **Latency:** ``paused_world``: the world waits while the controller computes.
- **Arm servo model:** the robot tracks joint positions
  with gravity compensation (set on every robot body when the scene is built), and the IK integrates from
  the last commanded joint targets, so holding a pose does not drift.
"""

from __future__ import annotations

import numpy as np

from deploybench.embodiments import get
from deploybench.sim import BACKENDS, make_backend
from deploybench.tasks._robot_env import RobotControlMixin
from deploybench.tasks.artichoke import TASK_ID
from deploybench.tasks.artichoke.config import ArtichokeTaskConfig
from deploybench.tasks.artichoke.process import PeelerProcess
from deploybench.tasks.artichoke.scene import (
    build_scene,
    rest_pose,
    robot_contacts,
    set_robot_rest,
)

CONTROL_DT = 0.05  # s (20 Hz), the process's check cadence
REFERENCE_ROBOT = "i2rt_yam_bimanual"  # two i2rt YAM arms on the robot station


class ArtichokeLoadingEnv(RobotControlMixin):
    """One peeler, one YAM pair, on the selected backend."""

    metadata = {"render_modes": ["rgb_array"], "control_hz": round(1 / CONTROL_DT)}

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
        if backend not in BACKENDS:
            raise NotImplementedError(f"backend {backend!r} is not available yet (available: {', '.join(BACKENDS)})")
        self.task_id = TASK_ID
        self.cfg = task_cfg or ArtichokeTaskConfig()
        if robot not in (None, REFERENCE_ROBOT):
            raise ValueError(f"{TASK_ID} supports only {REFERENCE_ROBOT}, got {robot!r}")
        self.embodiment = get(REFERENCE_ROBOT)
        self.backend_name = backend
        self.render_size = render_size
        emb = self.embodiment
        # the robot mounts on the task's robot station, its root at station ⊕ emb.mount
        model, self.scene = build_scene(self.cfg, robot=emb, robot_rest=rest_pose(emb))
        self.sim = make_backend(backend, model, take_ownership=True)
        self._events: list[dict] = []
        # the release gate is part of the task definition (cfg.artichoke.release_untouched_s); release_gate_s overrides it
        # for audits and ablations (0 turns it off), see process.ReleaseGate
        gate = {} if release_gate_s is None else {"release_gate_s": release_gate_s}
        self.process = PeelerProcess(
            self.cfg,
            self.sim,
            self.scene.bindings,
            self._events.append,
            check_dt=CONTROL_DT,
            robot_bodies=frozenset(self.scene.robot_bodies),
            seat_contact=self._seat_contact if self.cfg.seat_radius_m is not None else None,
            **gate,
        )
        self._init_robot(control_dt, control_mode)
        self._seed: int | None = None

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

    def reset(self, seed: int | None = None, options: dict | None = None) -> tuple[dict, dict]:
        """Robot to its rest pose, a freshly settled heap, plate at rest, clock at 0."""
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
        events = self._advance(action)
        reward = float(sum(1 for e in events if e.get("type") == "hole" and e.get("result") == "loaded"))
        return self._obs(), reward, False, False, {"events": events}

    def _advance(self, action: np.ndarray | None) -> list[dict]:
        """Run one control tick with all physics and judging, before choosing an observation."""
        self._apply_action(action)
        for _ in range(self._control_steps()):
            self.process.physics_step()
        events = list(self._events)
        self._events.clear()
        return events

    def render(self, camera: str | None = None, width: int | None = None, height: int | None = None) -> np.ndarray:
        w, h = width or self.render_size[0], height or self.render_size[1]
        return self.sim.render(camera or self.scene.cameras[0], w, h)

    def close(self) -> None:
        self.sim.close()

    def _robot_obs(self) -> dict:
        tcp = self.tcp_poses()
        return {
            "time": self.process.time,
            "robot_qpos": self.sim.robot_joint_positions(self.robot_joints),
            "robot_qpos_cmd": self._q_cmd.copy(),
            "tcp_pos": np.stack([v[0] for v in tcp.values()]),
            "tcp_quat": np.stack([v[1] for v in tcp.values()]),
            "gripper_cmd": self._gripper_cmd.copy(),
        }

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
