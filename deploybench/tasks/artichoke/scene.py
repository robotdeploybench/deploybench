"""Bind the reusable work-cell model to the artichoke loading process.

Physical model construction lives in ``assets.scenes.artichoke_loading.workcell``. This adapter
only supplies task parking positions and process bindings. Existing public imports
remain available for environments and downstream callers.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields

import mujoco
import numpy as np

from deploybench.assets.scenes.artichoke_loading.blueprint import CAMERAS, REST_POSES
from deploybench.assets.scenes.artichoke_loading.workcell import (
    PLATE_ARMATURE,
    PLATE_FORCE,
    PLATE_KP,
    PLATE_KV,
    SOLVER,
    TRAY_KV,
    SceneModel,
    build_model,
    rest_pose,
    robot_contacts,
    robot_mount_pose,
    robot_self_contacts,
    set_robot_rest,
)
from deploybench.sim.interface import Embodiment
from deploybench.tasks.artichoke.config import SIM_DT, ArtichokeTaskConfig
from deploybench.tasks.artichoke.dynamics import ProcessBindings, park_grid, shape_bindings
from deploybench.tasks.common.control import quat_matrix

__all__ = [
    "CAMERAS",
    "REST_POSES",
    "PLATE_ARMATURE",
    "PLATE_FORCE",
    "PLATE_KP",
    "PLATE_KV",
    "SOLVER",
    "TRAY_KV",
    "SceneInfo",
    "build_scene",
    "rest_pose",
    "robot_contacts",
    "robot_mount_pose",
    "robot_self_contacts",
    "set_robot_rest",
]


@dataclass(frozen=True, eq=False)
class SceneInfo(SceneModel):
    """Physical scene metadata plus the task's process bindings."""

    bindings: ProcessBindings = field(kw_only=True)


def _collision_hull(model: mujoco.MjModel, name: str) -> np.ndarray:
    """Return the compiled collision mesh in the stem-cut frame, undoing MuJoCo's mesh centring."""
    geom = model.geom(f"{name}/collision")
    mesh = geom.dataid[0]
    start = model.mesh_vertadr[mesh]
    vertices = model.mesh_vert[start : start + model.mesh_vertnum[mesh]]
    return vertices @ quat_matrix(geom.quat).T + geom.pos


def build_scene(
    task_cfg: ArtichokeTaskConfig,
    seed: int = 0,
    robot: Embodiment | None = None,
    robot_rest: Mapping[str, float] | None = None,
) -> tuple[mujoco.MjModel, SceneInfo]:
    """Compose the physical model, then attach task-owned parking and process bindings."""
    park = np.asarray(park_grid(task_cfg.artichoke.n_pool, task_cfg.floor_z), dtype=float).reshape(-1, 3)
    model, scene = build_model(task_cfg, seed, robot, robot_rest, park=park, timestep=SIM_DT)
    bindings = ProcessBindings(
        plate_joint=scene.plate_joint,
        bodies=scene.artichokes,
        **shape_bindings(scene.shapes),
        hulls=tuple(_collision_hull(model, name) for name in scene.artichokes),
        machine_pos=tuple(float(x) for x in scene.machine_pos),
        machine_yaw=scene.machine_yaw,
        park_slots=tuple(tuple(float(x) for x in p) for p in park),
    )
    metadata = {f.name: getattr(scene, f.name) for f in fields(SceneModel)}
    return model, SceneInfo(**metadata, bindings=bindings)
