"""Bind the reusable work-cell model to the box-packing process.

Physical model construction lives in ``assets.scenes.box_packing.workcell``. This adapter only supplies
task parking positions and process bindings.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields

import mujoco
import numpy as np

from deploybench.assets.scenes.box_packing.blueprint import CAMERAS, REST_POSES
from deploybench.assets.scenes.box_packing.workcell import (
    SOLVER,
    SceneModel,
    build_model,
    rest_pose,
    robot_contacts,
    robot_mount_pose,
    robot_self_contacts,
    set_robot_rest,
)
from deploybench.sim.interface import Embodiment
from deploybench.tasks.box_packing.config import SIM_DT, BoxPackingTaskConfig
from deploybench.tasks.box_packing.dynamics import ProcessBindings, park_grid

__all__ = [
    "CAMERAS",
    "REST_POSES",
    "SOLVER",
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


def build_scene(
    task_cfg: BoxPackingTaskConfig,
    seed: int = 0,
    robot: Embodiment | None = None,
    robot_rest: Mapping[str, float] | None = None,
) -> tuple[mujoco.MjModel, SceneInfo]:
    """Compose the physical model, then attach task-owned parking and process bindings."""
    park = np.asarray(park_grid(task_cfg.box.n_pool, task_cfg.floor_z), dtype=float).reshape(-1, 3)
    model, scene = build_model(task_cfg, seed, robot, robot_rest, park=park, timestep=SIM_DT)
    bindings = ProcessBindings(
        boxes=scene.boxes,
        robot_bodies=frozenset(scene.robot_bodies),
        carton_body=scene.carton_body,
        carton_pos=tuple(float(x) for x in scene.carton_pos),
        park_slots=tuple(tuple(float(x) for x in p) for p in park),
    )
    metadata = {f.name: getattr(scene, f.name) for f in fields(SceneModel)}
    return model, SceneInfo(**metadata, bindings=bindings)
