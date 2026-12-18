"""Bind the screw-sorting work-cell model to the sorting process.

Physical model construction lives in ``assets.scenes.screw_sorting.workcell``. This adapter only supplies the
parked positions and the process bindings (body names, types and sizes, robot bodies).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields

import mujoco
import numpy as np

from deploybench.assets.scenes.screw_sorting.workcell import (
    CAMERAS,
    REST_POSES,
    SortingSceneModel,
    build_model,
    rest_pose,
    robot_contacts,
    robot_mount_pose,
    robot_self_contacts,
    set_robot_rest,
)
from deploybench.sim.interface import Embodiment
from deploybench.tasks.screw_sorting.config import SIM_DT, ScrewSortingConfig
from deploybench.tasks.screw_sorting.dynamics import ProcessBindings, park_grid

__all__ = [
    "CAMERAS",
    "REST_POSES",
    "SceneInfo",
    "build_scene",
    "rest_pose",
    "robot_contacts",
    "robot_mount_pose",
    "robot_self_contacts",
    "set_robot_rest",
]


@dataclass(frozen=True, eq=False)
class SceneInfo(SortingSceneModel):
    """Physical scene metadata plus the task's process bindings."""

    bindings: ProcessBindings = field(kw_only=True)


def build_scene(
    task_cfg: ScrewSortingConfig,
    seed: int = 0,
    robot: Embodiment | None = None,
    robot_rest: Mapping[str, float] | None = None,
) -> tuple[mujoco.MjModel, SceneInfo]:
    """Compose the physical model, then attach the task's parking and process bindings."""
    park = np.asarray(park_grid(task_cfg.screws.n_pool, task_cfg.floor_z), dtype=float).reshape(-1, 3)
    model, scene = build_model(task_cfg, seed, robot, robot_rest, park=park, timestep=SIM_DT)
    radius = {t.kind: t.radius for t in task_cfg.screws.types}
    half = {t.kind: t.half_length for t in task_cfg.screws.types}
    bindings = ProcessBindings(
        bodies=scene.screws,
        kinds=tuple(int(k) for k in scene.screw_kind),
        radius=tuple(radius[int(k)] for k in scene.screw_kind),
        half_length=tuple(half[int(k)] for k in scene.screw_kind),
        park_slots=tuple(tuple(float(x) for x in p) for p in park),
        robot_bodies=frozenset(scene.robot_bodies),
    )
    metadata = {f.name: getattr(scene, f.name) for f in fields(SortingSceneModel)}
    return model, SceneInfo(**metadata, bindings=bindings)
