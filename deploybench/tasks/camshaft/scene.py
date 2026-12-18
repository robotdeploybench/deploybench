"""Bind the reusable camshaft work-cell model to the tending process.

Physical model construction lives in ``assets.scenes.camshaft_tending.workcell``. This adapter enables
shaft-to-shaft contacts and supplies the park slots and the process bindings.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields

import mujoco
import numpy as np

from deploybench.assets.scenes.camshaft_tending.workcell import (
    CAMERAS,
    REST_POSES,
    SOLVER,
    SceneModel,
    build_model,
    facing_robot,
    rest_pose,
    robot_contacts,
    robot_mount_pose,
    robot_self_contacts,
    set_robot_rest,
)
from deploybench.sim.interface import Embodiment
from deploybench.tasks.camshaft.config import SIM_DT, CamshaftTaskConfig
from deploybench.tasks.camshaft.dynamics import ProcessBindings, park_grid, shape_bindings

__all__ = [
    "CAMERAS",
    "REST_POSES",
    "SOLVER",
    "SceneInfo",
    "build_scene",
    "facing_robot",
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
    task_cfg: CamshaftTaskConfig,
    seed: int = 0,
    robot: Embodiment | None = None,
    robot_rest: Mapping[str, float] | None = None,
) -> tuple[mujoco.MjModel, SceneInfo]:
    """Compose the physical model, then attach the park slots and process bindings."""
    park = np.asarray(park_grid(task_cfg.part.n_pool, task_cfg.floor_z), dtype=float).reshape(-1, 3)
    model, scene = build_model(task_cfg, seed, robot, robot_rest, park=park, timestep=SIM_DT)
    # The reusable shaft asset has contact type 2 and affinity 1. Include bit 2 in
    # this task so a misplaced shaft can obstruct its neighbours. Both MuJoCo's
    # body broad phase and its per-geom filter need the additional affinity.
    for name in scene.parts:
        b = model.body(name).id
        start = model.body_geomadr[b]
        geoms = slice(start, start + model.body_geomnum[b])
        model.geom_conaffinity[geoms] |= model.geom_contype[geoms]
        model.body_conaffinity[b] |= model.body_contype[b]
    bindings = ProcessBindings(
        carrier_joints=scene.carrier_joints,
        carrier_bodies=scene.carrier_bodies,
        parts=scene.parts,
        conveyor_pos=tuple(float(x) for x in scene.conveyor_pos),
        conveyor_yaw=scene.conveyor_yaw,
        rack_pos=tuple(tuple(float(x) for x in p) for p in scene.rack_pos),
        rack_yaw=scene.rack_yaw,
        park_slots=tuple(tuple(float(x) for x in p) for p in park),
        robot_bodies=scene.robot_bodies,
        station_pos=tuple(float(x) for x in scene.station_pos),
        **shape_bindings(scene.shapes),
    )
    metadata = {f.name: getattr(scene, f.name) for f in fields(SceneModel)}
    return model, SceneInfo(**metadata, bindings=bindings)
