"""Screw-sorting work-cell model, composed with ``mujoco.MjSpec``.

Only what the task needs: the floor, the optional robot station (T-slot frame, ``tasks.common.assets.fixtures.robot_table``),
the wooden workbench, the cardboard box with the unsorted parts, the three-compartment bin, the
pool of loose fasteners (``assets/data/objects/screws``) and the robot. Layout, cameras and rest
poses come from the JSON scene blueprint under ``assets/data/scenes/screw_sorting``. Process logic
(supply, judging, assists) lives in ``deploybench.tasks.screw_sorting.dynamics``; this module only
builds the model and resolves the names and poses the process needs.

World frame: origin at the robot station (on its top surface), +x away from the robot towards the
bench, z up; the floor is at ``cfg.floor_z`` = -table_h. A robot card's root stands at station ⊕
``Embodiment.mount`` (``embodiments.build.card_root_pose``), as in every task.

Physics (chosen for 4 mm parts): dt = 0.005 s with the implicitfast integrator, elliptic cones with
impratio 10 (Menagerie's grasping setting) and a few noslip iterations so that parts held by the
pads do not creep. Sleeping is off: the dozen free bodies are cheap and a part must wake instantly.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

import mujoco
import numpy as np

from deploybench.sim.interface import Embodiment
from deploybench.tasks.common.assets.workcell import (
    FloorStyle,
    prefixed_rest_pose,
    robot_contacts,
    robot_self_contacts,
    set_robot_rest,
)
from deploybench.tasks.common.assets.workcell_common import (
    BASE_SOLVER,
    BaseSceneModel,
    add_cameras,
    attach_file,
    attach_pool_body,
    attach_station,
    base_fields,
    check_park,
    compile_with_robot,
    setup_world,
    station_pose,
)
from deploybench.tasks.screw_sorting.assets.blueprint import CAMERAS, REST_POSES, SCENE
from deploybench.tasks.screw_sorting.assets.carton import carton_asset
from deploybench.tasks.screw_sorting.assets.room import room_asset
from deploybench.tasks.screw_sorting.assets.screws import screw_asset
from deploybench.tasks.screw_sorting.assets.sorting_bin import bin_asset
from deploybench.tasks.screw_sorting.assets.workbench import bench_asset

if TYPE_CHECKING:
    from deploybench.tasks.screw_sorting.config import ScrewSortingConfig

__all__ = [
    "CAMERAS",
    "REST_POSES",
    "SOLVER",
    "SortingSceneModel",
    "build_model",
    "rest_pose",
    "robot_contacts",
    "robot_mount_pose",
    "robot_self_contacts",
    "set_robot_rest",
]

SOLVER = {**BASE_SOLVER, "noslip_iterations": 5, "sleep": False}


@dataclass(frozen=True, eq=False)
class SortingSceneModel(BaseSceneModel):
    """Names and poses of the compiled scene (fully qualified names; see ``sim.interface``)."""

    screws: tuple[str, ...]  # free bodies of the pool, grouped by type
    screw_kind: np.ndarray  # (N,) type of each pool body
    screw_mass: np.ndarray  # kg


def robot_mount_pose(task_cfg: ScrewSortingConfig, robot: Embodiment | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Mount the YAM pair on the station deck, or build the bare station."""
    if robot is not None and robot.id not in REST_POSES:
        raise ValueError(f"{SCENE['task_id']} supports only i2rt_yam_bimanual, got {robot.id!r}")
    return station_pose()


def _add_screws(spec: mujoco.MjSpec, task_cfg: ScrewSortingConfig, park: np.ndarray):
    sc = task_cfg.screws
    names, kinds, masses = [], [], []
    visual_sources = {}
    for t in sc.types:
        path = screw_asset(t, sc.friction, model_dir=SCENE["objects"]["screws"])
        for _ in range(sc.per_type):
            i = len(names)
            name = f"screw_{i:03d}"
            attach_pool_body(spec, path, name, park[i], visual_sources=visual_sources)
            names.append(name)
            kinds.append(t.kind)
            masses.append(t.mass)
    return tuple(names), np.array(kinds, dtype=int), np.array(masses)


def build_model(
    task_cfg: ScrewSortingConfig,
    seed: int = 0,
    robot: Embodiment | None = None,
    robot_rest: Mapping[str, float] | None = None,
    *,
    park: np.ndarray,
    timestep: float,
) -> tuple[mujoco.MjModel, SortingSceneModel]:
    """Compile the scene: floor, station, bench, box, bin, parked parts, cameras, robot.

    The model is deterministic given ``task_cfg``; the task adapter handles episode randomness
    (initial parts, supply). ``seed`` is recorded in the metadata only.
    """
    lay = task_cfg.layout
    park = check_park(park, task_cfg.screws.n_pool, "part")
    if abs(task_cfg.bench.height - lay.table_h) > 1e-9:
        raise ValueError("the bench top must be as high as the robot station")

    spec = mujoco.MjSpec()
    spec.modelname = "screw_sorting"
    bench = bench_asset(task_cfg.bench, model_dir=SCENE["fixtures"]["bench"])
    # light-grey sealed-concrete workshop floor with a safety line (artistic), in place of the shared texture
    floor = FloorStyle("shop_floor", str(bench.parent / "tex_floor.png"), (0.9, 0.9), reflectance=0.0)
    setup_world(spec, task_cfg.floor_z, timestep, SOLVER, floor)

    # The source light casts the bin shadow towards the operator's left.
    # Keep the key behind the parts so the parked grippers do not eclipse them.
    key = next(light for light in spec.lights if light.castshadow)
    direction = np.array([-0.33, 0.26, -1.0])
    key.dir = direction / np.linalg.norm(direction)
    key.pos = np.array([0.6, 0.0, 0.0]) - 3 * key.dir
    key.diffuse = [0.44, 0.43, 0.39]
    spec.visual.headlight.ambient = [0.34, 0.35, 0.37]
    spec.visual.headlight.diffuse = [0.20, 0.20, 0.20]

    station_pos, station_quat = robot_mount_pose(task_cfg, robot)
    station_top_half = attach_station(spec, lay, station_pos, station_quat, SCENE["fixtures"]["station"], robot)
    # the standard room around the cell (fixtures.room), shop finish
    attach_file(spec, room_asset(model_dir=SCENE["fixtures"]["room"]), "room/", (0.0, 0.0, task_cfg.floor_z))
    attach_file(spec, bench, "bench/", (lay.bench_front + task_cfg.bench.depth / 2, 0.0, 0.0))
    attach_file(
        spec, carton_asset(task_cfg.box, model_dir=SCENE["fixtures"]["box"]), "box/", (lay.box_x, lay.box_y, 0.0)
    )
    attach_file(
        spec, bin_asset(task_cfg.bin, model_dir=SCENE["fixtures"]["bin"]), "bin/",
        (lay.bin_x, lay.bin_y, 0.0),
    )  # fmt: skip
    screws, kinds, masses = _add_screws(spec, task_cfg, park)

    camera_res = add_cameras(spec, CAMERAS)
    model, mounted, servo_joints, rest = compile_with_robot(
        spec,
        robot,
        robot_rest,
        station_pos,
        station_quat,
        timestep,
        SOLVER,
        camera_res,
        gripper_finish=True,
    )
    info = SortingSceneModel(
        **base_fields(
            model,
            task_cfg.floor_z,
            station_pos,
            station_quat,
            station_top_half,
            mounted,
            servo_joints,
            rest,
            camera_res,
            seed,
        ),  # fmt: skip
        screws=screws,
        screw_kind=kinds,
        screw_mass=masses,
    )
    return model, info


def rest_pose(emb: Embodiment) -> dict[str, float]:
    """The task's rest pose for an embodiment (prefixed joint names): REST_POSES, else Menagerie home."""
    return prefixed_rest_pose(emb, REST_POSES)
