"""Box-packing work cell, composed with ``mujoco.MjSpec``.

The benchmark scene holds only what the task needs (D-031): the floor, the packing bench
(``assets/data/fixtures/packing_bench``), the shipping carton (``shipping_carton``), the optional
robot station (``tasks.common.assets.fixtures.robot_table``), the pool of product boxes
(``assets/data/objects/product_box``) and the robot. Layout, cameras and rest poses come from the
JSON scene blueprint ``assets/data/scenes/box_packing``. Process logic (supply, judging, assists)
lives in :mod:`deploybench.tasks.box_packing.dynamics`; this module only builds the model and
resolves the names and poses the process needs.

World frame: origin at the robot station (on its top surface), ``+x`` towards the bench, ``z`` up;
the floor is at ``cfg.floor_z`` = -table_h; the bench top is flush with the station top (z = 0).

Physics (same solver family as the artichoke scene, see ``peeler_workcell``):
- dt = 0.005 s (``tasks.box_packing.config.SIM_DT``), implicitfast integrator, elliptic cones with
  impratio 10, noslip iterations: boxes stacked two high and pinched by a parallel jaw need
  non-creeping friction, and a held box needs a contact stiffer than a 0.01 s step allows;
- sleep islands: boxes at rest stop costing contacts until something touches them.
Product boxes collide as plain boxes (no mesh hulls); the carton collides with its base and walls;
the carton's drawn boards and flaps, the bench's rounded edges and its clutter are visual. The grippers wear
the shared finish (``workcell_common.dress_grippers``: graphite body, aluminium fingers and a
hard contact on the finger pads). The packing cell has diffuse fluorescent lighting.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

import mujoco
import numpy as np

from deploybench.sim.interface import Embodiment
from deploybench.tasks.box_packing.assets.bench import bench_asset
from deploybench.tasks.box_packing.assets.blueprint import CAMERAS, REST_POSES, SCENE
from deploybench.tasks.box_packing.assets.packing_hall import hall_asset
from deploybench.tasks.box_packing.assets.product_box import box_asset
from deploybench.tasks.box_packing.assets.shipping_carton import carton_asset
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
    pin_dof_lengths,
    setup_world,
    sleep_length_of,
    station_pose,
)

if TYPE_CHECKING:
    from deploybench.tasks.box_packing.config import BoxPackingTaskConfig

__all__ = [
    "CAMERAS",
    "REST_POSES",
    "SOLVER",
    "SceneModel",
    "build_model",
    "rest_pose",
    "robot_contacts",
    "robot_mount_pose",
    "robot_self_contacts",
    "set_robot_rest",
]

SOLVER = {
    **BASE_SOLVER,
    "noslip_iterations": 10,
    "sleep": True,
    "sleep_tolerance": 5e-3,  # m/s (MuJoCo default 1e-3): a resting stack goes to sleep
}

# Spread the light across the ceiling and side fill. A weaker key keeps the gripper shadows
# visible without clipping the carton and the white labels under the fluorescent tubes.
KEY_GAIN, FILL_GAIN = 0.65, 1.08  # the shadow-casting key light; the others
HEADLIGHT = {"ambient": 0.35, "diffuse": 0.16}
OVERHEAD = 0.22  # diffuse of the overhead light


def brighten(spec: mujoco.MjSpec) -> None:
    """Fluorescent factory light for this cell (after ``setup_world``); no physics reads the lights."""
    spec.visual.headlight.ambient = [HEADLIGHT["ambient"]] * 3
    spec.visual.headlight.diffuse = [HEADLIGHT["diffuse"]] * 3
    for light in spec.worldbody.lights:
        gain = KEY_GAIN if light.castshadow else FILL_GAIN
        light.diffuse = [min(1.0, gain * c) for c in light.diffuse]
    spec.worldbody.add_light(
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        pos=[0.6, 0.0, 3.0],
        dir=[0.0, 0.0, -1.0],
        diffuse=[OVERHEAD, OVERHEAD, OVERHEAD * 0.97],
        specular=[0.05, 0.05, 0.05],
        castshadow=False,
    )


@dataclass(frozen=True, eq=False)
class SceneModel(BaseSceneModel):
    """Names and poses of the compiled scene (fully qualified names; see ``sim.interface``)."""

    carton_body: str
    carton_pos: np.ndarray  # world position of the carton frame (footprint centre on the bench top)
    boxes: tuple[str, ...]
    box_mass: float


def robot_mount_pose(task_cfg: BoxPackingTaskConfig, robot: Embodiment | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Mount on the station deck or the floor, facing the task."""
    return station_pose(robot, task_cfg.floor_z)


def rest_pose(emb: Embodiment) -> dict[str, float]:
    """The task's rest pose for an embodiment (prefixed joint names): REST_POSES, else Menagerie home."""
    return prefixed_rest_pose(emb, REST_POSES)


def build_model(
    task_cfg: BoxPackingTaskConfig,
    seed: int = 0,
    robot: Embodiment | None = None,
    robot_rest: Mapping[str, float] | None = None,
    *,
    park: np.ndarray,
    timestep: float,
) -> tuple[mujoco.MjModel, SceneModel]:
    """Compile the scene: floor, bench, carton, station, box pool (parked), cameras, robot.

    The model is deterministic given ``task_cfg``; episode randomness (initial blocks, restocks)
    belongs to the task process. The caller supplies the parked positions.
    """
    lay, bc = task_cfg.layout, task_cfg.box
    station_pos, station_quat = robot_mount_pose(task_cfg, robot)
    park = check_park(park, bc.n_pool, "box")

    spec = mujoco.MjSpec()
    spec.modelname = "box_packing"
    bench_path = bench_asset(
        lay.bench_front,
        lay.bench_depth,
        lay.bench_width,
        lay.bench_t,
        lay.table_h,
        task_cfg.bench_zones(),
        model_dir=SCENE["fixtures"]["bench"],
    )
    # the hall's floor: blue epoxy with yellow lane lines (artistic), in place of the shared floor texture;
    # texuniform: repeats per metre, so one tile (lane lines) is 2 m
    setup_world(
        spec,
        task_cfg.floor_z,
        timestep,
        SOLVER,
        FloorStyle("floor_blue", str(bench_path.parent / "tex_floor.png"), (0.5, 0.5)),
    )
    # a tighter shadow map than the shared 1.5 x extent: the wrist cameras see the finger shadows on the boxes
    # from 10-15 cm, where 0.37 mm texels showed as steps (visual only)
    spec.visual.map.shadowclip = 1.0
    brighten(spec)

    attach_file(spec, bench_path, "bench/")
    # backdrop: walls and racking, visual only (no collision), far from the robot
    attach_file(spec, hall_asset(model_dir=SCENE["fixtures"]["hall"]), "hall/")
    cc = task_cfg.carton
    carton_path = carton_asset(
        cc.inner_x, cc.inner_y, cc.wall_h, cc.wall_t, cc.floor_t, cc.flap_m, model_dir=SCENE["fixtures"]["carton"]
    )
    carton_pos = np.array([lay.carton_x, lay.carton_y, 0.0])
    attach_file(spec, carton_path, "carton/", carton_pos)
    spec.body("carton/carton").name = "carton"

    box_path = box_asset(
        bc.width, bc.length, bc.thickness, bc.mass_kg, bc.friction, model_dir=SCENE["objects"]["product_box"]
    )
    visual_sources = {}
    for i in range(bc.n_pool):
        name = f"box_{i:03d}"
        attach_pool_body(spec, box_path, name, park[i], visual_sources=visual_sources)

    camera_res = add_cameras(spec, CAMERAS)
    station_top_half = attach_station(spec, lay, station_pos, station_quat, SCENE["fixtures"]["station"], robot)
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
    names = [f"box_{i:03d}" for i in range(bc.n_pool)]
    pin_dof_lengths(model, names, [sleep_length_of(box_path)] * bc.n_pool)
    info = SceneModel(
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
        carton_body="carton",
        carton_pos=carton_pos,
        boxes=tuple(f"box_{i:03d}" for i in range(bc.n_pool)),
        box_mass=bc.mass_kg,
    )
    return model, info
