"""Camshaft work-cell model, composed with ``mujoco.MjSpec`` (same structure as ``peeler_workcell``).

The scene holds what the task needs plus a hall drawn around it (visual only): the
floor, the slat conveyor (``assets/data/fixtures/camshaft_conveyor``), two supply racks
(``camshaft_rack``), the generic robot station (``robot_table``), the camshaft pool
(``objects/camshaft``), the robot and the plant hall (``camshaft_surround``). Layout, cameras and
rest poses come from the JSON scene blueprint. Process logic (chain drive, rack supply, judging)
lives in :mod:`deploybench.tasks.camshaft.dynamics`.

World frame: origin at the robot station (on the table top), +x towards the conveyor, z up; the
floor is at ``cfg.floor_z`` = -table_h. The conveyor frame sits at (conveyor_x, conveyor_y,
floor_z) turned by ``conveyor_yaw`` about z: with the default -90 degrees its x' (upstream) is
world -y and its part axis is world +x, so the chain runs towards +y in front of the robot (from
its right to its left) and the parts lie along x, pointing at it. A second table stands across the line and the reference
robot's two arms face each other over it (:func:`facing_robot`). Both racks stand at the upstream end,
y = -rack_y, one on each side of the line: each arm takes parts from the rack on its own side.

Physics: dt = 0.005 s, implicitfast, elliptic cones with impratio 10 (the grasping setting of
Menagerie, as in the artichoke scene). Parts collide with fixtures and the robot but not with one
another (contype 2, conaffinity 1; everything else keeps the default 1/1), so the contact count
stays low; the cradles hold one part each. The grippers are dressed and get the firm grip of
``workcell_common.dress_grippers``: a 1.1 kg shaft squeezed between two 14 x 16 mm pads sank
several millimetres into Menagerie's soft pads (and up to 29 mm when the jaws slammed shut), and
a hard grasp needs the 5 ms step (at 10 ms it rattles and drops the part).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import mujoco
import numpy as np

from deploybench.embodiments.catalog import ids_for_task
from deploybench.sim.interface import Embodiment
from deploybench.tasks.camshaft.assets.blueprint import CAMERAS, REST_POSES, SCENE
from deploybench.tasks.camshaft.assets.camshaft import CamshaftShape, camshaft_asset, sample_shapes
from deploybench.tasks.camshaft.assets.camshaft_conveyor import conveyor_asset
from deploybench.tasks.camshaft.assets.camshaft_rack import rack_asset
from deploybench.tasks.camshaft.assets.plant_surround import SurroundGeom, surround_asset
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
    check_timestep,
    compile_with_robot,
    setup_world,
    station_pose,
)

if TYPE_CHECKING:
    from deploybench.tasks.camshaft.config import CamshaftTaskConfig

__all__ = [
    "CAMERAS",
    "CARRIER_FORCE",
    "CARRIER_KP",
    "CARRIER_KV",
    "REST_POSES",
    "SOLVER",
    "SceneModel",
    "build_model",
    "facing_robot",
    "mass_of",
    "part_shapes",
    "rest_pose",
    "robot_contacts",
    "robot_mount_pose",
    "robot_self_contacts",
    "set_robot_rest",
]

# Chain drive: each slat has a position servo with velocity feed-forward (MujocoBackend.drive_joint).
CARRIER_KP = 2.0e5
CARRIER_KV = 2.0e4
CARRIER_FORCE = 2.0e3

SOLVER = dict(BASE_SOLVER)  # no noslip, no sleeping: parts are carried, not heaped


@dataclass(frozen=True, eq=False)
class SceneModel(BaseSceneModel):
    """Names and poses of the compiled scene (fully qualified names; see ``sim.interface``)."""

    conveyor_pos: np.ndarray  # world position of the conveyor frame origin (on the floor)
    conveyor_yaw: float  # rad: turn of the conveyor frame about z
    rack_pos: np.ndarray  # (2, 3) world positions of the rack frame origins (floor), left then right
    rack_yaw: tuple[float, float]  # rad, left then right (half a turn more)
    carrier_joints: tuple[str, ...]
    carrier_bodies: tuple[str, ...]
    parts: tuple[str, ...]
    part_mass: np.ndarray
    shapes: tuple[CamshaftShape, ...]


def robot_mount_pose(task_cfg: CamshaftTaskConfig) -> tuple[np.ndarray, np.ndarray]:
    """World pose of the robot station that robots mount on: the world origin, +x towards the conveyor."""
    del task_cfg
    return station_pose()


def facing_robot(emb: Embodiment, task_cfg: CamshaftTaskConfig) -> Embodiment:
    """The selected card as this cell mounts it: the right arm stays on the station, the left arm stands on a
    second table across the conveyor, turned half a turn about the vertical through (conveyor_x, 0), so the two
    arms face each other.
    """
    if emb.id not in ids_for_task("CamshaftTending-v0"):
        raise ValueError(f"CamshaftTending-v0 requires two independent arms, got {emb.id}")
    (right,) = (i for i in emb.instances if i[0] == "right/")
    x, y, z = right[1]
    far_x = 2.0 * (task_cfg.layout.conveyor_x - emb.mount[0][0]) - x
    left = ("left/", (far_x, y, z), (0.0, 0.0, 0.0, 1.0))
    return replace(emb, instances=(left, right))


def part_shapes(task_cfg: CamshaftTaskConfig) -> list[CamshaftShape]:
    p = task_cfg.part
    types = sample_shapes(p.n_types, p.shape_seed, p.tail_neg, p.tail_pos, p.journal_r)
    return [types[i % p.n_types] for i in range(p.n_pool)]


def mass_of(task_cfg: CamshaftTaskConfig, shape: CamshaftShape) -> float:
    p = task_cfg.part
    return p.mass_ref_g / 1000.0 * shape.length / p.l_ref


def _rot_quat(yaw: float) -> list[float]:
    return [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]


# The shadow map of the key light (a directional light) is a square of 2 x extent x shadowclip centred on the
# light's axis. The robot-centred default (1.5 m half-width, on an axis through (0.6, 0, 0)) ends at the near
# rack's side at floor level, where the floor showed a band of shadow speckle; this cell gets a wider map
# centred on it, slightly coarser (0.49 mm texels). Visual only: no physics reads the lights.
SHADOW_CLIP = 2.0
SHADOW_CENTRE = (0.30, 0.0, -0.45)  # m, world: the middle of conveyor, racks and the floor around them


def centre_shadows(spec: mujoco.MjSpec) -> None:
    """Widen the key light's shadow map and centre it on the cell (after ``setup_world``)."""
    spec.visual.map.shadowclip = SHADOW_CLIP
    key = next(light for light in spec.worldbody.lights if light.castshadow)
    d = np.asarray(key.dir, dtype=float)
    key.pos = np.asarray(SHADOW_CENTRE) - 3.0 * d / np.linalg.norm(d)


# Appearance for the plain viewer (visual only; no physics reads materials or lights). The shared lights are
# flat (high ambient, soft key), which greyed the cell out: here the ambient drops a little, the key warms and
# strengthens (the hall's fluorescent tubes), the cool fill and the low glancing light stay, and the metal
# materials get a harder, glossier highlight so stainless, steel and the machined parts read as metal.
METAL_LOOK = {  # material -> (specular, shininess)
    "conveyor/steel": (0.85, 0.75),
    "conveyor/hood": (0.75, 0.7),
    "conveyor/slat": (0.5, 0.5),
    "conveyor/cream": (0.25, 0.3),
    "station/aluminium": (0.7, 0.65),
    "station_far/aluminium": (0.7, 0.65),
    **{f"{rack}/steel": (0.55, 0.5) for rack in ("rack_l", "rack_r")},
    **{f"{rack}/yellow": (0.45, 0.45) for rack in ("rack_l", "rack_r")},
}
KEY_DIFFUSE = (0.56, 0.54, 0.50)


def polish_look(spec: mujoco.MjSpec, n_parts: int) -> None:
    """Lights and glossier metal (after ``setup_world`` and the attaches)."""
    head = spec.visual.headlight
    head.ambient, head.diffuse, head.specular = [0.24, 0.24, 0.25], [0.20, 0.20, 0.20], [0.10, 0.10, 0.10]
    for light in spec.worldbody.lights:
        if light.castshadow:
            light.diffuse = list(KEY_DIFFUSE)
            light.specular = [0.45, 0.45, 0.42]
    # A row of work lights on the open side of the bays. The standing journals
    # and vertical panels would otherwise receive almost no direct light.
    spec.worldbody.add_light(
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        pos=[0.62, 2.0, 0.82],
        dir=[0.0, -1.0, -0.27],
        diffuse=[0.32, 0.33, 0.35],
        specular=[0.64, 0.68, 0.72],
        castshadow=False,
    )
    looks = dict(METAL_LOOK)
    for i in range(n_parts):
        looks[f"camshaft_{i:03d}/steel"] = (0.7, 0.7)
        looks[f"camshaft_{i:03d}/cam"] = (0.6, 0.65)
    for name, (specular, shininess) in looks.items():
        mat = spec.material(name)
        if mat is not None:
            mat.specular, mat.shininess = specular, shininess


def build_model(
    task_cfg: CamshaftTaskConfig,
    seed: int = 0,
    robot: Embodiment | None = None,
    robot_rest: Mapping[str, float] | None = None,
    *,
    park: np.ndarray,
    timestep: float,
) -> tuple[mujoco.MjModel, SceneModel]:
    """Compile the scene: floor, conveyor, racks, station, parts (parked), cameras, robot.

    Deterministic given ``task_cfg``: part shapes come from ``cfg.part.shape_seed``; episode
    randomness (which part is loaded where, its scatter) belongs to the task process.
    """
    lay = task_cfg.layout
    floor_z = task_cfg.floor_z
    conveyor_pos = np.array([lay.conveyor_x, lay.conveyor_y, floor_z])
    # both racks at the upstream end of the line, one on each side of it (far side first: the left arm's)
    far_x = 2.0 * lay.conveyor_x - lay.rack_x
    rack_pos = np.array([[far_x, -lay.rack_y, floor_z], [lay.rack_x, -lay.rack_y, floor_z]])
    rack_yaw = (math.radians(lay.rack_yaw_deg) + math.pi,) * 2
    conveyor_yaw = math.radians(lay.conveyor_yaw_deg)
    if robot is not None:
        robot = facing_robot(robot, task_cfg)
    station_pos, station_quat = robot_mount_pose(task_cfg)
    park = check_park(park, task_cfg.part.n_pool, "part")
    check_timestep(timestep)

    spec = mujoco.MjSpec()
    spec.modelname = "camshaft_tending"
    # the plant: an epoxy floor with markings (one map over the whole floor plane) and the walls, racking,
    # guarding and ceiling around the cell; visual only (no collision)
    surround = surround_asset(SurroundGeom(), model_dir=SCENE["fixtures"]["surround"])
    # one map over the whole floor plane; no mirror reflection: MuJoCo draws the mirrored scene with the
    # unmirrored shadow map, which sprinkled the floor around the racks with dark speckle (and a matt epoxy
    # floor does not mirror the legs above it anyway)
    floor = FloorStyle(
        "floor_plant", str(surround.with_name("floor_plant.png")), (1.0, 1.0), texuniform=False, reflectance=0.0
    )
    setup_world(spec, floor_z, timestep, SOLVER, floor)
    centre_shadows(spec)
    attach_file(spec, surround, "surround/", [0, 0, floor_z])

    conv = mujoco.MjSpec.from_file(str(conveyor_asset(task_cfg.conveyor, model_dir=SCENE["fixtures"]["conveyor"])))
    spec.attach(
        conv, prefix="conveyor/", frame=spec.worldbody.add_frame(pos=conveyor_pos, quat=_rot_quat(conveyor_yaw))
    )
    carrier_joints, carrier_bodies = [], []
    for k in range(task_cfg.conveyor.n_carriers):
        joint = f"conveyor/slide{k:02d}"
        act = spec.add_actuator(name=f"{joint}_drive", target=joint, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        act.set_to_position(kp=CARRIER_KP, kv=CARRIER_KV)
        act.ctrllimited = mujoco.mjtLimited.mjLIMITED_FALSE  # the slide position grows to one loop
        act.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
        act.forcerange = [-CARRIER_FORCE, CARRIER_FORCE]
        carrier_joints.append(joint)
        carrier_bodies.append(f"conveyor/carrier{k:02d}")

    rack_path = rack_asset(task_cfg.rack, model_dir=SCENE["fixtures"]["rack"])
    for tag, pos, yaw in zip(("rack_l", "rack_r"), rack_pos, rack_yaw, strict=True):
        frame = spec.worldbody.add_frame(pos=pos, quat=_rot_quat(yaw))
        spec.attach(mujoco.MjSpec.from_file(str(rack_path)), prefix=f"{tag}/", frame=frame)

    shapes = part_shapes(task_cfg)
    masses = np.array([mass_of(task_cfg, s) for s in shapes])
    visual_sources = {}
    for i, (shape, mass) in enumerate(zip(shapes, masses, strict=True)):
        name = f"camshaft_{i:03d}"
        path = camshaft_asset(shape, float(mass), task_cfg.part.friction, model_dir=SCENE["objects"]["camshaft"])
        attach_pool_body(spec, path, name, park[i], visual_sources=visual_sources)

    # The second table, across the line.
    attach_station(
        spec,
        lay,
        np.array([2.0 * lay.conveyor_x, 0.0, 0.0]),
        np.array(_rot_quat(math.pi)),
        SCENE["fixtures"]["station"],
        robot,
        prefix="station_far/",
        paired=True,
    )
    polish_look(spec, len(shapes))
    camera_res = add_cameras(spec, CAMERAS)
    station_top_half = attach_station(
        spec, lay, station_pos, station_quat, SCENE["fixtures"]["station"], robot, paired=True
    )
    model, mounted, servo_joints, rest = compile_with_robot(
        spec, robot, robot_rest, station_pos, station_quat, timestep, SOLVER, camera_res,
        gripper_finish=True, firm_grip=True,
    )  # fmt: skip

    info = SceneModel(
        **base_fields(
            model, floor_z, station_pos, station_quat, station_top_half, mounted, servo_joints, rest, camera_res, seed
        ),
        conveyor_pos=conveyor_pos,
        conveyor_yaw=conveyor_yaw,
        rack_pos=rack_pos,
        rack_yaw=rack_yaw,
        carrier_joints=tuple(carrier_joints),
        carrier_bodies=tuple(carrier_bodies),
        parts=tuple(f"camshaft_{i:03d}" for i in range(len(shapes))),
        part_mass=masses,
        shapes=tuple(shapes),
    )
    return model, info


def rest_pose(emb: Embodiment) -> dict[str, float]:
    """The task's rest pose for an embodiment (prefixed joint names): REST_POSES, else Menagerie home."""
    return prefixed_rest_pose(emb, REST_POSES)
