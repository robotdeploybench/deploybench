"""Reusable artichoke work-cell model, composed with ``mujoco.MjSpec``.

The benchmark scene holds only what the task needs (D-031): the floor, the single peeler
(``assets/data/fixtures``), the optional robot station (a work table,
``tasks.common.assets.fixtures.robot_table``), the artichoke pool (``assets/data/objects``) and the robot.
Layout/cameras/rest poses come from the JSON scene blueprint under ``assets/data/scenes``. Process logic (index schedule, heap spawn and settling, judging,
supply, assists) lives in :mod:`deploybench.tasks.artichoke.dynamics`; this module only builds the
model and resolves the names and poses the process needs.

World frame:
origin at the robot station (on the table top), +x towards the machine, z up; the floor
is at ``cfg.floor_z`` = -table_h. The machine-local frame of ``geometry`` (origin on the floor on
the plate axis, +x' towards the operator) sits at (station_x_local, station_y_local, floor_z) with
a 180 deg yaw, so the loading front faces the station. The station frame for YAM
is at work height.

Physics (chosen by measurement on this scene with PeelerProcess and the reference robot):
- dt = SIM_DT = 0.005 s, implicitfast integrator: a 5 ms step halved the real-time factor and
  changed neither heap settling nor funnel seating, but at 10 ms the pads and struts sank 17-27 mm into
  the heads (5 ms with the grip finish and a squeeze target: at most 5.6 mm over 8 seeds, a few steps);
- noslip iterations: MuJoCo's soft friction lets the heap creep down the 8 deg tray cone (median
  13-16 mm, max 94 mm per 20 s); 10 noslip iterations bring that to < 1 mm for ~25 % more time;
- elliptic cones with impratio 10 (Menagerie's grasping setting): least creep and no slower than
  pyramidal cones here. Being non-default, these values also survive the option merge of
  ``embodiments.build.attach_robot``; they are re-applied to the compiled model regardless, so
  the physics never depends on which robot is attached;
- sleep islands: a heap at rest stops costing contacts until the robot or a chute drop touches
  it (wake-up is automatic; teleports wake the body). The resting heap is one island whose median
  body moves at ~0.04 mm/s while one to three bodies jitter at 1-5 mm/s, so MuJoCo's default
  tolerance (1 mm/s) rarely lets it sleep. At 5 mm/s it sleeps with the same heap creep and
  no spills over 15 s.
Geometry is loaded from the versioned library: plate holes and deck are the peeler generator's
convex pieces; artichokes collide with the object generator's convex hull. Default models do
not run generators; non-default parameter variants are generated once in the cache.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

import mujoco
import numpy as np

from deploybench.sim.interface import Embodiment
from deploybench.tasks.artichoke.assets.artichoke import ArtichokeShape, artichoke_asset, sample_shapes
from deploybench.tasks.artichoke.assets.blueprint import CAMERAS, REST_POSES, SCENE
from deploybench.tasks.artichoke.assets.peeler import peeler_asset
from deploybench.tasks.artichoke.assets.room import room_asset
from deploybench.tasks.common.assets.workcell import (
    prefixed_rest_pose,
    robot_contacts,
    robot_self_contacts,
    set_robot_rest,
)
from deploybench.tasks.common.assets.workcell_common import (
    BASE_SOLVER,
    BaseSceneModel,
    add_camera,
    attach_file,
    attach_pool_body,
    attach_station,
    base_fields,
    check_park,
    check_timestep,
    compile_with_robot,
    pin_dof_lengths,
    setup_world,
    sleep_length_of,
    station_pose,
)

if TYPE_CHECKING:
    from deploybench.tasks.artichoke.config import ArtichokeTaskConfig

__all__ = [
    "CAMERAS",
    "REST_POSES",
    "SceneModel",
    "build_model",
    "rest_pose",
    "robot_contacts",
    "robot_mount_pose",
    "robot_self_contacts",
    "set_robot_rest",
]

# Plate drive: indexer + gear-motor, a position actuator with kv driven with velocity feedforward
# (MujocoBackend.drive_joint). A cam indexer is positive, so the loop is stiff and critically
# damped (plate + armature inertia 44.7 kg m^2): 0.15 deg lag in the move, < 0.05 deg over the
# whole dwell, stable at dt = 0.01 s (omega_n dt = 0.95). Softer gains (kp 4e4) lag 0.86 deg.
PLATE_KP = 4.0e5
PLATE_KV = 8.5e3
PLATE_ARMATURE = 40.0
PLATE_FORCE = 2.0e4
TRAY_KV = 2.0e3  # velocity servo of the tray for tray_mode == "continuous"

# Solver options of the scene (see the module docstring)
SOLVER = {
    **BASE_SOLVER,
    "noslip_iterations": 10,
    "sleep": True,
    "sleep_tolerance": 5e-3,  # m/s (MuJoCo default 1e-3)
}


@dataclass(frozen=True, eq=False)
class SceneModel(BaseSceneModel):
    """Names and poses of the compiled scene (fully qualified names; see ``sim.interface``)."""

    machine_pos: np.ndarray  # world position of the machine-local origin
    machine_yaw: float  # rad
    plate_joint: str
    plate_actuator: str
    tray_joint: str | None  # only for tray_mode == "continuous"
    artichokes: tuple[str, ...]
    art_mass: np.ndarray  # kg, pool order
    shapes: tuple[ArtichokeShape, ...]

    def to_world(self, p_local: np.ndarray) -> np.ndarray:
        """Machine-local points (..., 3) to world."""
        return np.asarray(p_local, dtype=float) @ _rot_z(self.machine_yaw).T + self.machine_pos

    def to_local(self, p_world: np.ndarray) -> np.ndarray:
        """World points (..., 3) to machine-local."""
        return (np.asarray(p_world, dtype=float) - self.machine_pos) @ _rot_z(self.machine_yaw)


def _rot_z(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def robot_mount_pose(task_cfg: ArtichokeTaskConfig, robot: Embodiment | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Mount the YAM pair on the station deck, or build the bare station."""
    if robot is not None and robot.id not in REST_POSES:
        raise ValueError(f"{SCENE['task_id']} supports only i2rt_yam_bimanual, got {robot.id!r}")
    return station_pose()


# --------------------------------------------------------------------------- artichoke assets


def _add_artichokes(
    spec: mujoco.MjSpec, task_cfg: ArtichokeTaskConfig, park: np.ndarray
) -> tuple[list, np.ndarray, list[float | None]]:
    """Attach the pool; also return each head's recorded sleep length (``physics.json``)."""
    sleep_lengths: list[float | None] = []
    ac = task_cfg.artichoke
    shapes = sample_shapes(
        ac.n_pool, ac.shape_seed, ac.d_mean, ac.d_sd, ac.d_min, ac.d_max, ac.h_ratio, ac.stem_len, ac.stem_ratio
    )
    masses = np.array([ac.mass_ref_g / 1000.0 * (s.diameter / ac.d_ref) ** 3 for s in shapes])
    for i, (shape, mass) in enumerate(zip(shapes, masses, strict=True)):
        name = f"artichoke_{i:03d}"
        path = artichoke_asset(shape, float(mass), ac.friction, model_dir=SCENE["objects"]["artichoke"])
        sleep_lengths.append(sleep_length_of(path))
        attach_pool_body(spec, path, name, park[i])
    return shapes, masses, sleep_lengths


# --------------------------------------------------------------------------- scene parts


def _add_machine(spec: mujoco.MjSpec, task_cfg: ArtichokeTaskConfig, pos: np.ndarray, yaw: float):
    g = task_cfg.geom
    child = mujoco.MjSpec.from_file(str(peeler_asset(g, model_dir=SCENE["fixtures"]["machine"])))
    frame = spec.worldbody.add_frame(pos=pos, quat=[math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
    spec.attach(child, prefix="machine/", frame=frame)
    plate = spec.joint("machine/spin")
    plate.armature = PLATE_ARMATURE
    act = spec.add_actuator(name="machine/spin_drive", target="machine/spin", trntype=mujoco.mjtTrn.mjTRN_JOINT)
    act.set_to_position(kp=PLATE_KP, kv=PLATE_KV)
    act.ctrllimited = mujoco.mjtLimited.mjLIMITED_FALSE  # the plate angle grows by one pitch per index
    act.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
    act.forcerange = [-PLATE_FORCE, PLATE_FORCE]
    tray_joint = None
    if g.tray_mode == "continuous":
        tray_joint = "machine/tray_spin"
        spec.joint(tray_joint).armature = PLATE_ARMATURE
        tray = spec.add_actuator(name="machine/tray_drive", target=tray_joint, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        tray.set_to_velocity(kv=TRAY_KV)
        tray.ctrllimited = mujoco.mjtLimited.mjLIMITED_FALSE
        tray.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
        tray.forcerange = [-PLATE_FORCE, PLATE_FORCE]
    return tray_joint


def _add_cameras(spec: mujoco.MjSpec, task_cfg: ArtichokeTaskConfig, info_to_world) -> dict[str, tuple[int, int]]:
    pt = task_cfg.geom.plate_top
    res = {}
    for name, (eye, look, wh, fovy, up) in CAMERAS.items():
        e = info_to_world(np.array([eye[0], eye[1], pt + eye[2]]))
        t = info_to_world(np.array([look[0], look[1], pt + look[2]]))
        res[name] = add_camera(spec, name, e, t, wh, fovy, up)
    return res


# --------------------------------------------------------------------------- build


def build_model(
    task_cfg: ArtichokeTaskConfig,
    seed: int = 0,
    robot: Embodiment | None = None,
    robot_rest: Mapping[str, float] | None = None,
    *,
    park: np.ndarray,
    timestep: float,
) -> tuple[mujoco.MjModel, SceneModel]:
    """Compile the scene: floor, peeler, robot station, artichoke pool (parked), cameras, robot.

    ``robot`` is mounted on the station at :func:`robot_mount_pose` with
    ``embodiments.build.attach_robot`` (its root at station ⊕ ``robot.mount``); the bodies, joints
    and keyframes it adds are recorded. ``robot_rest`` (fully qualified joint -> q, e.g.
    :func:`rest_pose`) is the robot's pose at reset; without it, the servo joints rest at a
    ``home`` keyframe the robot brought, else at ``qpos0``. Use :func:`set_robot_rest`,
    :func:`robot_contacts` and :func:`robot_self_contacts` to apply and check it: a rest pose
    must touch neither the machine, the table, the floor nor the robot itself.

    The model is deterministic given ``task_cfg``: artichoke shapes come from
    ``cfg.artichoke.shape_seed``; the task adapter handles episode randomness (initial heap,
    supply). ``seed`` is recorded in :class:`SceneModel` only.
    The caller supplies parked positions; process initialization and judging stay in the task.
    """
    lay = task_cfg.layout
    machine_pos = np.array([lay.station_x_local, lay.station_y_local, task_cfg.floor_z])
    machine_yaw = math.pi
    station_pos, station_quat = robot_mount_pose(task_cfg, robot)
    park = check_park(park, task_cfg.artichoke.n_pool, "object")
    check_timestep(timestep)

    spec = mujoco.MjSpec()
    spec.modelname = "artichoke_loading"
    setup_world(spec, task_cfg.floor_z, timestep, SOLVER)
    # the standard room around the cell (fixtures.room), processing-plant finish
    attach_file(spec, room_asset(model_dir=SCENE["fixtures"]["room"]), "room/", (0.0, 0.0, task_cfg.floor_z))
    tray_joint = _add_machine(spec, task_cfg, machine_pos, machine_yaw)
    shapes, masses, sleep_lengths = _add_artichokes(spec, task_cfg, park)

    camera_res = _add_cameras(spec, task_cfg, lambda p: _rot_z(machine_yaw) @ p + machine_pos)
    station_top_half = attach_station(
        spec, task_cfg.layout, station_pos, station_quat, SCENE["fixtures"]["station"], robot
    )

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

    bodies = tuple(f"artichoke_{i:03d}" for i in range(len(shapes)))
    pin_dof_lengths(model, bodies, sleep_lengths)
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
        machine_pos=machine_pos,
        machine_yaw=machine_yaw,
        plate_joint="machine/spin",
        plate_actuator="machine/spin_drive",
        tray_joint=tray_joint,
        artichokes=bodies,
        art_mass=masses,
        shapes=tuple(shapes),
    )
    return model, info


# --------------------------------------------------------------------------- robot rest pose


def rest_pose(emb: Embodiment) -> dict[str, float]:
    """Return the station pose in prefixed YAM joint names."""
    return prefixed_rest_pose(emb, REST_POSES)
