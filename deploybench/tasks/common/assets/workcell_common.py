"""The scene-composer parts every task work cell shares, on top of ``robot_workcell``.

A task scene module (``peeler_workcell``, ``packing_workcell``, ``sorting_workcell``,
``camshaft_workcell``) lists its own fixtures and objects; everything that must be the same on
every task lives here: how solver options are applied, the world setup (solver, threads, lights,
floor), the station table, cameras from the blueprint, parked pool bodies, pinned sleep lengths,
the robot mounting and compile sequence, and the common fields of the scene metadata
(:class:`BaseSceneModel`). Repeated pool objects can share visual meshes and textures while
keeping each body and geometry independent.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from deploybench.embodiments.catalog import ALOHA_BIMANUAL, KUKA_PAIR, PANDA_PAIR, UR5E_PAIR
from deploybench.sim.interface import Embodiment
from deploybench.tasks.common.assets.fixtures.robot_table import table_asset
from deploybench.tasks.common.assets.mount_fasteners import add_socket_head
from deploybench.tasks.common.assets.workcell import (
    FloorStyle,
    MountedRobot,
    add_robot_cameras,
    look_at_quat,
    mount_robot,
    resolve_rest,
    setup_lights_and_floor,
)

# Solver family shared by all tasks (implicitfast, elliptic cones, impratio 10: Menagerie's grasping
# setting). A task copies it and overrides what its parts need (noslip, sleeping), see ``SOLVER`` of each scene.
BASE_SOLVER: dict[str, Any] = {
    "integrator": mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
    "cone": mujoco.mjtCone.mjCONE_ELLIPTIC,
    "impratio": 10.0,
    "iterations": 100,
    "ls_iterations": 50,
    "noslip_iterations": 0,
}


def apply_solver(opt, timestep: float, solver: Mapping[str, Any]) -> None:
    """Solver options on an ``MjSpec.option`` or an ``MjModel.opt``.

    ``solver`` keys: integrator, cone, impratio, iterations, ls_iterations, noslip_iterations and,
    when present, ``sleep`` (island sleeping on or off) and ``sleep_tolerance`` (m/s).
    """
    opt.timestep = timestep
    opt.integrator = solver["integrator"]
    opt.cone = solver["cone"]
    opt.impratio = solver["impratio"]
    opt.iterations = solver["iterations"]
    opt.ls_iterations = solver["ls_iterations"]
    opt.noslip_iterations = solver["noslip_iterations"]
    if "sleep_tolerance" in solver:
        opt.sleep_tolerance = solver["sleep_tolerance"]
    if "sleep" in solver:
        sleep = int(mujoco.mjtEnableBit.mjENBL_SLEEP)
        opt.enableflags = (opt.enableflags | sleep) if solver["sleep"] else (opt.enableflags & ~sleep)


def check_timestep(timestep: float) -> None:
    if not np.isfinite(timestep) or timestep <= 0:
        raise ValueError("timestep must be finite and positive")


def check_park(park: Any, n: int, what: str) -> np.ndarray:
    """``park`` as an (n, 3) float array: one finite xyz position per pool object."""
    park = np.asarray(park, dtype=float)
    if park.shape != (n, 3) or not np.isfinite(park).all():
        raise ValueError(f"park must contain one finite xyz position per {what}")
    return park


def setup_world(
    spec: mujoco.MjSpec, floor_z: float, timestep: float, solver: Mapping[str, Any], floor: FloorStyle | None = None
) -> None:
    """Solver, threads, lights, sky and floor of a new spec."""
    apply_solver(spec.option, timestep, solver)
    spec.compiler.usethread = True
    setup_lights_and_floor(spec, floor_z, floor)


def station_pose(robot: Embodiment | None = None, floor_z: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """The work surface defines z=0. A freestanding robot mounts on the floor below it."""
    z = floor_z if robot is not None and robot.extra.get("floor_mounted") else 0.0
    return np.array([0.0, 0.0, z]), np.array([1.0, 0.0, 0.0, 0.0])


def attach_file(
    spec: mujoco.MjSpec, path: str | Path, prefix: str, pos=None, quat=None, **frame_kwargs
) -> mujoco.MjSpec:
    """Attach the MJCF at ``path`` under ``prefix`` in a new world frame at ``pos`` / ``quat``."""
    kwargs: dict[str, Any] = dict(frame_kwargs)
    if pos is not None:
        kwargs["pos"] = list(pos) if not isinstance(pos, np.ndarray) else pos
    if quat is not None:
        kwargs["quat"] = list(quat) if not isinstance(quat, np.ndarray) else quat
    child = mujoco.MjSpec.from_file(str(path))
    spec.attach(child, prefix=prefix, frame=spec.worldbody.add_frame(**kwargs))
    return child


def attach_station(
    spec: mujoco.MjSpec,
    lay,
    pos: np.ndarray,
    quat: np.ndarray,
    model_dir: str,
    robot: Embodiment | None = None,
    *,
    prefix: str = "station/",
    paired: bool = False,
) -> tuple[float, float]:
    """Attach the robot station table (top surface at the station pose); returns its half depth and width."""
    if robot is not None and robot.extra.get("floor_mounted"):
        return (0.0, 0.0)  # no auxiliary deck, the column belongs to the robot MJCF
    if robot is not None and robot.id == ALOHA_BIMANUAL.id:
        raise ValueError(f"{robot.id} requires its own table and cannot mount on a generic station")
    if robot is not None and robot.id in (PANDA_PAIR.id, KUKA_PAIR.id) and not paired:
        name = "Panda" if robot.id == PANDA_PAIR.id else "KUKA"
        raise ValueError(f"The {name} pair requires the two CamshaftTending-v0 tables")
    path = table_asset(lay.table_w, lay.table_d, lay.table_h, lay.table_t, lay.table_front, model_dir=model_dir)
    attach_file(spec, path, prefix, pos, quat)
    if robot is not None and "adapter_half_size" in robot.extra:
        # Fixed plate spans the three profiles. The arm and deck share a static weld.
        hx, hy = robot.extra["adapter_half_size"]
        thickness = robot.mount[0][2]
        plate = spec.worldbody.add_body(name=prefix + "adapter", pos=pos, quat=quat)
        cx = lay.table_front - lay.table_d / 2
        px, py = cx, 0.0
        # Inner slots of the two outer 116 mm planks.
        slots = (-0.091, 0.091)
        if robot.id == KUKA_PAIR.id:
            # Centre each compact plate on its own arm. The far deck is
            # rotated 180 degrees and both bases share the same world y.
            px, py = robot.mount[0][:2]
            if prefix == "station_far/":
                py = -py
            # Rear slot of the first plank and front slot of the middle one.
            slots = (-0.149, 0.029)
        plate.add_geom(
            name=prefix + "plate",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[px, py, thickness / 2],
            size=[hx, hy, thickness / 2],
            rgba=[0.29, 0.33, 0.37, 1],
        )
        # Fastener heads are cosmetic.
        for i, dx in enumerate(slots):
            for j, dy in enumerate((0.015 - hy, hy - 0.015)):
                plate.add_geom(
                    name=f"{prefix}bolt{i}{j}",
                    type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                    pos=[cx + dx, py + dy, thickness + 0.003],
                    size=[0.008, 0.003, 0],
                    contype=0,
                    conaffinity=0,
                    rgba=[0.11, 0.12, 0.14, 1],
                )
        # Flange counterbores in the supplied base meshes, in each deck's local
        # frame. Unlike the four plate bolts above, these fasten the arm itself.
        centers = [(robot.mount[0][0], py)]
        if robot.id == PANDA_PAIR.id:
            rows = ((-0.138, 0.040), (-0.011, 0.080))
            seat, radius, height = 0.0075, 0.0065, 0.009
        elif robot.id == KUKA_PAIR.id:
            rows = ((-0.07637, 0.07637), (0.07637, 0.07637))
            seat, radius, height = 0.013, 0.0075, 0.011
        elif robot.id == UR5E_PAIR.id:
            centers = [(robot.mount[0][0] + x, robot.mount[0][1] + y) for _, (x, y, _), _ in robot.instances]
            rows = ((-0.04667, 0.04667), (0.04667, 0.04667))
            seat, radius, height = 0.0163, 0.0054, 0.0085
        else:
            return lay.table_d / 2, lay.table_w / 2
        for arm, (x, y) in enumerate(centers):
            for row, (dx, offset) in enumerate(rows):
                for col, dy in enumerate((-offset, offset)):
                    add_socket_head(
                        plate,
                        f"{prefix}base_screw_{arm}_{row}{col}",
                        (x + dx, y + dy, thickness + seat),
                        radius=radius,
                        height=height,
                    )
    return lay.table_d / 2, lay.table_w / 2


def add_camera(spec: mujoco.MjSpec, name: str, eye, target, wh: tuple[int, int], fovy: float, up) -> tuple[int, int]:
    """A fixed camera at ``eye`` looking at ``target`` (world coordinates)."""
    e, t = np.asarray(eye, float), np.asarray(target, float)
    cam = spec.worldbody.add_camera(name=name, pos=e, quat=look_at_quat(e, t, np.asarray(up, float)), fovy=fovy)
    cam.resolution = list(wh)
    return wh


def add_cameras(spec: mujoco.MjSpec, cameras: Mapping[str, tuple]) -> dict[str, tuple[int, int]]:
    """Blueprint cameras ``name -> (eye, look, (w, h), fovy, up)`` in world coordinates."""
    return {
        name: add_camera(spec, name, eye, look, wh, fovy, up) for name, (eye, look, wh, fovy, up) in cameras.items()
    }


def _pool_template(child: mujoco.MjSpec) -> mujoco.MjSpec:
    """A local copy for subsequent instances, before any attachment adds a prefix."""
    template = child.copy()
    for texture in list(template.textures):
        template.delete(texture)
    collision = {g.meshname for g in template.geoms if g.contype or g.conaffinity}
    for mesh in list(template.meshes):
        if mesh.name not in collision:
            template.delete(mesh)
    return template


def attach_pool_body(
    spec: mujoco.MjSpec,
    path: str | Path,
    name: str,
    park_pos,
    *,
    visual_sources: dict[Path, tuple[str, mujoco.MjSpec]] | None = None,
) -> None:
    """Attach one free body. Optionally share immutable appearance assets within a single pool.

    Use a fresh ``visual_sources`` per scene. Each instance retains its own material,
    geoms, joints and collision shapes. Repeated copies of the same MJCF can refer
    to the first instance's images and visual meshes instead of compiling them again.
    """
    prefix = f"{name}/"
    source = visual_sources.get(Path(path)) if visual_sources is not None else None
    if source is None:
        child = mujoco.MjSpec.from_file(str(path))
        if visual_sources is not None:
            visual_sources[Path(path)] = (prefix, _pool_template(child))
    else:
        child = source[1].copy()
    child.body("body").pos = park_pos
    spec.attach(child, prefix=prefix, frame=spec.worldbody.add_frame())
    spec.body(f"{name}/body").name = name

    if source is not None:
        # Attach qualifies local names. Redirect only the omitted visual assets.
        first = source[0]
        for material in child.materials:
            for slot, texture in enumerate(material.textures):
                if texture:
                    material.textures[slot] = first + texture.removeprefix(prefix)
        collision = {mesh.name for mesh in child.meshes}
        for geom in child.geoms:
            if geom.meshname and geom.meshname not in collision:
                geom.meshname = first + geom.meshname.removeprefix(prefix)


def sleep_length_of(model_xml: str | Path) -> float | None:
    """The recorded ``sleep_length`` next to a model (``physics.json``), or None for an older cached model."""
    physics = Path(model_xml).with_name("physics.json")
    return json.loads(physics.read_text())["sleep_length"] if physics.is_file() else None


def pin_dof_lengths(model: mujoco.MjModel, bodies: Sequence[str], lengths: Sequence[float | None]) -> None:
    """Keep each free body's sleep test independent of its appearance.

    MuJoCo sizes a body's rotational ``dof_length`` from all its geoms, visual ones included. The value
    of the bare collision shape is recorded in ``physics.json`` next to the model and pinned here, so the
    look of an object can change without touching the dynamics. ``None`` keeps MuJoCo's value.
    """
    for name, length in zip(bodies, lengths, strict=True):
        if length is not None:
            first = int(model.body(name).dofadr[0])
            model.dof_length[first + 3 : first + 6] = length


HARD_PAD_SOLIMP = [0.99, 0.995, 0.0005, 0.5, 2.0]  # contact impedance of the gripper pads (parts must not sink in)
# A firm grip on a heavy part (CamshaftTending: 1.1 kg held by two 14 x 16 mm pads): Menagerie's soft pads let it
# sink in by millimetres, and with hard but critically damped pads it rattles between the jaws (a contact that
# recovers its penetration pushes the finger back out, loses touch, and the squeeze slams it in again), so the
# hard pads are overdamped; and the equality that couples
# the two fingers (one motor drives both on the real gripper) gets the pads' hard impedance, or the fingers drift
# several millimetres apart under the squeeze. The pad contact starts ahead of Menagerie's pad box (a MuJoCo margin
# of 1.2 mm), so a sub-millimetre jolt does not
# break the touch and let the squeeze snap the jaws into the part. Needs a physics step of 5 ms or less (MuJoCo
# clamps the time constant to two steps).
FIRM_PAD_SOLREF = [0.01, 4.0]
FIRM_MARGIN_SCALE = 0.7  # firm grip: the contact margin, in pad half-thicknesses


def dress_grippers(spec: mujoco.MjSpec, *, firm: bool = False) -> None:
    """Visual finish of the two-finger grippers, and hard pads (no geom is added).

    Menagerie's gripper is one flat-black mesh, so its shape is lost on screen: the body gets a satin
    graphite anodised finish and the finger plates a brushed-aluminium one. Nothing is drawn on the
    fingertips. The pads get a hard contact; ``firm`` also overdamps them, moves their contact out by a
    margin and stiffens the finger coupling (see ``FIRM_PAD_SOLREF``).
    """
    for side in ("left", "right"):
        prefix = f"robot/{side}/"
        for name, rgba, specular, shininess in (
            ("black", (0.30, 0.31, 0.325, 1.0), 0.6, 0.45),
            ("steel", (0.52, 0.53, 0.55, 1.0), 0.9, 0.7),
        ):
            try:
                material = spec.material(prefix + name)
            except Exception:  # noqa: BLE001 - the robot card has no such material yet: add it
                material = None
            if material is None:
                material = spec.add_material(name=prefix + name)
            material.rgba = list(rgba)
            material.specular = specular
            material.shininess = shininess
        for finger in ("left_finger", "right_finger"):
            body = spec.body(prefix + finger)
            if body is None:
                continue
            for geom in body.geoms:
                if geom.type == mujoco.mjtGeom.mjGEOM_MESH and geom.group == 2:
                    geom.material = prefix + "steel"
        for pad in ("left_pad", "right_pad"):
            body = spec.body(prefix + pad)
            if body is None:
                continue
            for geom in list(body.geoms):
                if geom.type != mujoco.mjtGeom.mjGEOM_BOX or geom.contype == 0:
                    continue
                geom.solimp = list(HARD_PAD_SOLIMP)  # hard contact: 4 mm parts must not sink into the pads
                half = np.asarray(geom.size[:3])
                if firm:
                    geom.solref = list(FIRM_PAD_SOLREF)
                    geom.margin = float(half[1] * FIRM_MARGIN_SCALE)
        if firm:
            fingers = {prefix + "left_finger", prefix + "right_finger"}
            for eq in spec.equalities:
                if eq.type == mujoco.mjtEq.mjEQ_JOINT and {eq.name1, eq.name2} == fingers:
                    eq.solimp = list(HARD_PAD_SOLIMP)


def compile_with_robot(
    spec: mujoco.MjSpec,
    robot: Embodiment | None,
    robot_rest: Mapping[str, float] | None,
    station_pos: np.ndarray,
    station_quat: np.ndarray,
    timestep: float,
    solver: Mapping[str, Any],
    camera_res: dict[str, tuple[int, int]],
    *,
    gripper_finish: bool = False,
    firm_grip: bool = False,
    before_compile: Callable[[mujoco.MjSpec], None] | None = None,
) -> tuple[mujoco.MjModel, MountedRobot, tuple[str, ...], dict[str, float]]:
    """Mount the robot, compile, re-apply the scene's solver (whatever the robot's MJCF asked for) and
    list the robot's own cameras; returns the model, the mounting, the servo joints and the rest pose.

    ``gripper_finish`` dresses the two-finger grippers (:func:`dress_grippers`); ``firm_grip`` also gives
    them the firm grip of a heavy part (the scene's physics step must be 5 ms or less).

    """
    mounted = mount_robot(spec, robot, station_pos, station_quat)
    if firm_grip and not gripper_finish:
        raise ValueError("firm_grip needs gripper_finish")
    if firm_grip and timestep > 0.005 + 1e-12:
        raise ValueError(f"firm_grip needs a physics step of 5 ms or less, not {timestep}")
    if gripper_finish and robot is not None:
        dress_grippers(spec, firm=firm_grip)
    if before_compile is not None:  # scene mechanisms that carry the mounted robot, e.g. a lift under an arm
        before_compile(spec)
    model = spec.compile()
    apply_solver(model.opt, timestep, solver)
    add_robot_cameras(model, camera_res)
    servo_joints, rest = resolve_rest(model, mounted, robot_rest)
    return model, mounted, servo_joints, rest


@dataclass(frozen=True, eq=False, kw_only=True)
class BaseSceneModel:
    """Names and poses every compiled scene reports (fully qualified names; see ``sim.interface``).

    Task scene models extend it with their own fixtures and pool. All fields are keyword-only.
    """

    dt: float  # physics step of the model (s)
    floor_z: float
    station_pos: np.ndarray  # mounting plane origin, deck or floor (world)
    station_quat: np.ndarray  # wxyz
    station_top_half: tuple[float, float]  # half depth (x) and half width (y) of the table top (zero for floor mounts)
    robot_pos: np.ndarray  # card root, station + Embodiment.mount (world): the frame of the robot's IK
    robot_quat: np.ndarray  # wxyz; without a robot, the station pose
    cameras: tuple[str, ...]
    camera_res: dict[str, tuple[int, int]]  # (width, height) of each camera
    robot_bodies: tuple[str, ...] = ()
    robot_joints: tuple[str, ...] = ()  # 1-dof joints added by the robot
    robot_servo_joints: tuple[str, ...] = ()  # robot joints driven by a position servo
    robot_rest: dict[str, float] = field(default_factory=dict)  # rest pose at reset (joint -> q)
    seed: int = 0


def base_fields(
    model: mujoco.MjModel,
    floor_z: float,
    station_pos: np.ndarray,
    station_quat: np.ndarray,
    station_top_half: tuple[float, float],
    mounted: MountedRobot,
    servo_joints: tuple[str, ...],
    rest: dict[str, float],
    camera_res: dict[str, tuple[int, int]],
    seed: int,
) -> dict[str, Any]:
    """Keyword arguments for the :class:`BaseSceneModel` fields of a freshly compiled scene."""
    return {
        "dt": float(model.opt.timestep),
        "floor_z": floor_z,
        "station_pos": station_pos,
        "station_quat": station_quat,
        "station_top_half": station_top_half,
        "robot_pos": mounted.pos,
        "robot_quat": mounted.quat,
        "cameras": tuple(camera_res),
        "camera_res": camera_res,
        "robot_bodies": mounted.bodies,
        "robot_joints": mounted.joints,
        "robot_servo_joints": servo_joints,
        "robot_rest": rest,
        "seed": seed,
    }
