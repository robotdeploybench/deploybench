"""Parts every task work cell shares: lighting and floor, cameras, and the mounted robot.

Task scene composers (``peeler_workcell``) build their own fixtures and
objects and use these helpers for everything that must behave the same on every task: how a robot
card is mounted on the station, gravity-compensated servos, its rest pose and the collision checks.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

import mujoco
import numpy as np

from deploybench.sim.interface import Embodiment, SimBackend


class RobotScene(Protocol):
    """The robot fields of a compiled scene's metadata."""

    robot_bodies: tuple[str, ...]
    robot_servo_joints: tuple[str, ...]
    robot_rest: dict[str, float]


@dataclass(frozen=True)
class MountedRobot:
    """What mounting a card added to the spec (fully qualified names) and where its root stands."""

    pos: np.ndarray
    quat: np.ndarray
    bodies: tuple[str, ...] = ()
    joints: tuple[str, ...] = ()
    home_keys: tuple[str, ...] = ()


def look_at_quat(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Camera orientation (MuJoCo cameras look along -z with +y up)."""
    fwd = target - eye
    fwd /= np.linalg.norm(fwd)
    x = np.cross(fwd, up)
    x /= np.linalg.norm(x)
    y = np.cross(x, fwd)
    quat = np.empty(4)
    mujoco.mju_mat2Quat(quat, np.column_stack([x, y, -fwd]).ravel())
    return quat


@dataclass(frozen=True)
class FloorStyle:
    """A task's own floor: a painted image on the shared floor material (artistic).

    ``name`` is the texture name; ``texrepeat`` repeats per metre when the material is uniform;
    ``texuniform`` and ``reflectance`` replace the shared material's values when given.
    """

    name: str
    png: str
    texrepeat: tuple[float, float]
    texuniform: bool | None = None
    reflectance: float | None = None


def setup_lights_and_floor(spec: mujoco.MjSpec, floor_z: float, floor: FloorStyle | None = None) -> None:
    """Offscreen buffer, plant-like diffuse light, sky and the floor.

    The default floor is the speckled brown epoxy of the peeler plant; ``floor`` swaps in a task's own
    painted image (the shared material, geom and friction stay).
    """
    # rendering: plant-like diffuse light (high ambient, two soft directional lights), large offscreen buffer
    vis = spec.visual
    vis.global_.offwidth, vis.global_.offheight = 1920, 1440
    vis.quality.shadowsize = 8192
    # the shadow map covers extent x shadowclip: the 6 m floor plane made extent 12 m and the shadows coarse
    # blocks, so the extent is fixed to the work cell (visual only; no physics reads it)
    spec.stat.extent = 1.0
    vis.map.shadowclip = 1.5
    vis.map.znear, vis.map.zfar = 0.005, 60.0
    vis.headlight.ambient = [0.30, 0.30, 0.30]
    vis.headlight.diffuse = [0.24, 0.24, 0.24]
    vis.headlight.specular = [0.12, 0.12, 0.12]
    spec.add_texture(
        name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.62, 0.62, 0.60], rgb2=[0.38, 0.38, 0.37], width=256, height=256,
    )  # fmt: skip
    # near-neutral ceiling key light, cooler fill, and a low glancing light that gives the metal its highlights
    for direction, diffuse, specular, shadow in (
        ((0.25, 0.35, -1.0), (0.51, 0.51, 0.49), 0.25, True),
        ((-0.6, -0.3, -0.7), (0.17, 0.18, 0.20), 0.15, False),
        ((0.9, -0.15, -0.45), (0.14, 0.14, 0.13), 0.45, False),
    ):
        d = np.asarray(direction) / np.linalg.norm(direction)
        spec.worldbody.add_light(
            type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
            pos=-3.0 * d + np.array([0.6, 0.0, 0.0]),
            dir=d,
            diffuse=list(diffuse),
            specular=[specular] * 3,
            castshadow=shadow,
        )
    # wet epoxy plant floor: same base colour as before, speckled (the video used does not show the floor)
    if floor is None:
        texture = "floor"
        spec.add_texture(
            name=texture, type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
            mark=mujoco.mjtMark.mjMARK_RANDOM, rgb1=[0.46, 0.27, 0.11], markrgb=[0.27, 0.18, 0.10], random=0.16,
            width=512, height=512,
        )  # fmt: skip
    else:
        texture = floor.name
        spec.add_texture(name=texture, type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(floor.png))
    material = spec.add_material(
        name="floor", rgba=[1.0, 1.0, 1.0, 1.0], reflectance=0.05, specular=0.4, shininess=0.6, texrepeat=[2.0, 2.0]
    )
    material.textures[int(mujoco.mjtTextureRole.mjTEXROLE_RGB)] = texture
    material.texuniform = True
    if floor is not None:
        material.texrepeat = list(floor.texrepeat)
        if floor.texuniform is not None:
            material.texuniform = floor.texuniform
        if floor.reflectance is not None:
            material.reflectance = floor.reflectance
    spec.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[6.0, 6.0, 0.05],
        pos=[0.0, 0.0, floor_z],
        material="floor",
        friction=[0.8, 0.005, 0.0001],
    )


def _add_yam_mount_bolts(spec: mujoco.MjSpec, robot: Embodiment) -> None:
    """Seat the fasteners in the exposed through-holes of each YAM base plate."""
    from deploybench.tasks.common.assets.mount_fasteners import add_socket_head

    # Menagerie's model2 mesh has a 10 mm plate whose upper face is z=0 in the arm frame.
    for arm in robot.arms:
        base = spec.body(f"{robot.prefix}{arm.name}/arm")
        for i, x in enumerate((-0.020, 0.020)):
            for j, y in enumerate((-0.090, -0.050, 0.050, 0.090)):
                add_socket_head(base, f"{base.name}_mount_bolt_{i}_{j}", (x, y, 0.0), radius=0.005, height=0.005)


def mount_robot(
    spec: mujoco.MjSpec, robot: Embodiment | None, station_pos: np.ndarray, station_quat: np.ndarray
) -> MountedRobot:
    """Attach a robot card to the station (nothing for ``None``), with gravity-compensated arms."""
    if robot is None:
        return MountedRobot(station_pos, station_quat)
    from deploybench.embodiments.build import attach_robot, card_root_pose
    from deploybench.embodiments.catalog import I2RT_YAM_BIMANUAL

    bodies0 = {b.name for b in spec.bodies}
    joints0 = {j.name for j in spec.joints}
    keys0 = {k.name for k in spec.keys}
    attach_robot(spec, robot, station_pos, station_quat)
    if robot.id == I2RT_YAM_BIMANUAL.id:
        _add_yam_mount_bolts(spec, robot)
    pos, quat = card_root_pose(robot, station_pos, station_quat)
    bodies = tuple(b.name for b in spec.bodies if b.name not in bodies0)
    # Position servos with gravity compensation, as the arms' own controllers do. It must be set
    # before compiling: MuJoCo only applies body_gravcomp when the compiled model counts it.
    for b in spec.bodies:
        if b.name in bodies:
            b.gravcomp = 1.0
    joints = tuple(
        j.name
        for j in spec.joints
        if j.name not in joints0 and j.type in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE)
    )
    home_keys = tuple(k.name for k in spec.keys if k.name not in keys0 and k.name.split("/")[-1] == "home")
    return MountedRobot(pos, quat, bodies, joints, home_keys)


def add_robot_cameras(model: mujoco.MjModel, camera_res: dict[str, tuple[int, int]]) -> None:
    """List body-mounted sensors supplied by the robot asset (e.g. the two YAM D405s)."""
    for index in range(model.ncam):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, index)
        if name is not None and name not in camera_res:
            width, height = (int(x) for x in model.cam_resolution[index])
            camera_res[name] = (width, height) if min(width, height) > 1 else (640, 480)


def resolve_rest(
    model: mujoco.MjModel, mounted: MountedRobot, robot_rest: Mapping[str, float] | None
) -> tuple[tuple[str, ...], dict[str, float]]:
    """The robot's position-servo joints and its pose at reset (``robot_rest`` over home / qpos0)."""
    servo_joints = tuple(j for j in mounted.joints if _has_position_servo(model, model.joint(j).id))
    key = model.key(mounted.home_keys[0]).qpos if mounted.home_keys else model.qpos0
    rest = {j: float(key[model.jnt_qposadr[model.joint(j).id]]) for j in servo_joints}
    if robot_rest is not None:
        unknown = set(robot_rest) - set(mounted.joints)
        if unknown:
            raise KeyError(f"robot_rest names joints the robot does not have: {sorted(unknown)}")
        rest.update({k: float(v) for k, v in robot_rest.items()})
    return servo_joints, rest


def _has_position_servo(model: mujoco.MjModel, joint_id: int) -> bool:
    for a in range(model.nu):
        if (
            model.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT
            and model.actuator_trnid[a, 0] == joint_id
            and model.actuator_biastype[a] == mujoco.mjtBias.mjBIAS_AFFINE
            and model.actuator_biasprm[a, 1] < 0
        ):
            return True
    return False


def prefixed_rest_pose(emb: Embodiment, rest_poses: Mapping[str, Mapping[str, float]]) -> dict[str, float]:
    """A task's rest pose for an embodiment (prefixed joint names), else the Menagerie home."""
    q = rest_poses.get(emb.id)
    if q is None:
        from deploybench.embodiments import home_qpos

        q = home_qpos(emb)
    return {emb.prefix + j: float(v) for j, v in q.items()}


def set_robot_rest(backend: SimBackend, info: RobotScene) -> None:
    """Put the robot in its rest pose and hold it there (joint states, then servo targets).

    Call it before the task process resets, so the scene settles around a robot at rest.
    """
    for j, q in info.robot_rest.items():
        backend.set_joint_state(j, q, 0.0)
    servo = [j for j in info.robot_rest if j in info.robot_servo_joints]
    if servo:
        backend.set_robot_joint_targets(servo, np.array([info.robot_rest[j] for j in servo]))


def robot_contacts(backend: SimBackend, info: RobotScene) -> list[tuple[str, str]]:
    """Contacts between a robot body and anything that is not the robot (empty when collision-free)."""
    rb = set(info.robot_bodies)
    return [p for p in backend.contacts() if (p[0] in rb) != (p[1] in rb)]


def robot_self_contacts(backend: SimBackend, info: RobotScene) -> list[tuple[str, str]]:
    """Contacts between two robot bodies (empty when the robot does not collide with itself)."""
    rb = set(info.robot_bodies)
    return [p for p in backend.contacts() if p[0] in rb and p[1] in rb]
