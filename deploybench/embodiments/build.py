"""Turn embodiment cards into MuJoCo specs.

``robot_spec`` builds the robot alone (arm(s), attached grippers, one TCP site per arm, the
Menagerie actuators) with a single fixed root body and robot-local names; its world frame is the
**card root**;
``attach_robot`` mounts it on a task's robot station under ``Embodiment.prefix``, at the card's
``mount`` pose; ``card_root_pose`` gives that root's world pose (the frame ``sim.ik.ArmIK`` works
in); ``home_qpos`` reads the home pose from the Menagerie keyframe.

Frames: world -> station (the task places it) -> card root (``Embodiment.mount``) -> each copy of
the MJCF (``Embodiment.instances``, identity when there are none).

Menagerie files are untrusted data: only MJCF, meshes and textures are read, nothing from the
checkout is executed. Asset paths are made absolute on load so a spec keeps resolving its meshes
after being attached into a scene with another ``meshdir`` (or saved elsewhere with ``to_xml``).
"""

from __future__ import annotations

import functools
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from pathlib import Path

import mujoco
import numpy as np

from deploybench.embodiments.menagerie import model_path
from deploybench.sim.interface import ArmSpec, Embodiment

# Card root added when a model has several top-level bodies (e.g. two sibling arm bases) or when a card
# places several copies of its MJCF (``Embodiment.instances``).
ROOT_BODY = "base"
# The backend owns the physics step; every other <option> a robot sets (integrator, cone,
# impratio, ...) is adopted by a parent that leaves the MuJoCo default.
_SCENE_OWNED_OPTIONS = frozenset({"timestep"})


def load_menagerie_spec(relative: str, commit: str) -> mujoco.MjSpec:
    """Parse a Menagerie MJCF (``relative`` to the checkout at ``commit``), asset paths made absolute."""
    spec = mujoco.MjSpec.from_file(str(model_path(relative, commit)))
    _absolutize_asset_paths(spec)
    return spec


def robot_spec(emb: Embodiment) -> mujoco.MjSpec:
    """The robot alone, ready to compile or to attach into a scene.

    Grippers are attached at their sites with their card prefixes and a TCP site is added per arm
    (``Embodiment.extra["tcp"]``). Floors, lights, skyboxes, world cameras and keyframes are
    stripped: they belong to the scene, and keyframes no longer match ``qpos`` once the robot is
    attached into a bigger model (use :func:`home_qpos`). The root body is the fixed robot base and
    the robot's world frame is the card-root frame.

    With ``emb.instances``, the root is a new body :data:`ROOT_BODY` and each copy of ``mjcf``,
    with its own attachments, hangs from it at its pose under its prefix (``left/joint1``,
    ``left/gripper/...``). Each copy is stripped before it is attached, so no per-copy keyframe
    (padded with the other copies' ``qpos0``) reaches the model.
    """
    if not emb.instances:
        spec = _model_spec(emb)
    else:
        spec = mujoco.MjSpec()
        spec.modelname = emb.id
        root = spec.worldbody.add_body(name=ROOT_BODY)
        for prefix, pos, quat in emb.instances:
            copy = _model_spec(emb)
            _merge_options(spec, copy)
            frame = root.add_frame(pos=[float(x) for x in pos], quat=[float(x) for x in quat])
            spec.attach(copy, prefix=prefix, frame=frame)
    for arm in emb.arms:
        _add_tcp_site(spec, emb, arm)
    return spec


def card_root_pose(
    emb: Embodiment,
    station_pos: Sequence[float] = (0.0, 0.0, 0.0),
    station_quat: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
) -> tuple[np.ndarray, np.ndarray]:
    """World pose ``(pos, quat wxyz)`` of the card root for a station at ``station_pos``/``station_quat``.

    This is station ⊕ ``emb.mount``: where :func:`attach_robot` puts the root, and the frame
    ``sim.ik.ArmIK`` targets are expressed in (convert world targets with its inverse).
    """
    s_quat = _unit_quat(station_quat)
    m_pos, m_quat = emb.mount
    pos = np.zeros(3)
    mujoco.mju_rotVecQuat(pos, np.asarray(m_pos, dtype=float), s_quat)
    quat = np.zeros(4)
    mujoco.mju_mulQuat(quat, s_quat, _unit_quat(m_quat))
    return pos + np.asarray(station_pos, dtype=float), quat / np.linalg.norm(quat)


def attach_robot(
    scene_spec: mujoco.MjSpec,
    emb: Embodiment,
    pos: Sequence[float] = (0.0, 0.0, 0.0),
    quat: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
) -> None:
    """Mount ``robot_spec(emb)`` on a robot station at ``pos``/``quat`` (wxyz, world), names under ``emb.prefix``.

    ``pos``/``quat`` is the **station** pose (origin on the mounting plane, +x towards the
    machine, z up); the card root goes at station ⊕ ``emb.mount`` (:func:`card_root_pose`), so
    every card stands where its own card puts it on the same table.

    The robot's solver options (e.g. Menagerie's implicitfast integrator, elliptic cones,
    impratio 10) fill the scene options the scene leaves at the MuJoCo default; an option the scene
    sets itself wins silently.
    """
    robot = robot_spec(emb)
    _merge_options(scene_spec, robot)
    root_pos, root_quat = card_root_pose(emb, pos, quat)
    frame = scene_spec.worldbody.add_frame(pos=root_pos.tolist(), quat=root_quat.tolist())
    scene_spec.attach(robot, prefix=emb.prefix, frame=frame)


def home_qpos(emb: Embodiment) -> dict[str, float]:
    """Home joint positions ``{robot-local joint: value}`` from the Menagerie keyframe ``extra["home_key"]``.

    A model without a keyframe gives the pose explicitly as ``extra["home_pose"]`` (``{joint: value}``).

    Covers every hinge/slide joint of the card's main MJCF
    (arms and built-in grippers, at the keyframe's value: the YAM's is closed), for every copy in ``emb.instances`` (names with the
    copy's prefix). Joints of attached grippers are not in that keyframe and stay at their
    reference ``qpos0`` (open).
    """
    if "home_pose" in emb.extra:  # models without a keyframe: the card states the pose itself
        joints = tuple((name, float(value)) for name, value in emb.extra["home_pose"].items())
    else:
        joints = _keyframe_joints(emb.mjcf, emb.extra.get("home_key", "home"), emb.menagerie_commit)
    prefixes = [prefix for prefix, _, _ in emb.instances] or [""]
    return {prefix + name: value for prefix in prefixes for name, value in joints}


def _model_spec(emb: Embodiment) -> mujoco.MjSpec:
    """One copy of ``emb.mjcf`` with its attachments, scene elements stripped, under a single root body."""
    spec = load_menagerie_spec(emb.mjcf, emb.menagerie_commit)
    _strip_scene_elements(spec)
    if len(spec.worldbody.bodies) != 1:
        spec = _wrap_in_root_body(spec, ROOT_BODY)
    for name, quat in emb.extra.get("camera_quats", {}).items():
        spec.camera(name).quat = _unit_quat(quat)
    # Per-joint controller tuning belongs to the arm, never to an attached tool.
    for name, (kp, kv) in emb.extra.get("position_servos", {}).items():
        spec.actuator(name).set_to_position(kp=kp, kv=kv)
    for mjcf, site_name, prefix in emb.attachments:
        site = spec.site(site_name)
        if site is None:
            raise ValueError(f"{emb.id}: attachment site {site_name!r} not found in {emb.mjcf}")
        child = load_menagerie_spec(mjcf, emb.menagerie_commit)
        _strip_scene_elements(child)
        _merge_options(spec, child)
        spec.attach(child, prefix=prefix, site=site)
    return spec


def _unit_quat(quat: Sequence[float]) -> np.ndarray:
    q = np.asarray(quat, dtype=float)
    n = np.linalg.norm(q)
    if q.shape != (4,) or not n > 0:
        raise ValueError(f"not a quaternion (wxyz): {quat!r}")
    return q / n


@functools.cache
def _keyframe_joints(mjcf: str, key: str, commit: str) -> tuple[tuple[str, float], ...]:
    model = load_menagerie_spec(mjcf, commit).compile()
    names = [model.key(i).name for i in range(model.nkey)]
    if key not in names:
        raise KeyError(f"keyframe {key!r} not in {mjcf} (has: {names})")
    qpos = model.key(key).qpos
    scalar = (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
    out = []
    for j in range(model.njnt):
        if int(model.jnt_type[j]) in scalar:
            out.append((model.joint(j).name, float(qpos[model.jnt_qposadr[j]])))
    return tuple(out)


def _absolutize_asset_paths(spec: mujoco.MjSpec) -> None:
    root = Path(spec.modelfiledir)
    meshdir = root / spec.meshdir  # meshes, height fields and skins resolve against meshdir
    texturedir = root / spec.texturedir
    for el in (*spec.meshes, *spec.hfields, *spec.skins):
        if el.file:
            el.file = str(meshdir / el.file)
    for tex in spec.textures:
        if tex.file:
            tex.file = str(texturedir / tex.file)
        if any(tex.cubefiles):
            tex.cubefiles = [str(texturedir / f) if f else "" for f in tex.cubefiles]
    spec.meshdir = ""
    spec.texturedir = ""


def _strip_scene_elements(spec: mujoco.MjSpec) -> None:
    for key in list(spec.keys):
        spec.delete(key)
    spec.nkey = 0
    for light in list(spec.lights):
        spec.delete(light)
    for tex in list(spec.textures):
        if tex.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX:
            spec.delete(tex)
    for geom in list(spec.worldbody.geoms):  # floors / ground planes
        spec.delete(geom)
    for cam in list(spec.worldbody.cameras):  # scene viewpoints; body-mounted cameras stay
        spec.delete(cam)


def _wrap_in_root_body(spec: mujoco.MjSpec, name: str) -> mujoco.MjSpec:
    """Put all top-level bodies under one fixed body ``name``, keeping every other name unchanged.

    MjSpec cannot move a body within one spec, and attaching with an empty prefix makes MuJoCo
    warn that the result may not save, so the tree is rewrapped at the XML level (asset paths are
    absolute already). The round trip moves geometry by < 1e-7 m.
    """
    if spec.body(name) is not None:
        raise ValueError(f"cannot add root body {name!r}: the model already has one")
    spec.compile()  # to_xml needs a compiled spec
    root = ET.fromstring(spec.to_xml())
    worldbody = root.find("worldbody")
    wrapper = ET.Element("body", {"name": name})
    for child in list(worldbody):
        if child.tag in ("body", "frame"):
            worldbody.remove(child)
            wrapper.append(child)
    worldbody.insert(0, wrapper)
    return mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))


def _merge_options(parent: mujoco.MjSpec, child: mujoco.MjSpec) -> None:
    """Resolve <option> conflicts before ``parent.attach(child)`` instead of MuJoCo warning at compile.

    Like MuJoCo's merge policy: the parent adopts a child's value where it still has the default;
    where the parent set its own value, the child's is overwritten so the parent's wins quietly.
    """
    default = mujoco.MjSpec().option
    for name in dir(default):
        if name.startswith("_") or callable(getattr(default, name)):
            continue
        p, c, d = getattr(parent.option, name), getattr(child.option, name), getattr(default, name)
        if np.array_equal(p, c):
            continue
        if np.array_equal(p, d) and name not in _SCENE_OWNED_OPTIONS:
            setattr(parent.option, name, c)
        else:
            setattr(child.option, name, p)


def _add_tcp_site(spec: mujoco.MjSpec, emb: Embodiment, arm: ArmSpec) -> None:
    try:
        parent, pos, quat = emb.extra["tcp"][arm.name]
    except KeyError:
        raise ValueError(f"{emb.id}: no extra['tcp'] entry for arm {arm.name!r}") from None
    body = spec.body(parent)
    if body is None:
        raise ValueError(f"{emb.id}: TCP parent body {parent!r} of arm {arm.name!r} not found")
    if spec.site(arm.tcp_site) is not None:
        raise ValueError(f"{emb.id}: site {arm.tcp_site!r} already exists")
    if parent.endswith("gripper/base"):
        # Virtual eye on the side of a 2F-85, looking past the housing toward both pads.
        body.add_camera(name=f"{arm.name}/wrist_cam", pos=[0.075, 0, 0.025], xyaxes=[0, 1, 0, 0.85, 0, 0.53], fovy=74)
    body.add_site(
        name=arm.tcp_site,
        pos=list(pos),
        quat=list(quat),
        size=[0.006, 0.006, 0.006],
        group=5,  # hidden in the default viewer groups, like Menagerie's own sites
        rgba=[1.0, 0.2, 0.2, 0.6],
    )
