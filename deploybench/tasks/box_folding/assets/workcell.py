"""BoxFolding-v0 work cell, composed with ``mujoco.MjSpec`` on the shared pieces of ``workcell_common``.

The scene holds only what the task needs: the floor, the butcher-block bench
(``assets/data/fixtures/box_folding_bench``), the T-slot frame of Menagerie's ALOHA scene (visual only, by
reference, :mod:`deploybench.tasks.box_folding.assets.aloha_frame`), the pool of free bodies (the blank) and the robot.
Layout, cameras and rest poses come from the JSON scene blueprint ``assets/data/scenes/box_folding``. Process logic
(placing the blank, judging the fold) lives in :mod:`deploybench.tasks.box_folding.dynamics`; this module only builds
the model and resolves the names and poses the process needs.

World frame: origin at the centre of the bench top (z = 0, the top of Menagerie's ALOHA table), ``+x`` along the long
side (the two ALOHA arm bases face each other along it, left arm at x = -0.469), ``+y`` across (away from the front
camera), ``z`` up; the floor is at ``cfg.floor_z`` = -table_h.

Robots: ``aloha_bimanual`` brings its own geometry (arms on the bench, the frame around it) and the card root is the
world origin. YAM stands on the same bench with opposed bases facing the blank.

Physics: dt = 0.005 s, the shared solver family (implicitfast, elliptic cones, impratio 10) with noslip iterations so
a sheet pinched by a parallel jaw does not creep, and sleep islands for bodies at rest.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

import mujoco
import numpy as np

from deploybench.sim.interface import Embodiment
from deploybench.tasks.box_folding.assets.aloha_frame import attach_aloha_frame
from deploybench.tasks.box_folding.assets.blueprint import CAMERAS, REST_POSES, SCENE
from deploybench.tasks.box_folding.assets.box_folding_fixture import MOUNT_COLOURS, fixture_asset
from deploybench.tasks.box_folding.assets.box_folding_jig import jig_asset, pick_z
from deploybench.tasks.box_folding.assets.box_folding_workshop import workshop_asset
from deploybench.tasks.box_folding.assets.folding_box import FOLLOWERS, HINGES, PANELS, box_asset
from deploybench.tasks.common.assets.mount_fasteners import add_socket_head
from deploybench.tasks.common.assets.workcell import (
    prefixed_rest_pose,
    robot_contacts,
    robot_self_contacts,
    set_robot_rest,
)
from deploybench.tasks.common.assets.workcell_common import (
    BASE_SOLVER,
    FIRM_PAD_SOLREF,
    HARD_PAD_SOLIMP,
    BaseSceneModel,
    FloorStyle,
    add_cameras,
    attach_file,
    base_fields,
    compile_with_robot,
    pin_dof_lengths,
    setup_world,
    station_pose,
)

if TYPE_CHECKING:
    from deploybench.tasks.box_folding.config import BoxFoldingConfig

__all__ = [
    "CAMERAS",
    "REST_POSES",
    "SOLVER",
    "BOX",
    "SceneModel",
    "build_model",
    "folding_mount",
    "rest_pose",
    "robot_contacts",
    "robot_mount_pose",
    "robot_self_contacts",
    "set_robot_rest",
]

SOLVER = {**BASE_SOLVER, "noslip_iterations": 10, "sleep": True, "sleep_tolerance": 5e-3}


BOX = "blank/body"  # the floor body of the folding box (free joint ``blank/free``); the other bodies, creases and locks are ``blank/fbox_...``
PARK_POS = np.array([0.0, 0.0, -0.6])  # a removed box waits here: hidden, below the bench top (the legs do not collide)
PREFIX = "blank/fbox"  # the box model's name ``fbox`` under the attach prefix ``blank/``


@dataclass(frozen=True, eq=False)
class SceneModel(BaseSceneModel):
    """Names and poses of the compiled scene (fully qualified names; see ``sim.interface``)."""

    box: str  # the floor body (free joint ``blank/free``)
    panels: tuple[str, ...]  # body of every panel, floor first (``PANELS`` order)
    creases: tuple[str, ...]  # hinge joint of every crease (``HINGES`` order)
    locks: tuple[str, ...]  # snap-lock equality of every crease (``HINGES`` order)
    blank_pos: np.ndarray  # where a new blank is put: on the bench top, or on the feeder's forks (jig setup)
    box_mass: float
    park_pos: np.ndarray  # where a removed box waits, hidden, below the bench
    leaves: tuple[str, ...]  # bodies of the box's corner flaps and side leaves, hidden with the panels
    sides: tuple  # per side wall: names of its ridge and inner leaf (see ``process.ProcessBindings.sides``)


def folding_mount(robot: Embodiment, *, jig: bool = False) -> Embodiment:
    """Use the same opposed bases for scene assembly and the isolated arm IK model."""
    if robot.id != "i2rt_yam_bimanual":
        return robot
    # For a jig cycle both hands must reach the rear feeder and front rollers.
    mount = SCENE["yam_jig_mount" if jig else "yam_mount"]
    x = mount["half_spacing_m"]
    return replace(
        robot,
        mount=((0.0, mount["y_m"], mount["base_height_m"]), (1.0, 0.0, 0.0, 0.0)),
        instances=(
            ("left/", (-x, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)),
            ("right/", (x, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)),
        ),
    )


def robot_mount_pose(task_cfg: BoxFoldingConfig, robot: Embodiment | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Both robots mount directly on the bench."""
    if robot is not None and robot.id not in ("aloha_bimanual", "i2rt_yam_bimanual"):
        raise ValueError("BoxFolding-v0 supports only aloha_bimanual and i2rt_yam_bimanual")
    return station_pose()


def rest_pose(emb: Embodiment) -> dict[str, float]:
    """The task's rest pose for an embodiment (prefixed joint names): REST_POSES, else Menagerie home."""
    return prefixed_rest_pose(emb, REST_POSES)


PAD_TORSION = 0.01  # m: torsional friction coefficient of the finger pads (a patch of about 1 cm radius)


def firm_fingers(model: mujoco.MjModel) -> None:
    """Hard, overdamped contact on ALOHA fingers or YAM pads (a 15 g floor must not slide under a push, nor a pad sink in).

    The same impedance and time constant the other tasks give their gripper pads (``workcell_common.HARD_PAD_SOLIMP``,
    ``FIRM_PAD_SOLREF``; needs a physics step of 5 ms or less). Only the colliding geoms of the four finger links.

    Torsional friction (``condim`` 4, ``PAD_TORSION`` = 1 cm, the radius of a rubber pad's contact patch): the pad hulls
    meet a board in a point or two, and with point contacts only (condim 3) a pinched blank turns about the closing axis
    like a pendulum under its own weight (measured: 15-30 degrees of sag within a second, a held box swinging 8 cm). A
    real pad touches over a patch and resists that turning. It adds no force along the closing axis and changes nothing
    in a push or a slide.
    """
    for b in range(model.nbody):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or ""
        if not name.endswith(("left_finger_link", "right_finger_link", "/left_pad", "/right_pad")):
            continue
        for g in range(model.body_geomadr[b], model.body_geomadr[b] + model.body_geomnum[b]):
            if model.geom_contype[g] or model.geom_conaffinity[g]:
                model.geom_solimp[g] = HARD_PAD_SOLIMP
                model.geom_solref[g] = FIRM_PAD_SOLREF
                model.geom_condim[g] = 4  # torsional friction: a rubber pad's contact patch resists turning
                model.geom_friction[g][1] = PAD_TORSION


def workshop_light(spec: mujoco.MjSpec) -> None:
    """Rake across the board from just behind so the overhead rail shadows fall in front of the task."""
    spec.visual.headlight.ambient = [0.45, 0.45, 0.46]
    spec.visual.headlight.diffuse = [0.26, 0.26, 0.26]
    for light in spec.worldbody.lights:
        if light.castshadow:
            light.diffuse = [0.24, 0.22, 0.20]
            direction = np.array([0.04, -0.12, -1.0])
        elif light.dir[0] < 0:
            light.diffuse = [0.16, 0.17, 0.19]
            direction = np.array([-0.72, 0.58, -0.60])
        else:
            light.diffuse = [0.15, 0.14, 0.13]
            direction = np.array([0.93, 0.31, -0.41])
        light.dir = direction / np.linalg.norm(direction)
        light.pos = -3.0 * light.dir + np.array([0.0, -0.1, 0.0])


def _attach_mounts(spec: mujoco.MjSpec, directory: Path) -> None:
    """Static accessories matching only the ALOHA frame. Leave robot bodies and contact masks alone."""
    for key, colour in MOUNT_COLOURS.items():
        name = f"bench/{key}"
        spec.add_mesh(name=name, file=str(directory / f"{key}.obj"))
        spec.add_material(name=name, rgba=colour, specular=0.45, shininess=0.4)
        spec.worldbody.add_geom(
            name=name,
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=name,
            material=name,
            group=1,
            contype=0,
            conaffinity=0,
            density=0,
        )

    for side, sign in (("left", -1), ("right", 1)):
        # The plate mesh already has two inner screws. Its 14 mm outer ears
        # flank the electronics housing directly above the outer extrusion.
        for end, y in (("front", -0.067), ("rear", 0.029)):
            add_socket_head(
                spec.worldbody, f"bench/{side}_plate_{end}", (sign * 0.600, y, 0.029), radius=0.0047, height=0.006
            )
        # Anchor the inner T-slot to the wood on either side of the plate.
        # The outer extrusion runs along the edge of the tabletop.
        for end, y in (("front", -0.248), ("rear", 0.238)):
            add_socket_head(spec.worldbody, f"bench/{side}_rail_{end}", (sign * 0.430, y, 0.020), radius=0.0065)


def build_model(
    task_cfg: BoxFoldingConfig,
    seed: int = 0,
    robot: Embodiment | None = None,
    robot_rest: Mapping[str, float] | None = None,
    *,
    timestep: float,
) -> tuple[mujoco.MjModel, SceneModel]:
    """Compile the scene: floor, bench, frame, the folding box, cameras, robot.

    The model is deterministic given ``task_cfg``; episode randomness (the blank's pose) belongs to the task process.
    """
    lay = task_cfg.layout
    station_pos, station_quat = robot_mount_pose(task_cfg, robot)

    spec = mujoco.MjSpec()
    spec.modelname = "box_folding"
    workshop = workshop_asset(model_dir=SCENE["fixtures"]["workshop"], floor_z=task_cfg.floor_z)
    # the workshop's concrete floor (artistic) in place of the shared floor image: one tile is 2 m
    setup_world(
        spec,
        task_cfg.floor_z,
        timestep,
        SOLVER,
        FloorStyle("floor_concrete", str(workshop.parent / "tex_floor.png"), (0.5, 0.5)),
    )
    workshop_light(spec)
    bench = fixture_asset(
        lay.bench_length, lay.bench_width, lay.bench_t, lay.table_h, model_dir=SCENE["fixtures"]["bench"]
    )
    attach_file(spec, bench, "bench/")
    attach_file(spec, workshop, "workshop/")  # visual only: shelving, cartons, drums and tool case
    blank_pos = np.array([lay.blank_x, lay.blank_y, 0.0])
    if task_cfg.jig.enabled:  # the tool-assisted setup: folding jig and blank feeder, both solid
        jig = task_cfg.jig_parameters()
        attach_file(spec, jig_asset(jig, model_dir=SCENE["fixtures"]["jig"]), "jig/")
        blank_pos = np.array([lay.feed_x, lay.feed_y, pick_z(jig)])  # a new blank lies on the feeder's forks
    if robot is not None:
        robot = folding_mount(robot, jig=task_cfg.jig.enabled)
    if robot is not None and robot.id == "aloha_bimanual":
        attach_aloha_frame(spec)
        _attach_mounts(spec, bench.parent)
    box_path = box_asset(task_cfg.box, model_dir=SCENE["objects"]["blank"])
    blank = mujoco.MjSpec.from_file(str(box_path))
    blank.body("body").pos = PARK_POS  # the box starts parked below the bench; the process places it at reset
    spec.attach(blank, prefix="blank/", frame=spec.worldbody.add_frame())
    cameras = CAMERAS
    if task_cfg.jig.enabled and robot is not None and robot.id == "i2rt_yam_bimanual":
        # Keep the entire blank on the rear feeder in the overhead image at reset.
        eye, look, *intrinsics = CAMERAS["top"]
        y = SCENE["yam_jig_mount"]["top_y_m"]
        cameras = {**CAMERAS, "top": ((eye[0], y, eye[2]), (look[0], y, look[2]), *intrinsics)}
    camera_res = add_cameras(spec, cameras)
    station_top_half = (lay.bench_length / 2, lay.bench_width / 2)
    model, mounted, servo_joints, rest = compile_with_robot(
        spec,
        robot,
        robot_rest,
        station_pos,
        station_quat,
        timestep,
        SOLVER,
        camera_res,
    )
    if robot is not None:
        firm_fingers(model)
    if robot is not None and robot.id == "aloha_bimanual":
        # Satin powder coat with wider highlights on the servo housings.
        black = model.mat(f"{robot.prefix}black")
        black.rgba[:] = [0.19, 0.195, 0.21, 1]
        black.shininess[:] = 0.16
    physics = json.loads(box_path.with_name("physics.json").read_text())
    pin_dof_lengths(model, [BOX], [physics["sleep_length"]])
    for joint, length in physics["hinge_lengths"].items():
        model.dof_length[model.joint(f"blank/{joint}").dofadr[0]] = length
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
        box=BOX,
        panels=tuple(BOX if p == "floor" else f"{PREFIX}_{p}" for p in PANELS),
        creases=tuple(f"{PREFIX}_j_{h}" for h in HINGES),
        locks=tuple(f"{PREFIX}_lock_{h}" for h in HINGES),
        blank_pos=blank_pos,
        box_mass=task_cfg.box.total_mass,
        park_pos=PARK_POS.copy(),
        leaves=tuple(f"{PREFIX}_{k}" for k in FOLLOWERS),
        sides=tuple(
            (
                HINGES.index(f"end_{side}"),
                f"{PREFIX}_ridge_{side}",
                f"{PREFIX}_inner_{side}",
                f"{PREFIX}_jf_ridge_{side}",
                f"{PREFIX}_jf_inner_{side}",
                f"{PREFIX}_flat_ridge_{side}",
                f"{PREFIX}_rolled_ridge_{side}",
            )
            for side in ("pos", "neg")
        ),
    )
    return model, info
