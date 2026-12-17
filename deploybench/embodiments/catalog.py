"""Embodiment cards: the robots a task scene can mount.

A card names Menagerie MJCF files at :data:`~deploybench.sim.interface.MENAGERIE_COMMIT`, the
grippers attached to them, the arms (joints, TCP site, gripper actuator, speed caps) and the
licence read from each used folder's ``LICENSE`` file. Nothing here imports a simulator:
:mod:`deploybench.embodiments.build` turns a card into a ``mujoco.MjSpec``.

All names are robot-local, i.e. as they appear in ``build.robot_spec(card)``: Menagerie names with
the instance and attachment prefixes applied, without ``Embodiment.prefix`` (added when mounted in
a scene).

The standard T-slot deck spans x from -0.06 to 0.30 m (+x towards the machine) and
0.92 m along y, centred. The YAM bases stand on the deck. Each Panda has its own
adapter plate. The FR3 Duo uses the floor as its mounting plane. ALOHA mounts on its bench.

``Embodiment.extra`` keys used by the workcell, model builder and IK:

- ``"floor_mounted"``: use the floor pose and omit the auxiliary station table;
- ``"adapter_half_size"``: deck plate half-extents in x and y, with thickness given by mount z;
- ``"position_servos"``: arm actuator names mapped to (kp, kv) position controller gains;
- ``"camera_quats"``: camera names in each MJCF copy mapped to local orientations (wxyz);
- ``"home_key"``: Menagerie keyframe holding the home pose (stripped from the built spec);
- ``"tcp"``: ``{arm: (parent_body, pos, quat_wxyz)}`` where the arm's TCP site is added. It sits
  centred between the finger pads at full opening, with z along the approach direction (palm to
  fingertips) and y along the closing axis, so every robot shares one tool-frame convention;
- ``"pads"``: ``{arm: (finger_a_geoms, finger_b_geoms)}``, the contact geoms of each finger
  (opening measurement, grasp checks);
- ``"joint_speed_limits"``: ``{joint: rad/s}``, per-joint caps stricter than
  ``ArmSpec.max_joint_speed`` (the controller enforces the smaller of the two).
- ``"home_pose"``: ``{joint: value}`` home for models without a keyframe (instead of ``"home_key"``);
"""

from __future__ import annotations

from dataclasses import replace

from deploybench.sim.interface import ArmSpec, Embodiment

# Robotiq 2F-85 (robotiq_2f85/2f85.xml) mounted on an arm flange. Measured on the Menagerie model
# (gravity off, ctrl 0 = open, 255 = closed): the pad boxes open to 85.2 mm and close to ~1 mm;
# the midpoint of the four pad boxes at full opening is 0.1308 m along +z from the gripper's
# ``base`` body (whose y axis is the closing axis), which is where the TCP goes.
_2F85 = "robotiq_2f85/2f85.xml"
_2F85_TCP_Z = 0.1308
_2F85_RANGE = (0.0, 255.0)  # fingers_actuator ctrl (open, closed)
# Widest head the 2F-85 can take: 85 mm stroke minus the clearance the jaws need to pass around it
# (artichoke heads above ~78 mm cannot be grasped; see the evidence card).
_2F85_MAX_WIDTH = 0.078


def _2f85_pads(prefix: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    return (f"{prefix}left_pad1", f"{prefix}left_pad2"), (f"{prefix}right_pad1", f"{prefix}right_pad2")


# Franka's FCI documentation suggests these position-independent ("rectangular") velocity limits for
# motion planners on the FR3; the datasheet maxima (2.62 rad/s A1-A4, 4.18-5.26 rad/s A5-A7) are only
# reachable in parts of the workspace. https://frankarobotics.github.io/docs/robot_specifications.html
_FR3_PLANNER_SPEEDS = (2.0, 1.0, 1.5, 1.25, 3.0, 1.5, 3.0)


def _fr3_arm(side: str) -> ArmSpec:
    return ArmSpec(
        name=side,
        joints=tuple(f"{side}_fr3v2_joint{i}" for i in range(1, 8)),
        tcp_site=f"{side}_tcp",
        gripper_actuator=f"{side}_gripper/fingers_actuator",
        gripper_range=_2F85_RANGE,
        max_joint_speed=2.0,  # joint_speed_limits tightens joints 2-4 and 6
        max_gripper_width=_2F85_MAX_WIDTH,
    )


FRANKA_FR3_DUO_ROBOTIQ2F85 = Embodiment(
    id="franka_fr3_duo_robotiq2f85",
    mjcf="franka_fr3_duo/fr3_duo_with_spine.xml",
    arms=(_fr3_arm("left"), _fr3_arm("right")),
    attachments=(
        (_2F85, "left_attachment_site", "left_gripper/"),
        (_2F85, "right_attachment_site", "right_gripper/"),
    ),
    # The fixed Spine locates the Duo block 266.711 mm forward of its floor origin.
    # Keep the block at x=0.12 m in the cell without moving the workbench.
    mount=((0.12 - 0.266711, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)),
    # franka_fr3_duo/LICENSE (Apache-2.0 plus a BSD-3-Clause section), robotiq_2f85/LICENSE
    license="Apache-2.0 AND BSD-3-Clause AND BSD-2-Clause",
    notes="Fixed bimanual: Franka FR3 Duo (two FR3 v2 arms on a floor-mounted Spine) + one Robotiq 2F-85 per arm.",
    extra={
        "floor_mounted": True,
        "home_key": "home",
        "tcp": {
            side: (f"{side}_gripper/base", (0.0, 0.0, _2F85_TCP_Z), (1.0, 0.0, 0.0, 0.0)) for side in ("left", "right")
        },
        "pads": {side: _2f85_pads(f"{side}_gripper/") for side in ("left", "right")},
        "joint_speed_limits": {
            f"{side}_fr3v2_joint{i}": v for side in ("left", "right") for i, v in enumerate(_FR3_PLANNER_SPEEDS, 1)
        },
    },
)


# I2RT YAM with the linear_4310 gripper and its wrist D405 camera (i2rt_yam/yam_linear_4310.xml,
# derived by Menagerie from I2RT's SDK v1.3.6; joint ranges and gains of the YAM Pro config). The
# 3507 gripper of i2rt_yam/yam.xml opens to only 74.7 mm (measured), too narrow for the larger heads.
# Measured on the Menagerie model (gravity off, gripper ctrl 0.0475 = open, -0.005 = closed with
# Menagerie's 5 mm squeeze): the flat pads ``left_pad``/``right_pad`` open to 95.0 mm, every other
# fingertip geom is flush with or behind them, and they meet when closed. I2RT states the same
# 95 mm stroke (YAM product page and "YAM Standard" datasheet). At full opening the pads are
# centred at (0, 0, 0.1362) in ``link_6``, whose +z points to the fingertips and whose x is the
# closing axis with ``left_pad`` on +x; the TCP quat (90 deg about z) puts y on -x, so the left
# finger is on -y as on the other cards.
_YAM = "i2rt_yam/yam_linear_4310.xml"
_YAM_TCP = ("link_6", (0.0, 0.0, 0.1362), (0.7071067811865476, 0.0, 0.0, 0.7071067811865476))
# 95 mm opening minus the same 7 mm clearance as the 2F-85: heads up to 88 mm.
_YAM_MAX_WIDTH = 0.088
# I2RT publishes no joint speed limit: the SDK's VELOCITY_MAX (10 rad/s for the DM4340 motors of
# joints 1-3, 30 rad/s for the DM4310 of joints 4-6, i2rt/motor_drivers/utils.py) is the MIT-mode
# encoding range (i2rt/motor_config_tool/dm_motor_registers.md), and the URDF's velocity="1" on
# every joint is a placeholder. Conservative choice: the 2.0 rad/s cap of the Franka card.
_YAM_MAX_SPEED = 2.0
# Base plate footprint x +/-0.035, y +/-0.100 m; its bottom is 0.01 m below the arm origin
# (Menagerie's YAM scenes put the floor at z = -0.01). I2RT publishes no base height for its station.
_YAM_MOUNT = ((0.21, 0.0, 0.01), (1.0, 0.0, 0.0, 0.0))
# I2RT's bimanual YAM station: right_base at (0, -0.61, 0) from left_base with the same orientation,
# i.e. two parallel arms 0.61 m apart facing +x (github.com/i2rt-robotics/i2rt,
# i2rt/robot_models/station/yam_station_linear_4310_d405/{README.md,*.xml,*.urdf}; same offset in the
# crank and yambox stations). The arms at y = +/-0.305 m span the 0.74 m access slot with their
# 0.75 m reach (I2RT datasheet).
_YAM_HALF_SPACING = 0.305


def _yam_arm(name: str, prefix: str = "") -> ArmSpec:
    return ArmSpec(
        name=name,
        joints=tuple(f"{prefix}joint{i}" for i in range(1, 7)),
        tcp_site=f"{prefix}tcp",
        gripper_actuator=f"{prefix}gripper",
        gripper_range=(0.0475, -0.005),  # finger travel on the rail (m): open, closed + 5 mm squeeze
        max_joint_speed=_YAM_MAX_SPEED,
        max_gripper_width=_YAM_MAX_WIDTH,
    )


I2RT_YAM_BIMANUAL = Embodiment(
    id="i2rt_yam_bimanual",
    mjcf=_YAM,
    arms=(_yam_arm("left", "left/"), _yam_arm("right", "right/")),
    instances=(
        ("left/", (0.0, _YAM_HALF_SPACING, 0.0), (1.0, 0.0, 0.0, 0.0)),
        ("right/", (0.0, -_YAM_HALF_SPACING, 0.0), (1.0, 0.0, 0.0, 0.0)),
    ),
    mount=_YAM_MOUNT,
    license="MIT",  # i2rt_yam/LICENSE (i2rt robotics)
    notes=(
        "Reference robot of ArtichokeLoading-v0: two I2RT YAM arms with linear_4310 grippers and wrist "
        "D405 cameras, parallel and 0.61 m apart as on I2RT's bimanual YAM station."
    ),
    extra={
        "home_key": "home",
        # Pitch the simulated optical axis 20 degrees toward the pads (160 degrees
        # about local X instead of 180). Keep the D405 housing and lens origin fixed.
        "camera_quats": {"wrist_cam": (0.17364817766693033, 0.984807753012208, 0.0, 0.0)},
        "tcp": {side: (f"{side}/{_YAM_TCP[0]}", *_YAM_TCP[1:]) for side in ("left", "right")},
        "pads": {side: ((f"{side}/left_pad",), (f"{side}/right_pad",)) for side in ("left", "right")},
    },
)

# Trossen ALOHA (aloha/aloha.xml; Menagerie's MJCF of the bimanual ALOHA stationary set-up: two ViperX 300 6DOF arms
# with the custom 3D-printed fingers and a D405 on each wrist). It does not mount on the
# generic robot station: the model is one piece with its own table (``aloha/scene.xml``: a 1.21 x 0.76 m top, the
# two arm bases 0.938 m apart on its long axis facing each other, left arm at x = -0.469, right arm at x = +0.469),
# so a task that uses it supplies the table (BoxFolding-v0 builds the table and the T-slot frame itself, the frame
# by reference to the same Menagerie commit). It is therefore catalogued apart from :func:`ids` (the standard
# single-station cards) and is reached with :func:`get`. The card root is the table-top centre: ``mount`` is the
# identity, the base plates stand on it (Menagerie puts the arm origins 0.02 m up, on the table top at z = 0).
#
# Arms: 6 DOF each (waist, shoulder, elbow, forearm roll, wrist angle, wrist rotate), position servos of Menagerie
# (kp 43 / 265 / 227 / 78 / 37 / 10.4, torque caps 35-144 N m, armature and damping fitted by Trossen's real-robot
# system identification). The finger rail joint ``{arm}/left_finger`` (m of travel from the centre) is the only
# actuated finger: ``right_finger`` is tied to it by an equality. ctrl is 0.037 = open and 0.002 = closed:
# Menagerie's control range comes from the real gripper's software limits; the finger pads meet at 0.0084
# (measured: pad-sphere gap 58.6 mm at 0.037, 0 at 0.0084), so closing on nothing leaves the servo 6.4 mm short of its
# target on each finger, a squeeze of 2000 N/m x 6.4 mm = 12.8 N per finger, and the fingers are hulls
# of the 3D-printed finger meshes (flat inner faces 0.1 m long, 54 mm wide), so a sheet of board is pinched by the
# whole inner face, not the 3 sub-millimetre tip spheres Menagerie adds.
#
# Tool frame (measured on the model, neutral pose, fingers open): the 3 tip spheres of each finger centre 0.1438 m ahead
# of the ``gripper_link`` origin along its +x and 3.6 mm below the axis (-z); with the shared convention (z = approach,
# y = closing axis with ``left_finger`` on -y) the rotation is 90 degrees about y of ``gripper_link``.
_ALOHA = "aloha/aloha.xml"
_ALOHA_TCP = ("gripper_link", (0.1438, 0.0, -0.0036), (0.7071067811865476, 0.0, 0.7071067811865476, 0.0))
_ALOHA_OPENING = 0.0586  # m between the finger tip spheres at ctrl 0.037 (measured)
# Speed caps: the ViperX 300 6DOF drives waist, shoulder and elbow with Dynamixel XM540-W270 (30 rpm no load = 3.14 rad/s
# at 12 V) and forearm roll, wrist angle and wrist rotate with XM430-W350 (46 rpm = 4.8 rad/s). ASSUMPTION: Trossen
# publishes no per-joint cap in the files used here and the motor assignment was not checked against its datasheet;
# the caps are the no-load speeds rounded down.
_ALOHA_SPEEDS = (3.0, 3.0, 3.0, 4.0, 4.0, 4.0)
_ALOHA_JOINTS = ("waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate")


def _aloha_arm(side: str) -> ArmSpec:
    return ArmSpec(
        name=side,
        joints=tuple(f"{side}/{j}" for j in _ALOHA_JOINTS),
        tcp_site=f"{side}/tcp",
        gripper_actuator=f"{side}/gripper",
        gripper_range=(0.037, 0.002),  # finger travel on the rail (m): open, closed (squeezing 6.4 mm past touch)
        max_joint_speed=3.0,  # joint_speed_limits raises the wrist joints to 4.0
        max_gripper_width=0.05,  # 58.6 mm opening minus 8 mm clearance
    )


ALOHA_BIMANUAL = Embodiment(
    id="aloha_bimanual",
    mjcf=_ALOHA,
    arms=(_aloha_arm("left"), _aloha_arm("right")),
    mount=((0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)),
    license="BSD-3-Clause",  # aloha/LICENSE (Trossen Robotics)
    notes=(
        "Reference robot of BoxFolding-v0: the bimanual ALOHA set-up, two ViperX 300 6DOF arms facing each other "
        "0.938 m apart on a table, custom fingers and a D405 wrist camera per arm. Not for the generic robot station."
    ),
    extra={
        "home_key": "neutral_pose",
        "tcp": {side: (f"{side}/{_ALOHA_TCP[0]}", *_ALOHA_TCP[1:]) for side in ("left", "right")},
        "pads": {
            side: (
                tuple(f"{side}/left_g{k}" for k in range(3)),
                tuple(f"{side}/right_g{k}" for k in range(3)),
            )
            for side in ("left", "right")
        },
        "joint_speed_limits": {
            f"{side}/{j}": v for side in ("left", "right") for j, v in zip(_ALOHA_JOINTS, _ALOHA_SPEEDS, strict=True)
        },
    },
)

# The base set: the reference robot first. Further cards are added when a task needs them.
_CARDS: dict[str, Embodiment] = {e.id: e for e in (I2RT_YAM_BIMANUAL, FRANKA_FR3_DUO_ROBOTIQ2F85)}


# Task-specific assemblies, excluded from the standard single-station set.
PANDA_PAIR = Embodiment(
    id="franka_panda_pair_robotiq2f85",
    mjcf="franka_emika_panda/panda_nohand.xml",
    attachments=((_2F85, "attachment_site", "gripper/"),),
    arms=tuple(
        ArmSpec(
            name=side,
            joints=tuple(f"{side}/joint{i}" for i in range(1, 8)),
            tcp_site=f"{side}/tcp",
            gripper_actuator=f"{side}/gripper/fingers_actuator",
            gripper_range=_2F85_RANGE,
            max_joint_speed=2.0,
            max_gripper_width=_2F85_MAX_WIDTH,
        )
        for side in ("left", "right")
    ),
    mount=((0.16, 0.0, 0.012), (1.0, 0.0, 0.0, 0.0)),
    # Default line centre x=0.62. facing_robot recomputes the separation for custom layouts.
    instances=(("left/", (0.92, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)), ("right/", (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))),
    license="Apache-2.0 AND BSD-2-Clause",
    notes="Independent Panda arms facing across the camshaft line, each with a Robotiq 2F-85.",
    extra={
        "adapter_half_size": (0.14, 0.12),
        "home_key": "home",
        "tcp": {
            side: (f"{side}/gripper/base", (0.0, 0.0, _2F85_TCP_Z), (1.0, 0.0, 0.0, 0.0)) for side in ("left", "right")
        },
        "pads": {side: _2f85_pads(f"{side}/gripper/") for side in ("left", "right")},
    },
)

# Independent flange-mounted arms use the same Robotiq tool frame and finger pads.
KUKA_PAIR = replace(
    PANDA_PAIR,
    id="kuka_iiwa14_pair_robotiq2f85",
    instances=(("left/", (1.08, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)), ("right/", (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))),
    mount=((0.08, 0.08, 0.012), (1.0, 0.0, 0.0, 0.0)),
    extra={
        **PANDA_PAIR.extra,
        # The iiwa base casting extends 136 mm aft and 122 mm laterally.
        "adapter_half_size": (0.138, 0.132),
        # The light wrist has much less inertia than the shoulder. Use separate
        # position-loop gains to avoid exciting shaft rotation between the pads.
        # Axis 7 has only 0.00158 kg m² of unloaded reflected inertia. Keep
        # its damping near critical (2 sqrt(400 I) ≈ 1.59 N m s/rad). The
        # larger elbow damping on this axis excites a held shaft at ~9 Hz.
        "position_servos": {
            f"actuator{i}": gains
            for i, gains in enumerate([(2000, 160)] * 2 + [(2000, 100)] * 2 + [(800, 15)] * 2 + [(400, 1.5)], 1)
        },
    },
    mjcf="kuka_iiwa_14/iiwa14.xml",
    license="BSD-3-Clause AND BSD-2-Clause",
    notes="Two KUKA LBR iiwa 14 arms facing across the conveyor with Robotiq 2F-85 grippers.",
    arms=tuple(replace(arm, max_joint_speed=1.48) for arm in PANDA_PAIR.arms),
)
_UR_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")
UR5E_PAIR = replace(
    PANDA_PAIR,
    id="ur5e_pair_robotiq2f85",
    mjcf="universal_robots_ur5e/ur5e.xml",
    license="BSD-3-Clause AND BSD-2-Clause",
    notes="Two UR5e arms side by side on the packing station with Robotiq 2F-85 grippers.",
    instances=I2RT_YAM_BIMANUAL.instances,
    mount=((0.12, 0.0, 0.012), (1.0, 0.0, 0.0, 0.0)),
    extra={**PANDA_PAIR.extra, "adapter_half_size": (0.14, 0.44)},
    arms=tuple(replace(arm, joints=tuple(f"{arm.name}/{j}_joint" for j in _UR_JOINTS)) for arm in PANDA_PAIR.arms),
)
_WORKCELL_CARDS = {card.id: card for card in (ALOHA_BIMANUAL, PANDA_PAIR, KUKA_PAIR, UR5E_PAIR)}


def ids() -> tuple[str, ...]:
    """Ids of the embodiments on a standard single station, reference robot first."""
    return tuple(_CARDS)


def workcell_ids() -> tuple[str, ...]:
    """Ids of the cards requiring a specific workcell."""
    return tuple(_WORKCELL_CARDS)


def ids_for_task(task_id: str) -> tuple[str, ...]:
    """Compatible cards in reference-first order, including workcell-specific mounts."""
    if task_id in ("ArtichokeLoading-v0", "ScrewSorting-v0"):
        return (I2RT_YAM_BIMANUAL.id,)
    if task_id == "BoxFolding-v0":
        return ALOHA_BIMANUAL.id, I2RT_YAM_BIMANUAL.id
    if task_id == "CamshaftTending-v0":
        return I2RT_YAM_BIMANUAL.id, PANDA_PAIR.id, KUKA_PAIR.id
    if task_id == "BoxPacking-v0":
        return (*ids(), UR5E_PAIR.id)
    return ids()


def get(embodiment_id: str) -> Embodiment:
    """The card for ``embodiment_id``."""
    try:
        return {**_CARDS, **_WORKCELL_CARDS}[embodiment_id]
    except KeyError:
        known = ", ".join((*_CARDS, *_WORKCELL_CARDS))
        raise KeyError(f"unknown embodiment {embodiment_id!r}; known: {known}") from None
