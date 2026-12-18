"""Embodiment card for ALOHA_BIMANUAL."""

from deploybench.sim.interface import ArmSpec, Embodiment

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
