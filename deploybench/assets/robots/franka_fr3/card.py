"""Embodiment card for FRANKA_FR3_DUO_ROBOTIQ2F85."""

from deploybench.assets.robots.robotiq.gripper import MAX_WIDTH, MJCF, RANGE, TCP_Z, pads
from deploybench.sim.interface import ArmSpec, Embodiment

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
        gripper_range=RANGE,
        max_joint_speed=2.0,  # joint_speed_limits tightens joints 2-4 and 6
        max_gripper_width=MAX_WIDTH,
    )


FRANKA_FR3_DUO_ROBOTIQ2F85 = Embodiment(
    id="franka_fr3_duo_robotiq2f85",
    mjcf="franka_fr3_duo/fr3_duo_with_spine.xml",
    arms=(_fr3_arm("left"), _fr3_arm("right")),
    attachments=(
        (MJCF, "left_attachment_site", "left_gripper/"),
        (MJCF, "right_attachment_site", "right_gripper/"),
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
        "tcp": {side: (f"{side}_gripper/base", (0.0, 0.0, TCP_Z), (1.0, 0.0, 0.0, 0.0)) for side in ("left", "right")},
        "pads": {side: pads(f"{side}_gripper/") for side in ("left", "right")},
        "joint_speed_limits": {
            f"{side}_fr3v2_joint{i}": v for side in ("left", "right") for i, v in enumerate(_FR3_PLANNER_SPEEDS, 1)
        },
    },
)
