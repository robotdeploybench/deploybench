"""Embodiment card for PANDA_PAIR."""

from deploybench.assets.robots.robotiq.gripper import MAX_WIDTH, MJCF, RANGE, TCP_Z, pads
from deploybench.sim.interface import ArmSpec, Embodiment

# Task-specific assemblies, excluded from the standard single-station set.
PANDA_PAIR = Embodiment(
    id="franka_panda_pair_robotiq2f85",
    mjcf="franka_emika_panda/panda_nohand.xml",
    attachments=((MJCF, "attachment_site", "gripper/"),),
    arms=tuple(
        ArmSpec(
            name=side,
            joints=tuple(f"{side}/joint{i}" for i in range(1, 8)),
            tcp_site=f"{side}/tcp",
            gripper_actuator=f"{side}/gripper/fingers_actuator",
            gripper_range=RANGE,
            max_joint_speed=2.0,
            max_gripper_width=MAX_WIDTH,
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
        "tcp": {side: (f"{side}/gripper/base", (0.0, 0.0, TCP_Z), (1.0, 0.0, 0.0, 0.0)) for side in ("left", "right")},
        "pads": {side: pads(f"{side}/gripper/") for side in ("left", "right")},
    },
)
