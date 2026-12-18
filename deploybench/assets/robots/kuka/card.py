"""Embodiment card for KUKA_PAIR."""

from dataclasses import replace

from deploybench.assets.robots.franka_panda.card import PANDA_PAIR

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
