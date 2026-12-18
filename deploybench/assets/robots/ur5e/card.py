"""Embodiment card for UR5E_PAIR."""

from dataclasses import replace

from deploybench.assets.robots.franka_panda.card import PANDA_PAIR
from deploybench.assets.robots.yam.card import I2RT_YAM_BIMANUAL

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
