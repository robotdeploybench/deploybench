"""Embodiment card for I2RT_YAM_BIMANUAL."""

from deploybench.sim.interface import ArmSpec, Embodiment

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
