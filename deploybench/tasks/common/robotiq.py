"""Robotiq 2F-85 kinematics used by the privileged parallel-gripper controllers."""

import numpy as np

# Nominal clear opening (mm) at equally spaced commands, measured on the
# unloaded Menagerie four-bar linkage. The pad centre also advances axially.
_GAPS = np.array([85.15, 77.83, 69.98, 61.76, 53.21, 44.39, 35.34, 26.12, 16.79, 7.39, -2.0])[::-1] * 1e-3
_COMMANDS = np.linspace(1.0, -1.0, len(_GAPS))


def command(gap: float) -> float:
    """Normalised command for a requested separation in metres, including preload."""
    return float(np.interp(gap, _GAPS, _COMMANDS))


def driver_names(env, side):
    arm = next(a for a in env.embodiment.arms if a.name == side)
    return [
        env.embodiment.prefix + arm.gripper_actuator.removesuffix("fingers_actuator") + suffix + "_driver_joint"
        for suffix in ("left", "right")
    ]


def opening(env, side):
    angle = sum(env.sim.joint_position(j) for j in driver_names(env, side)) / 2
    return float(np.interp(angle / 0.4 - 1.0, _COMMANDS[::-1], _GAPS[::-1]))
