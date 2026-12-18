"""Bimanual YAM joint control and normalized gripper conversion."""

import numpy as np

from deploybench.core.observations import YAM_CAMERAS
from deploybench.embodiments.bimanual import GripperOpenings
from deploybench.embodiments.catalog import I2RT_YAM_BIMANUAL
from deploybench.embodiments.control import InvalidCommand, JointControl


def at_20hz(rows, hz, *, continuous_grippers=False):
    """Interpolate absolute joint targets on control tick boundaries, retaining the endpoint."""
    a = np.asarray(rows, dtype=float)
    if a.ndim != 2 or a.shape[1] != 14 or not len(a) or not np.isfinite(a).all() or not 0 < hz <= 1000:
        raise InvalidCommand("invalid YAM chunk")
    # Local flow matching can overshoot the opening bounds. Server contracts are strict.
    if not continuous_grippers and np.any((a[:, [6, 13]] < -0.01) | (a[:, [6, 13]] > 1.01)):
        raise InvalidCommand("expected normalized gripper openings")
    n = max(1, round(len(a) * 20 / hz))
    times = np.arange(1, n + 1) * len(a) / n
    result = np.stack([np.interp(times, np.arange(1, len(a) + 1), col) for col in a.T], axis=1)
    result[:, [6, 13]] = 1 - 2 * result[:, [6, 13]].clip(0, 1)
    return result


class YamControl(JointControl):
    cameras = YAM_CAMERAS

    def __init__(self, env, *, optional_wrists=False):
        if (
            env.embodiment.id != I2RT_YAM_BIMANUAL.id
            or env.arm_names != ("left", "right")
            or not np.isclose(env.ik.dt, 0.05)
        ):
            raise ValueError("Controller requires bimanual YAM at 20 Hz")
        missing = set(YAM_CAMERAS.values()).difference(env.scene.cameras)
        if missing and (not optional_wrists or YAM_CAMERAS["overhead"] in missing):
            raise ValueError(f"Missing YAM cameras: {sorted(missing)}")
        self.cameras = {role: name for role, name in YAM_CAMERAS.items() if name not in missing}
        self.env = env
        env.set_control_mode("joint_pos")
        self.grippers = GripperOpenings(env)

    @staticmethod
    def targets(rows, hz):
        return at_20hz(rows, hz, continuous_grippers=True)

    def state(self, obs):
        state = np.empty((2, 7), dtype=np.float32)
        for i, side in enumerate(self.env.arm_names):
            state[i, :6] = obs["robot_qpos"][self.env.ik.arm_slices[side]]
        state[:, 6] = self.grippers.read()
        return state.ravel()
