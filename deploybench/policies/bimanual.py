"""Measurements shared by simulated bimanual controllers."""

import numpy as np

from deploybench.embodiments.catalog import ALOHA_BIMANUAL, I2RT_YAM_BIMANUAL


class GripperOpenings:
    def __init__(self, env):
        self.env = env
        card = env.embodiment
        yam = card.id == I2RT_YAM_BIMANUAL.id
        self.fingers = []
        limits = []
        for arm in card.arms:
            if yam or card.id == ALOHA_BIMANUAL.id:
                names = [f"{arm.name}/{finger}_finger" for finger in ("left", "right")]
                limits.append((arm.gripper_range[0], 0.0 if yam else arm.gripper_range[1]))
            else:
                prefix = arm.gripper_actuator.removesuffix("fingers_actuator")
                names = [f"{prefix}{finger}_driver_joint" for finger in ("left", "right")]
                limits.append(env.ik.model.joint(names[0]).range)
            self.fingers.extend(card.prefix + name for name in names)
        self.opened, self.closed = np.asarray(limits).T

    def read(self):
        fingers = self.env.sim.robot_joint_positions(self.fingers).reshape(2, 2)
        return np.clip((fingers.mean(axis=1) - self.closed) / (self.opened - self.closed), 0, 1)


def render_views(env, cameras, size, preview):
    images = {f"video.{role}": env.render(camera, *size).copy() for role, camera in cameras.items()}
    if any(frame.shape != (size[1], size[0], 3) or frame.dtype != np.uint8 for frame in images.values()):
        raise ValueError("invalid camera frame")
    if preview is not None:
        preview.show(images)
    return images
