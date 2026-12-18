"""Bridge DeployBench world TCPs and the Praxis YAM grasp sites."""

from collections import deque

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from deploybench.core.observations import YAM_CAMERAS
from deploybench.embodiments.catalog import I2RT_YAM_BIMANUAL
from deploybench.policies import InvalidCommand
from deploybench.policies.bimanual import GripperOpenings, render_views
from deploybench.tasks.common.control import quat_matrix

from . import CHECKPOINT

SIDES = ("left", "right")
VIEWS = {"overhead": "image.exterior", "wrist_l": "image.wrist_left", "wrist_r": "image.wrist_right"}
# Midpoint between the mounts in praxis_sim.yam_scene. The Menagerie grasp_site
# is 1.5 mm behind DeployBench's TCP and rotated by pi about the local Z axis.
ORIGIN = np.array([0.3, 0, 0.311])
FLIP = np.diag([-1, -1, 1])
OFFSET = 0.0015
GRIP_MAX = 0.95


class Rig:
    def __init__(self, scene):
        self.base = np.asarray(scene.robot_pos)
        self.rotation = quat_matrix(scene.robot_quat)

    def observation(self, images, obs, openings):
        result = {key: images[f"video.{role}"][None] for role, key in VIEWS.items()}
        for i, side in enumerate(SIDES):
            rot = self.rotation.T @ quat_matrix(obs["tcp_quat"][i])
            xyz = self.rotation.T @ (obs["tcp_pos"][i] - self.base) + ORIGIN - OFFSET * rot[:, 2]
            quat = np.roll(Rotation.from_matrix(rot @ FLIP).as_quat(), 1)
            result[f"robot_state.{side}.ee_pose"] = np.r_[xyz, quat].astype(np.float32)[None]
            result[f"grip.{side}"] = np.array([GRIP_MAX * (1 - openings[i])], np.float32)
        return result

    def actions(self, result):
        # A stateless first window always returns 21 rows at 15 Hz.
        source = np.arange(1, 22)
        times = np.maximum(1, np.arange(1, 29) * 15 / 20)
        arms = []
        for side in SIDES:
            try:
                poses, grips = (np.asarray(x, dtype=float) for x in result[side])
            except (KeyError, TypeError, ValueError, OverflowError):
                raise InvalidCommand("malformed Praxis chunk") from None
            if (
                poses.shape != (21, 12)
                or grips.shape != (21,)
                or not np.isfinite(poses).all()
                or not np.isfinite(grips).all()
                or np.any((grips < 0) | (grips > 1))
            ):
                raise InvalidCommand("invalid Praxis pose or grip")
            rot = poses[:, 3:].reshape(-1, 3, 3)
            if not np.allclose(rot @ rot.transpose(0, 2, 1), np.eye(3), atol=1e-3) or np.any(np.linalg.det(rot) < 0):
                raise InvalidCommand("invalid Praxis rotation")
            world = self.rotation @ rot @ FLIP
            xyz = (poses[:, :3] - ORIGIN) @ self.rotation.T + self.base + OFFSET * world[:, :, 2]
            quat = Slerp(source, Rotation.from_matrix(world))(times).as_quat()
            # YAM actuator travel runs from +47.5 to -5 mm, including squeeze.
            grip = 2 * grips * 0.0475 / (GRIP_MAX * 0.0525) - 1
            linear = np.stack([np.interp(times, source, v) for v in (*xyz.T, grip)], axis=1)
            arms.append(np.column_stack((linear[:, :3], np.roll(quat, 1, axis=1), linear[:, 3])))
        return np.hstack(arms)


class PraxisController:
    name = "praxis-1-yam-nvfp4"
    kind = "learned"
    weights = CHECKPOINT

    def __init__(self, predict, prompt, horizon, seed, revision, preview=None):
        self.predict = predict
        self.prompt = prompt
        self.horizon = horizon
        self.seed = seed
        self.version = revision
        self.preview = preview
        self.stop_requested = False
        self.config = dict(
            prompt=prompt,
            checkpoint=self.weights,
            revision=revision,
            horizon=horizon,
            action_hz=15,
            cameras=YAM_CAMERAS,
            control_mode="eef_abs_pose",
            routed_precision="nvfp4",
            max_context_chunks=0,
        )

    def reset(self, env, obs):
        if env.embodiment.id != I2RT_YAM_BIMANUAL.id or env.arm_names != SIDES or not np.isclose(env.ik.dt, 0.05):
            raise ValueError("Praxis requires bimanual YAM at 20 Hz")
        self.env = env
        env.set_control_mode("eef_abs_pose")
        self.rig = Rig(env.scene)
        self.grippers = GripperOpenings(env)
        self.rows = deque()
        self.stats = {"chunks": 0, "rows": 0}

    def act(self, obs):
        if self.stop_requested:
            return None
        if not self.rows:
            images = render_views(self.env, YAM_CAMERAS, (416, 260), self.preview)
            inputs = self.rig.observation(images, obs, self.grippers.read())
            result = self.predict(inputs, self.prompt, 1000 * self.seed + self.stats["chunks"])
            self.stats["chunks"] += 1
            if self.stop_requested:
                return None
            self.rows.extend(self.rig.actions(result)[: self.horizon])
        self.stats["rows"] += 1
        return self.rows.popleft()
