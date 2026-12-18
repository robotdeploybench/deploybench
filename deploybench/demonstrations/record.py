"""Keep simulator-only observations outside the LeRobot training tree."""

from collections import defaultdict

import numpy as np

from deploybench.embodiments.bimanual import GripperOpenings, camera_views

from . import TASKS


class Recorder:
    def __init__(self, root, task, env):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        self.env = env
        self.prompt = TASKS[task]
        self.grips = GripperOpenings(env)
        self.private = root / "privileged"
        self.private.mkdir()
        self.buffers = defaultdict(list)
        self.cameras = {
            f"observation.images.{role}": name
            for role, name in camera_views(env.embodiment.id).items()
            if name in env.scene.cameras
        }
        if "observation.images.overhead" not in self.cameras:
            raise ValueError("Missing external camera")
        actions = [f"{arm}.{axis}" for arm in env.arm_names for axis in ("x", "y", "z", "qw", "qx", "qy", "qz", "grip")]
        state = [*env.robot_joints, *(f"{arm}.opening" for arm in env.arm_names)]
        features = {
            "action": dict(dtype="float32", shape=(len(actions),), names=actions),
            "observation.state": dict(dtype="float32", shape=(len(state),), names=state),
            **{
                key: dict(dtype="video", shape=(240, 320, 3), names=["height", "width", "channels"])
                for key in self.cameras
            },
        }
        self.dataset = LeRobotDataset.create(
            repo_id=f"deploybench/{task}",
            root=root / "lerobot",
            robot_type=env.embodiment.id,
            fps=env.metadata["control_hz"],
            features=features,
            vcodec="h264",
            streaming_encoding=True,
            encoder_threads=2,
        )

    def add(self, frame, obs, raw, action):
        state = np.concatenate([obs["robot_qpos"], self.grips.read()]).astype(np.float32)
        self.dataset.add_frame(
            {
                "task": self.prompt,
                "observation.state": state,
                "action": action.astype(np.float32),
                **{key: self.env.render(camera, 320, 240).copy() for key, camera in self.cameras.items()},
            }
        )
        for key, value in dict(obs, expert_action=raw, frame_index=frame).items():
            self.buffers[key].append(np.array(value, copy=True))

    def replay(self, rows, images):
        for state, action, views in zip(rows["state"], rows["action"], images, strict=True):
            self.dataset.add_frame(
                {
                    "task": self.prompt,
                    "observation.state": state,
                    "action": action.astype(np.float32),
                    **views,
                }
            )
        self.buffers.update({k[4:]: v for k, v in rows.items() if k.startswith("obs/")})
        self.save(0)

    def save(self, episode):
        np.savez_compressed(self.private / f"{episode:06d}.npz", **self.buffers)
        self.dataset.save_episode()
        self.buffers.clear()
