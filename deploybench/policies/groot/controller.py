"""Map bimanual YAM measurements to the pretrained XDOF streams."""

from collections import deque

import numpy as np

from deploybench.core.observations import render_views
from deploybench.embodiments.yam import YamControl
from deploybench.policies import CHECKPOINTS, InvalidCommand
from deploybench.policies.chunked import ChunkedController
from deploybench.tasks.common.control import quat_matrix

from . import EMBODIMENT_TAG

CAMERAS = {"overhead": "top", "wrist_l": "left", "wrist_r": "right"}
HISTORY_TICKS = 20  # XDOF video offsets [-30, 0] at an assumed 30 Hz.


def observation(previous, current, obs, slices, openings, prompt):
    video = {}
    for role, camera in CAMERAS.items():
        key = f"video.{role}"
        video[f"{camera}_camera-images-rgb_320_240"] = np.stack([previous[key], current[key]])[None]
    state = {}
    for i, side in enumerate(("left", "right")):
        rotation = quat_matrix(obs["tcp_quat"][i])
        pose = np.concatenate([obs["tcp_pos"][i], rotation[:2].ravel()])
        state[f"{side}_wrist_eef"] = pose.astype(np.float32)[None, None]
        state[f"{side}_joint_pos"] = np.asarray(obs["robot_qpos"][slices[side]], dtype=np.float32)[None, None]
        state[f"{side}_gripper_pos"] = np.array([[[openings[i]]]], dtype=np.float32)
    return dict(video=video, state=state, language={"annotation.task": [[prompt]]})


def joint_targets(actions):
    # Gr00tPolicy already undoes normalization and relative action encoding.
    parts = []
    for side in ("left", "right"):
        for field, width in (("joint_pos", 6), ("gripper_pos", 1)):
            key = f"{side}_{field}"
            values = np.asarray(actions.get(key))
            if values.shape != (1, 40, width):
                raise InvalidCommand(f"Expected XDOF {key} shape (1, 40, {width}), got {values.shape}")
            parts.append(values[0])
    return np.concatenate(parts, axis=1)


class GrootController(ChunkedController):
    control = YamControl
    name = "groot-yam"
    action_hz = 30

    def __init__(self, model, prompt, horizon, preview=None):
        self.weights = model.checkpoint
        self.version = model.revision
        super().__init__(model, prompt, horizon, preview)
        self.config.update(
            num_steps=CHECKPOINTS["groot"]["num_steps"], embodiment_tag=EMBODIMENT_TAG, history_ticks=HISTORY_TICKS
        )

    def reset(self, env, obs):
        super().reset(env, obs)
        self.frames = deque(maxlen=HISTORY_TICKS + 1)

    def act(self, obs):
        # Capture history on control ticks, even while executing queued actions.
        if not self.stop_requested:
            self.frames.append(render_views(self.env, self.robot.cameras, (320, 240), self.preview))
        return super().act(obs)

    def predict(self, obs):
        inputs = observation(
            self.frames[0], self.frames[-1], obs, self.env.ik.arm_slices, self.robot.grippers.read(), self.prompt
        )
        return joint_targets(self.model.predict(inputs))
