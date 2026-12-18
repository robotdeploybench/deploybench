"""Run a persistent OpenPI policy in its own local environment."""

from contextlib import contextmanager
from pathlib import Path

import numpy as np

from deploybench.policies import CHECKPOINTS
from deploybench.policies.local_worker import worker_channel
from deploybench.policies.runtime import ensure_runtime

from . import CHECKPOINT, CONFIG, REVISION

CAMERAS = {"overhead": "cam_high", "wrist_l": "cam_left_wrist", "wrist_r": "cam_right_wrist"}


class Pi05Model:
    def __init__(self, channel):
        self.channel = channel
        self.noise_shape = channel.recv()

    def reset(self, seed):
        self.rng = np.random.default_rng(seed)

    def predict(self, images, state, prompt):
        # AlohaInputs expects CHW. It masks absent wrists and AlohaOutputs
        # returns just the 14 physical dimensions after undoing joint deltas.
        views = {
            name: images[f"video.{role}"].transpose(2, 0, 1)
            for role, name in CAMERAS.items()
            if f"video.{role}" in images
        }
        noise = self.rng.standard_normal(self.noise_shape, dtype=np.float32)
        self.channel.send((dict(images=views, state=state, prompt=prompt), noise))
        return self.channel.recv()


@contextmanager
def load_model(python, device):
    if python == "auto":
        existing = Path("../frameworks/openpi/.venv/bin/python")
        python = existing if existing.is_file() else ensure_runtime("pi05", False)[0]
    with worker_channel(
        python,
        device,
        Path(__file__).with_name("worker.py"),
        CHECKPOINT,
        CONFIG,
        REVISION,
        str(CHECKPOINTS["pi05"]["num_steps"]),
        name="OpenPI",
        flag="--openpi-python",
        extra_env={"XLA_PYTHON_CLIENT_PREALLOCATE": "false"},
    ) as channel:
        yield Pi05Model(channel)
