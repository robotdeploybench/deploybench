"""In-process implementation of Inspect YAM's /act interface for the Open Track snapshot."""

import json

import numpy as np

from deploybench.policies import InvalidCommand
from deploybench.policies.open_track.snapshots import SNAPSHOTS, snapshot

from . import NORM_TAG

SPEC = SNAPSHOTS["molmoact2"]
CAMERAS = ("top_cam", "left_cam", "right_cam")


def check_normalization(directory):
    stats = json.loads((directory / "norm_stats.json").read_text())
    meta = stats["metadata_by_tag"][NORM_TAG]
    expected = dict(
        camera_keys=["observation.images." + key.removesuffix("_cam") for key in CAMERAS],
        normalize_gripper=False,
        control_mode="absolute joint pose",
        action_horizon=30,
        n_action_steps=30,
    )
    if stats["norm_mode"] != "q01_q99" or any(meta.get(k) != v for k, v in expected.items()):
        raise ValueError("incompatible YAM normalization or action layout")


class LocalMolmo:
    def __init__(self):
        from .model import MolmoModel

        directory = snapshot("molmoact2")
        check_normalization(directory)
        self.model = MolmoModel(SPEC["checkpoint"], SPEC["revision"], "cuda:0", 0, directory=directory)

    def reset(self, seed):
        self.model.generator.manual_seed(seed)

    def __call__(self, url, payload, timeout):
        state = np.asarray(payload["state"], dtype=np.float32)
        if state.shape != (14,) or not np.isfinite(state).all() or np.any((state[6::7] < 0) | (state[6::7] > 1)):
            raise ValueError("expected 14 absolute positions with normalized grippers")
        images = {}
        for role, key in zip(("overhead", "wrist_l", "wrist_r"), CAMERAS, strict=True):
            frame = payload[key]
            if frame.shape != (224, 224, 3) or frame.dtype != np.uint8:
                raise ValueError(f"expected 224x224 RGB in {key}")
            images["video." + role] = frame
        actions = self.model.predict(images, state, payload["instruction"], num_steps=payload["num_steps"])
        if actions.shape != (30, 14) or not np.isfinite(actions).all():
            raise InvalidCommand("expected 30 finite absolute YAM commands")
        # Match native continuous inference: bound only the two physical openings.
        actions[:, 6::7] = actions[:, 6::7].clip(0, 1)
        return dict(actions=actions, control_hz=30, model=SPEC["checkpoint"], revision=SPEC["revision"])
