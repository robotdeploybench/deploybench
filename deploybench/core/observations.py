"""Select the registered non-privileged observation fields for a trusted controller bridge."""

from collections.abc import Mapping
from copy import deepcopy
from typing import Any

import numpy as np

from deploybench.core.registry import _resolve, spec

YAM_CAMERAS = {"overhead": "top", "wrist_l": "robot/left/wrist_cam", "wrist_r": "robot/right/wrist_cam"}
ALOHA_CAMERAS = {"overhead": "top", "wrist_l": "robot/wrist_cam_left", "wrist_r": "robot/wrist_cam_right"}


def proprio(task_id: str, observation: Mapping[str, Any]) -> dict[str, Any]:
    """Copy exactly the fields in the task's Gymnasium proprio view, retaining native types.

    Unknown keys are omitted. A missing declared field raises KeyError. Call this
    before handing data to a controller, including on reset. It does not isolate
    code with access to the environment, event log or original observation.
    """
    layout = spec(task_id).env_spec
    if layout is None:
        raise ValueError(f"{task_id} declares no observation layout")
    names = _resolve(layout).names(privileged=False)
    return {name: deepcopy(observation[name]) for name in names}


def render_views(env, cameras, size, preview):
    images = {f"video.{role}": env.render(camera, *size).copy() for role, camera in cameras.items()}
    if any(frame.shape != (size[1], size[0], 3) or frame.dtype != np.uint8 for frame in images.values()):
        raise ValueError("invalid camera frame")
    if preview is not None:
        preview.show(images)
    return images
