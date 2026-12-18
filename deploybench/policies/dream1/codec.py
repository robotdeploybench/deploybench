"""Translate simulated YAM observations and Dream-1 action chunks."""

import base64

import cv2
import numpy as np

from deploybench.core.observations import YAM_CAMERAS
from deploybench.embodiments.yam import at_20hz
from deploybench.policies import InvalidCommand

CAMERAS = YAM_CAMERAS
PARTS = {"right_arm": [0, 6], "right_gripper": [6, 7], "left_arm": [7, 13], "left_gripper": [13, 14]}
YAM = {"state": PARTS, "action": PARTS, "video": {role: f"observation.images.{role}" for role in CAMERAS}}


def encode_jpeg(rgb, size):
    image = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
    ok, data = cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise ValueError("Could not encode simulated camera frame")
    return base64.b64encode(data).decode("ascii")


def unpack_actions(reply):
    try:
        left = np.asarray(reply["q_l_chunk"], dtype=float)
        right = np.asarray(reply["q_r_chunk"], dtype=float)
    except (KeyError, TypeError, ValueError, OverflowError):
        raise InvalidCommand("Missing or malformed Dream-1 chunk") from None
    if left.ndim != 2 or left.shape[1] != 7 or not len(left) or right.shape != left.shape:
        raise InvalidCommand("Expected matching nonempty YAM chunks of shape (steps, 7)")
    return at_20hz(np.concatenate((left, right), axis=1), 20)
