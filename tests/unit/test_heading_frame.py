"""Match the original tool axes and quaternion, including signed zero."""

import math

import numpy as np
import pytest

from deploybench.tasks._control_utils import heading_frame, mat_to_quat


@pytest.mark.parametrize("flip", [False, True])
def test_heading_frame_matches_vector_construction(flip):
    axes = (0.0, -0.0, math.pi / 2, -math.pi / 2, math.pi, -math.pi)
    angles = [(yaw, pitch) for yaw in axes for pitch in axes]
    angles.extend(np.random.default_rng(7).uniform(-math.pi, math.pi, (100, 2)))
    for yaw, pitch in angles:
        c, s = math.cos(pitch), math.sin(pitch)
        z = np.array([math.cos(yaw) * c, math.sin(yaw) * c, -s])
        y = np.array([math.sin(yaw), -math.cos(yaw), 0.0]) * (-1.0 if flip else 1.0)
        quat = mat_to_quat(np.stack([np.cross(y, z), y, z], axis=1))
        for actual, expected in zip(heading_frame(yaw, pitch, flip), (quat, z, y), strict=True):
            assert actual.shape == expected.shape
            assert actual.tobytes() == expected.tobytes()
