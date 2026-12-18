"""Optional Dream-1 camera preview checks without a display or network."""

import numpy as np
import pytest


@pytest.mark.parametrize("height,width", [(176, 320), (360, 640)])
def test_camera_strip(height, width):
    pytest.importorskip("dream")
    pytest.importorskip("glfw")
    from deploybench.policies.dream1.camera_preview import camera_strip

    images = {
        f"video.{key}": np.full((height, width, 3), color, dtype=np.uint8)
        for key, color in zip(("overhead", "wrist_l", "wrist_r"), np.eye(3, dtype=np.uint8) * 255, strict=True)
    }
    originals = {key: frame.copy() for key, frame in images.items()}
    strip = camera_strip(images)
    assert strip.shape == (204, 960, 3)
    for i, key in enumerate(("wrist_l", "overhead", "wrist_r")):
        name = f"video.{key}"
        np.testing.assert_array_equal(strip[28:, i * 320 : (i + 1) * 320], originals[name][:176, :320])
        np.testing.assert_array_equal(images[name], originals[name])
