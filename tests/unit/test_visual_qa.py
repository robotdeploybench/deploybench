"""Visual QA measurements and capture order without an OpenGL context or robot downloads."""

from unittest.mock import Mock

import numpy as np
import pytest

from deploybench.analysis import visual_qa as qa


def test_color_saturation_is_distinct_from_black_and_white():
    rgb = np.array([[[0, 0, 0], [255, 255, 255], [255, 0, 0], [80, 80, 80]]], dtype=np.uint8)
    stats = qa.exposure(rgb)
    assert stats["black_pct"] == stats["white_pct"] == 25
    assert stats["any_255_pct"] == stats["r_255_pct"] == 50
    assert stats["g_255_pct"] == stats["b_255_pct"] == 25
    assert stats["p50"] == pytest.approx((255 * 0.2126 + 80) / 2, abs=0.005)


def test_center_excludes_bright_surround():
    frame = np.full((8, 12, 3), 255, dtype=np.uint8)
    frame[2:6, 3:9] = 100
    assert qa.center(frame).shape == (4, 6, 3)
    assert qa.exposure(qa.center(frame))["p95"] == 100
    assert qa.exposure(frame)["white_pct"] == 75


@pytest.mark.mujoco
def test_capture_uses_one_reset_and_matched_views(tmp_path, monkeypatch):
    pytest.importorskip("mujoco")
    image = pytest.importorskip("PIL.Image")
    task = "BoxPacking-v0"
    env = Mock()
    env.sim.model.vis.global_.fovy = 45
    env.embodiment.id = "test"
    frames = []

    def render(cam, width, height):
        assert (width, height) == qa.SIZE
        frames.append(cam if isinstance(cam, str) else (tuple(cam.lookat), cam.distance, cam.azimuth, cam.elevation))
        return np.full((12, 16, 3), 20 + 100 * env.reset.call_count, dtype=np.uint8)

    env.sim.render.side_effect = render
    monkeypatch.setattr(qa, "build", lambda *args, **kwargs: env)
    stats = qa.capture(task, 9, tmp_path)
    env.reset.assert_called_once_with(seed=9)
    env.close.assert_called_once()
    assert frames == ["top", (qa.TARGETS[task], 1.28, 0, -66)] * 2
    assert stats["center-before"]["p50"] == 20
    assert stats["center-after"]["p50"] == 120
    assert len(list(tmp_path.glob("*.png"))) == 4
    qa.contact_sheet(tmp_path, {task: stats}, 9)
    with image.open(tmp_path / "sheet.png") as sheet:
        assert sheet.getpixel((100, 100)) == (20,) * 3
        assert sheet.getpixel((500, 100)) == (120,) * 3


@pytest.mark.mujoco
def test_capture_rejects_mismatched_fov_and_closes(tmp_path, monkeypatch):
    pytest.importorskip("mujoco")
    pytest.importorskip("PIL.Image")
    env = Mock()
    env.sim.model.vis.global_.fovy = 60
    monkeypatch.setattr(qa, "build", lambda *args, **kwargs: env)
    with pytest.raises(ValueError, match="field of view"):
        qa.capture("BoxPacking-v0", 0, tmp_path)
    env.close.assert_called_once()
    env.sim.render.assert_not_called()
