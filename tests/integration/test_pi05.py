from contextlib import nullcontext
from unittest.mock import Mock, call

import numpy as np
import pytest

from deploybench.cli import main, verify_run
from deploybench.core.results import read_run
from deploybench.policies.pi05 import CHECKPOINT, runner


@pytest.mark.mujoco
def test_pi05_recording(tmp_path, monkeypatch):
    monkeypatch.setenv("MUJOCO_GL", "egl")
    pytest.importorskip("mujoco")
    pytest.importorskip("mink")
    video = pytest.importorskip("imageio.v2")
    pytest.importorskip("imageio_ffmpeg")
    model = Mock()
    model.predict.return_value = np.zeros((50, 14))
    load = Mock(return_value=nullcontext(model))
    monkeypatch.setattr(runner, "load_model", load)
    args = ["pi05", "--prompt", "Pack", "--seconds", "0.2", "--out", str(tmp_path), "--save-video", "all"]
    assert main([*args, "--episodes", "2", "--seed", "5", "--horizon", "2"]) == 0
    load.assert_called_once()
    assert model.reset.call_args_list == [call(5), call(6)]
    assert model.predict.call_count == 4
    folders = list(tmp_path.iterdir())
    assert len(folders) == 2
    for folder in folders:
        assert verify_run(folder)[0]
        manifest, _, _ = read_run(folder)
        assert manifest["controller"]["weights"] == CHECKPOINT
        assert manifest["controller"]["config"]["action_hz"] == 50
        with video.get_reader(folder / "video.mp4") as reader:
            assert reader.count_frames() == 2
            assert reader.get_meta_data()["size"] == (960, 240)
