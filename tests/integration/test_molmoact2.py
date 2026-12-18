"""Exercise the YAM bridge in every compatible task without weights or CUDA."""

from unittest.mock import Mock

import numpy as np
import pytest

from deploybench.core.registry import build, registered_tasks
from deploybench.embodiments.catalog import ids_for_task
from deploybench.policies.molmoact2.controller import MolmoController

YAM = "i2rt_yam_bimanual"


@pytest.mark.mujoco
@pytest.mark.slow
@pytest.mark.parametrize("task", [task for task in registered_tasks() if YAM in ids_for_task(task)])
def test_yam_inference(task, monkeypatch):
    monkeypatch.setenv("MUJOCO_GL", "egl")
    pytest.importorskip("mujoco")
    pytest.importorskip("mink")
    env = build(task, robot=YAM)
    try:
        obs, _ = env.reset(seed=0)
        model = Mock()
        controller = MolmoController(model, "Pack", 2)
        controller.reset(env, obs)
        assert env.control_mode == "joint_pos"
        model.predict.return_value = np.zeros((30, 14))
        row = controller.act(obs)
        images, state, prompt = model.predict.call_args.args
        assert prompt == "Pack"
        assert set(images) == {"video.overhead", "video.wrist_l", "video.wrist_r"}
        assert all(frame.shape == (360, 640, 3) for frame in images.values())
        assert state.dtype == np.float32
        np.testing.assert_allclose(state.reshape(2, 7)[:, :6], obs["robot_qpos"].reshape(2, 6))
        assert np.all((0 <= state[6::7]) & (state[6::7] <= 1))
        obs, *_ = env.step(row)
        controller.act(obs)
        assert model.predict.call_count == 1
        controller.act(obs)
        assert model.predict.call_count == 2
        controller.reset(env, obs)
        controller.act(obs)
        assert model.predict.call_count == 3
    finally:
        env.close()


@pytest.mark.mujoco
def test_molmo_cli(tmp_path, monkeypatch):
    """Run the CLI through Transformers with only the checkpoint and CUDA stubbed."""
    from unittest.mock import patch

    from deploybench.cli import main, verify_run
    from deploybench.core.results import read_run
    from deploybench.policies.molmoact2 import CHECKPOINT, NORM_TAG, REVISION

    monkeypatch.setenv("MUJOCO_GL", "egl")
    pytest.importorskip("mujoco")
    pytest.importorskip("mink")
    pytest.importorskip("transformers")
    torch = pytest.importorskip("torch")
    from deploybench.policies.molmoact2 import model

    output = tmp_path / "session"
    with (
        patch.object(model, "snapshot_download") as download,
        patch.object(model.AutoProcessor, "from_pretrained"),
        patch.object(model.AutoModelForImageTextToText, "from_pretrained") as load,
        patch.object(model.torch.cuda, "is_available", return_value=True),
        patch.object(model.torch, "Generator"),
    ):
        predict = load.return_value.eval.return_value.predict_action
        predict.return_value.actions = torch.zeros(1, 30, 14)
        assert main(["molmoact2", "--seconds", "0.1", "--prompt", "Pack", "--no-nvidia", "--out", str(output)]) == 0
    download.assert_called_once_with(CHECKPOINT, revision=REVISION)
    predict.assert_called_once()
    query = predict.call_args.kwargs
    assert query["task"] == "Pack" and query["norm_tag"] == NORM_TAG
    assert query["inference_action_mode"] == "continuous"
    assert [image.size for image in query["images"]] == [(640, 360)] * 3
    assert verify_run(output)[0]
    manifest, _, _ = read_run(output)
    assert manifest["controller"]["version"] == REVISION
    assert manifest["controller"]["weights"] == CHECKPOINT


@pytest.mark.mujoco
def test_record_episodes(tmp_path, monkeypatch):
    from deploybench.cli import main, verify_run
    from deploybench.core.results import read_run

    monkeypatch.setenv("MUJOCO_GL", "egl")
    pytest.importorskip("mujoco")
    pytest.importorskip("mink")
    pytest.importorskip("transformers")
    pytest.importorskip("torch")
    video = pytest.importorskip("imageio.v2")
    pytest.importorskip("imageio_ffmpeg")
    from deploybench.policies.molmoact2 import runner

    load = Mock()
    monkeypatch.setattr(runner, "MolmoModel", load)
    load.return_value.predict.return_value = np.zeros((30, 14))
    args = ["molmoact2", "--prompt", "Pack", "--seconds", "0.2", "--out", str(tmp_path), "--save-video"]
    assert main([*args, "--episodes", "2"]) == 0
    load.assert_called_once()
    assert main([*args, "all"]) == 0
    recordings = []
    for folder in tmp_path.iterdir():
        assert verify_run(folder)[0]
        manifest, _, _ = read_run(folder)
        with video.get_reader(folder / "video.mp4") as reader:
            assert reader.count_frames() == 2
            recordings.append((manifest["protocol"]["seed"], reader.get_meta_data()["size"][1]))
    assert sorted(recordings) == [(0, 240), (0, 720), (1, 720)]
