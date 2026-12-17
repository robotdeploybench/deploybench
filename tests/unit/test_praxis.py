"""Praxis YAM contract tests without CUDA or model downloads."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from deploybench.cli import main
from deploybench.evaluation.design import design
from deploybench.policies import InvalidCommand
from deploybench.policies.praxis import CHECKPOINT, REVISION, worker


def test_nvfp4_downloads(monkeypatch):
    cuda = Mock()
    cuda.get_device_capability.return_value = (8, 6)
    hub = Mock()
    pipeline = Mock()
    for module, value in {
        "torch": SimpleNamespace(cuda=cuda),
        "huggingface_hub": hub,
        "praxis.model": SimpleNamespace(SamplerSettings=Mock()),
        "praxis.pipeline": SimpleNamespace(PraxisPipeline=pipeline),
    }.items():
        monkeypatch.setitem(sys.modules, module, value)
    with pytest.raises(RuntimeError, match="NVFP4"):
        worker.load_pipeline(CHECKPOINT, REVISION)
    hub.snapshot_download.assert_not_called()
    cuda.get_device_capability.return_value = (12, 0)
    worker.load_pipeline(CHECKPOINT, REVISION)
    hub.snapshot_download.assert_any_call("runwayml/praxis-1-yam-nvfp4", revision=REVISION)
    assert hub.snapshot_download.call_args.args == ("Qwen/Qwen3.5-2B",)
    assert hub.hf_hub_download.call_args.args == ("Wan-AI/Wan2.2-TI2V-5B", "Wan2.2_VAE.pth")
    assert pipeline.call_args.kwargs["routed_precision"] == "nvfp4"


def test_plan_and_horizon():
    name = "praxis-1-yam-nvfp4"
    settings = {"profile": "preview", "models": {name: {"gpu_usd_hour": 2, "latency_s": 1}}}
    plan = design([name], settings)
    row = plan["models"][name]
    assert row["checkpoint"] == CHECKPOINT and row["input_wh"] == [416, 260]
    # One call per simulated second, rounded up separately for each order.
    assert plan["estimated_calls"] == 3 * (958 + 463 + 692 + 1011 + 326)
    assert plan["estimated_usd"] == pytest.approx(5.75)
    settings["models"][name]["chunk_ticks"] = 29
    with pytest.raises(ValueError, match="28"):
        design([name], settings)


def test_cli(monkeypatch, tmp_path):
    pytest.importorskip("scipy")
    from deploybench.policies.praxis import runner

    run = Mock()
    monkeypatch.setattr(runner, "run_praxis", run)
    monkeypatch.setenv("MUJOCO_GL", "egl")
    args = ["praxis", "--out", str(tmp_path), "--prompt", "Pack", "--offline"]
    assert main(args) == 0
    opts = run.call_args.args[0]
    assert opts.revision == REVISION and opts.offline and opts.device == "cuda:0"
    with pytest.raises(SystemExit):
        main(args + ["--horizon", "29"])


def test_rig_geometry_resampling_and_validation():
    pytest.importorskip("scipy")
    from deploybench.policies.praxis.controller import VIEWS, Rig
    from deploybench.tasks._control_utils import quat_matrix

    rig = Rig(SimpleNamespace(robot_pos=[1, 2, 3], robot_quat=[1, 0, 0, 0]))
    obs = dict(tcp_pos=np.array([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]]), tcp_quat=np.tile([1, 0, 0, 0], (2, 1)))
    inputs = rig.observation({f"video.{role}": np.zeros((1, 1, 3)) for role in VIEWS}, obs, [1, 0])
    np.testing.assert_allclose(inputs["robot_state.left.ee_pose"][0, :3], [0.3, 0, 0.3095])
    assert inputs["grip.left"][0] == 0 and inputs["grip.right"][0] == pytest.approx(0.95)
    poses = np.tile(np.r_[0.3, 0, 0.3095, np.diag([-1, -1, 1]).ravel()], (21, 1))
    poses[:, 0] += np.arange(21) * 0.01
    result = {"left": (poses, np.zeros(21)), "right": (poses, np.ones(21))}
    rows = rig.actions(result)
    assert rows.shape == (28, 16)
    np.testing.assert_allclose(rows[[0, 1, -1], 0], [1, 1.005, 1.2])
    np.testing.assert_allclose(rows[-1, 1:3], [2, 3])
    np.testing.assert_allclose(quat_matrix(rows[-1, 3:7]), np.eye(3))
    np.testing.assert_allclose(rows[:, 7], -1)
    np.testing.assert_allclose(rows[:, 15], 0.0475 * 2 / (0.95 * 0.0525) - 1)
    for bad in (poses[:-1], poses * np.nan, np.zeros_like(poses)):
        with pytest.raises(InvalidCommand):
            rig.actions({**result, "left": (bad, np.zeros(21))})
