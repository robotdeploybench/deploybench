"""Run the real Inspect and MuJoCo contracts with a deterministic action expert stand-in."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest


@pytest.mark.mujoco
def test_local_yam_probe(monkeypatch):
    monkeypatch.setenv("MUJOCO_GL", "egl")
    for module in ("mujoco", "mink", "inspect_robots_yam", "yaml"):
        pytest.importorskip(module)
    from deploybench.evaluation.cli import read_settings
    from deploybench.evaluation.design import design
    from deploybench.evaluation.preflight import check_local
    from deploybench.policies.molmoact2.local import LocalMolmo

    settings = read_settings(Path(__file__).resolve().parents[2] / "configs/molmoact2-yam.yaml")
    plan = design(["molmoact2"], settings)
    client = LocalMolmo.__new__(LocalMolmo)

    def predict(images, state, goal, *, num_steps):
        assert num_steps == 10 and goal == plan["agent"]["goals"]["BoxPacking-v0"]
        actions = np.tile(state, (30, 1))
        actions[:, 6] = np.linspace(0, 1, 30)
        actions[:, 13] = 1 - actions[:, 6]
        return actions

    client.model = SimpleNamespace(predict=predict, generator=Mock())
    result = check_local(plan, client, "BoxPacking-v0", 8)
    client.model.generator.manual_seed.assert_called_once_with(8)
    assert result["simulated_s"] == pytest.approx(1)
    assert result["first_target"][6::7] == [0, 1]

    # A valid shape and three distinct frames are insufficient if the wrists are swapped.
    from deploybench.evaluation import adapters

    render = adapters.rgb

    def swapped(env, width, height):
        top, left, right = render(env, width, height)
        return [top, right, left]

    monkeypatch.setattr(adapters, "rgb", swapped)
    with pytest.raises(ValueError, match="camera order"):
        check_local(plan, client, "BoxPacking-v0", 8)


@pytest.mark.parametrize(
    ("name", "key", "steps", "ticks"),
    [
        ("pi0.5", "pi05", 30, 20),
        ("gr00t-n1.7", "groot", 16, 11),
        ("lingbot-vla-v2-6b", "lingbot", 30, 20),
        ("g0.5", "g05", 32, 21),
    ],
)
def test_open_track_chunk_at_native_horizon(name, key, steps, ticks, monkeypatch):
    monkeypatch.setenv("MUJOCO_GL", "egl")
    for module in ("mujoco", "mink", "inspect_robots_yam", "yaml"):
        pytest.importorskip(module)
    from deploybench.evaluation.cli import read_settings
    from deploybench.evaluation.design import design
    from deploybench.evaluation.preflight import check_local
    from deploybench.policies.yam_local import Client

    cfg = read_settings(Path(__file__).resolve().parents[2] / f"configs/{key}-yam.yaml")
    plan = design([name], cfg)
    channel = Mock()
    raw = np.zeros((steps, 14), dtype=np.float32)
    raw[:, 6] = np.linspace(0, 1, steps)
    raw[:, 13] = 1 - raw[:, 6]
    channel.recv.side_effect = ["reset", raw]
    evidence = check_local(plan, Client(name, channel), "BoxPacking-v0", 9)
    assert evidence["ticks"] == ticks and evidence["simulated_s"] == pytest.approx(ticks / 20)
    assert evidence["native_steps"] == steps and channel.send.call_count == 2
