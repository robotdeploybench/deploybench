"""Exercise the Dream-1 CLI and YAM simulation without network access."""

from unittest.mock import patch

import pytest

from deploybench.cli import main, verify_run


@pytest.mark.mujoco
def test_dream1_session(tmp_path, monkeypatch):
    monkeypatch.setenv("MUJOCO_GL", "egl")
    pytest.importorskip("mujoco")
    pytest.importorskip("mink")
    dream = pytest.importorskip("dream")
    output = tmp_path / "dream1"
    with patch.object(dream, "DreamClient") as client:
        policy = client.return_value.__enter__.return_value
        policy.get_action.return_value = {"q_l_chunk": [[0] * 7] * 2, "q_r_chunk": [[0] * 7] * 2}
        args = ["dream1", "--seconds", "0.1", "--prompt", "Pack a box", "--no-nvidia", "--out", str(output)]
        assert main(args) == 0

    policy.get_action.assert_called_once()
    assert policy.set_observation.call_count == 2
    frames, state = policy.set_observation.call_args.args
    assert set(frames) == {"video.overhead", "video.wrist_l", "video.wrist_r"}
    assert state["prompt"] == "Pack a box"
    ok, problems = verify_run(output)
    assert ok, problems


@pytest.mark.mujoco
def test_dream1_aloha_cli(tmp_path, monkeypatch):
    from deploybench.core.results import read_run

    monkeypatch.setenv("MUJOCO_GL", "egl")
    pytest.importorskip("mujoco")
    pytest.importorskip("mink")
    dream = pytest.importorskip("dream")
    output = tmp_path / "aloha"
    args = [
        "dream1",
        "--task",
        "BoxFolding-v0",
        "--robot",
        "aloha_bimanual",
        "--seconds",
        "0.05",
        "--prompt",
        "Fold",
        "--no-nvidia",
        "--out",
        str(output),
    ]
    with patch.object(dream, "DreamClient") as client:
        policy = client.return_value.__enter__.return_value

        def echo():
            state = policy.set_observation.call_args.args[1]
            return {
                "per_key": {"action." + k[6:]: [v] for k, v in state.items() if "_eef_" in k or k.endswith("_grip")}
            }

        policy.get_action.side_effect = echo
        assert main(args) == 0
        assert policy.policy.call_args.args[0]["robot"] == "other_embodiment"
    assert verify_run(output)[0]
    manifest, _, _ = read_run(output)
    assert manifest["embodiment"] == "aloha_bimanual"
    assert manifest["controller"]["config"]["control_mode"] == "eef_abs_pose"


@pytest.mark.mujoco
def test_dream1_records_episodes(tmp_path, monkeypatch):
    from deploybench.core.results import read_run

    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.setenv("MUJOCO_GL", "egl")
    pytest.importorskip("mujoco")
    pytest.importorskip("mink")
    dream = pytest.importorskip("dream")
    video = pytest.importorskip("imageio.v2")
    pytest.importorskip("imageio_ffmpeg")

    with patch.object(dream, "DreamClient") as client:
        policy = client.return_value.__enter__.return_value
        policy.get_action.return_value = {"q_l_chunk": [[0] * 7] * 2, "q_r_chunk": [[0] * 7] * 2}
        args = ["dream1", "--seconds", "0.1", "--prompt", "Pack", "--out", str(tmp_path), "--save-video"]
        assert main([*args, "all", "--episodes", "2", "--seed", "4"]) == 0
        assert main(args) == 0
    assert client.call_count == 3
    recordings = []
    for folder in tmp_path.iterdir():
        assert verify_run(folder)[0]
        manifest, _, _ = read_run(folder)
        with video.get_reader(folder / "video.mp4") as reader:
            assert reader.count_frames() == 1
            recordings.append((manifest["protocol"]["seed"], reader.get_meta_data()["size"]))
    assert sorted(recordings) == [(0, (960, 720)), (4, (960, 240)), (5, (960, 240))]
