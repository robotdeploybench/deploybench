import json
import os

import pytest


@pytest.mark.mujoco
@pytest.mark.slow
@pytest.mark.parametrize("fps", [30, 20])
def test_lerobot_round_trip(tmp_path, fps):
    os.environ.setdefault("MUJOCO_GL", "egl")
    pytest.importorskip("mujoco")
    pytest.importorskip("mink")
    dataset = pytest.importorskip("lerobot.datasets.lerobot_dataset")
    from deploybench.cli import main

    args = ["demos", "collect", "artichoke", "--seeds", "100:102", "--seconds", "0.4", "--out", str(tmp_path)]
    if fps != 30:
        args.extend(["--fps", str(fps)])
    assert main(args) == 0
    assert main(["demos", "verify", "artichoke", "--out", str(tmp_path)]) == 0
    root = tmp_path / "artichoke"
    data = dataset.LeRobotDataset("deploybench/artichoke", root=root / "lerobot", video_backend="pyav")
    summary = json.loads((root / "summary.json").read_text())
    assert summary["fps"] == fps and summary["backend"] == "mujoco"
    assert summary["mode"] == "ocbench"
    assert all(json.loads(line)["batch_size"] == 10 for line in (root / "episodes.jsonl").read_text().splitlines())
    start = round(0.4 * fps)
    assert len(data) == 2 * start
    assert data[start]["observation.images.overhead"].shape == (3, 240, 320)
    assert data[start]["frame_index"].item() == 0


@pytest.mark.mujoco
@pytest.mark.slow
def test_ocbench_segment_round_trip(tmp_path):
    """A short temporary fixture includes the intentional miss, correction and dwell."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    pytest.importorskip("mujoco")
    pytest.importorskip("mink")
    pytest.importorskip("lerobot.datasets.lerobot_dataset")
    from deploybench.cli import main

    args = [
        "demos",
        "collect",
        "box_packing",
        "--seeds",
        "100:101",
        "--timeout",
        "4",
        "--mistake-probability",
        "1",
        "--pause-probability",
        "1",
        "--out",
        str(tmp_path),
    ]
    assert main(args) == 0
    verify = ["demos", "verify", "box_packing", "--out", str(tmp_path)]
    assert main(verify) == 0
    root = tmp_path / "box_packing"
    log = root / "episodes.jsonl"
    record = json.loads(log.read_text())
    meta = record["ocbench"]
    kinds = {d["kind"] for d in meta["decisions"]}
    assert {"strategy", "grasp", "transfer", "mistake", "recovery", "pause"} <= kinds
    assert meta["segments"][-1]["end"] == record["frames"] == 120
    features = json.loads((root / "lerobot/meta/info.json").read_text())["features"]
    assert not any("ocbench" in name or "privileged" in name for name in features)
    meta["segments"][0]["end"] += 1
    log.write_text(json.dumps(record) + "\n")
    with pytest.raises(ValueError, match="subtask frame range"):
        main(verify)


@pytest.mark.mujoco
@pytest.mark.slow
def test_collect_resume_without_replaying_completed_seed(tmp_path, monkeypatch):
    os.environ.setdefault("MUJOCO_GL", "egl")
    pytest.importorskip("mujoco")
    pytest.importorskip("mink")
    dataset = pytest.importorskip("lerobot.datasets.lerobot_dataset")
    from deploybench.cli import main
    from deploybench.scripts import demos

    original = demos.rollout
    calls = []

    def interrupt(task, env, expert, seed, *args, **kwargs):
        calls.append(seed)
        result = original(task, env, expert, seed, *args, **kwargs)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return result

    monkeypatch.setattr(demos, "rollout", interrupt)
    args = [
        "demos",
        "collect",
        "box_packing",
        "--seeds",
        "100:104",
        "--timeout",
        "0.4",
        "--hours",
        "0.0002",
        "--out",
        str(tmp_path),
    ]
    with pytest.raises(KeyboardInterrupt):
        main(args)
    checkpoint = tmp_path / ".box_packing.inprogress/000000"
    first = next((checkpoint / "lerobot/videos").rglob("*.mp4"))
    inode = first.stat().st_ino
    assert main(args) == 0
    assert main(args) == 0
    assert calls == [100, 101, 101]
    assert main(["demos", "verify", "box_packing", "--out", str(tmp_path)]) == 0
    root = tmp_path / "box_packing/lerobot"
    assert (root / first.relative_to(checkpoint / "lerobot")).stat().st_ino == inode
    data = dataset.LeRobotDataset("deploybench/box_packing", root=root, video_backend="pyav")
    assert len(data) == 24
    assert data[12]["episode_index"].item() == 1
    assert data[23]["index"].item() == 23
    stats = json.loads((root / "meta/stats.json").read_text())
    assert stats["index"]["mean"] == [11.5]
    assert stats["episode_index"]["max"] == [1]


@pytest.mark.mujoco
@pytest.mark.slow
def test_panda_parallel_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setenv("MUJOCO_GL", "egl")
    for module in ("mujoco", "mink", "lerobot.datasets.lerobot_dataset"):
        pytest.importorskip(module)
    from deploybench.cli import main

    robot = "franka_panda_pair_robotiq2f85"
    args = ["camshaft", "--robot", robot, "--out", str(tmp_path)]
    flags = ["--seeds", "100:101", "--seconds", "0.4", "--hours", "0.00001", "--workers", "1"]
    assert main(["demos", "collect", *args, *flags]) == 0
    assert main(["demos", "verify", *args]) == 0
    folder = tmp_path / "camshaft"
    info = json.loads((folder / "lerobot/meta/info.json").read_text())
    assert info["robot_type"] == robot
    assert info["features"]["observation.state"]["shape"] == [16]
    assert json.loads((folder / "summary.json").read_text())["robot"] == robot
