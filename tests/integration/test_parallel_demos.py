import json
import os

import numpy as np
import pytest

from deploybench.demonstrations import TASKS, station

pytestmark = [pytest.mark.mujoco, pytest.mark.slow]


@pytest.mark.parametrize("task", TASKS)
def test_reconstruct_preaction_poses(tmp_path, task):
    os.environ.setdefault("MUJOCO_GL", "egl")
    pytest.importorskip("mujoco")
    pytest.importorskip("mink")
    from deploybench.demonstrations.trajectory import Playback, Trajectory, load

    env, _ = station(task)
    try:
        trace = Trajectory(env)
        player = Playback(env)
        obs, _ = env.reset(100)
        expected = []
        for frame in range(3):
            action = env.hold_action()
            trace.add(frame, obs, action, action)
            sim = env.sim
            sim._sync_kinematics()
            expected.append(
                [
                    a.copy()
                    for a in (
                        sim.data.geom_xpos,
                        sim.data.geom_xmat,
                        sim.data.cam_xpos,
                        sim.data.cam_xmat,
                        sim.data.light_xpos,
                        sim.data.light_xdir,
                        sim.model.geom_group,
                        sim.model.geom_rgba,
                    )
                ]
            )
            obs, *_ = env.step(action)
        path = tmp_path / "sample.npz"
        trace.save(path, dict(seed=100, frames=3), dict(task=task))
        with pytest.raises(ValueError, match="mismatch"):
            load(path, 101, dict(task=task))
        with pytest.raises(ValueError, match="mismatch"):
            load(path, 100, dict(task="unknown"))
        _, rows = load(path, 100, dict(task=task))
        sim.reset()
        for i in [2, 0, 1]:
            player.restore(rows, i)
            actual = (
                sim.data.geom_xpos,
                sim.data.geom_xmat,
                sim.data.cam_xpos,
                sim.data.cam_xmat,
                sim.data.light_xpos,
                sim.data.light_xdir,
                sim.model.geom_group,
                sim.model.geom_rgba,
            )
            for x, y in zip(actual, expected[i], strict=True):
                np.testing.assert_allclose(x, y, atol=1e-12, rtol=0)
    finally:
        env.close()


def test_parallel_resume_and_rerender(tmp_path, monkeypatch):
    os.environ.setdefault("MUJOCO_GL", "egl")
    pytest.importorskip("mujoco")
    pytest.importorskip("mink")
    dataset = pytest.importorskip("lerobot.datasets.lerobot_dataset")
    from deploybench.cli import main
    from deploybench.scripts import demos

    task = "box_packing"
    cache = tmp_path / "traces"
    out = tmp_path / "first"
    flags = [
        "demos",
        "collect",
        task,
        "--seeds",
        "100:104",
        "--timeout",
        "0.4",
        "--hours",
        "0.0002",
        "--workers",
        "2",
        "--trajectories",
        str(cache),
        "--renderer",
        "mujoco",
    ]
    validation = tmp_path / "validated"
    assert (
        main(
            [
                "demos",
                "validate",
                task,
                "--seeds",
                "100:104",
                "--timeout",
                "0.4",
                "--workers",
                "2",
                "--trajectories",
                str(cache),
                "--out",
                str(validation),
            ]
        )
        == 0
    )
    assert not (validation / task / "lerobot").exists()
    planned = {p: p.stat().st_mtime_ns for p in cache.rglob("*.npz")}
    assert len(planned) == 4
    command = [*flags, "--out", str(out)]

    def interrupt(*args):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(demos, "assemble", interrupt)
        with pytest.raises(KeyboardInterrupt):
            main(command)
    work = out / ".box_packing.inprogress"
    first = next((work / "000000/lerobot/videos").rglob("*.mp4"))
    inode = first.stat().st_ino
    assert main(command) == 0
    assert main(command) == 0
    assert (out / task / first.relative_to(work / "000000")).stat().st_ino == inode
    assert main(["demos", "verify", task, "--out", str(out)]) == 0
    assert json.loads((out / task / "summary.json").read_text())["episodes"] == 2
    data = dataset.LeRobotDataset("deploybench/box_packing", root=out / task / "lerobot", video_backend="pyav")
    assert len(data) == 24 and data[12]["episode_index"].item() == 1
    before = {p: p.stat().st_mtime_ns for p in cache.rglob("*.npz")}
    assert before == planned
    second = tmp_path / "second"
    assert main([*flags, "--out", str(second)]) == 0
    assert main(["demos", "verify", task, "--out", str(second)]) == 0
    assert before == {p: p.stat().st_mtime_ns for p in cache.rglob("*.npz")}
    assert (out / task / "episodes.jsonl").read_bytes() == (second / task / "episodes.jsonl").read_bytes()


def test_warp_projection_and_tail():
    os.environ.setdefault("MUJOCO_GL", "egl")
    pytest.importorskip("mujoco")
    pytest.importorskip("mink")
    pytest.importorskip("mujoco_warp")
    wp = pytest.importorskip("warp")
    if not wp.get_device().is_cuda:
        pytest.skip("requires a CUDA device")
    from deploybench.core.observations import YAM_CAMERAS
    from deploybench.demonstrations.trajectory import Trajectory
    from deploybench.demonstrations.warp_render import WarpPlayback

    env, _ = station("box_folding")
    try:
        player = WarpPlayback(env, YAM_CAMERAS, 2)
        trace = Trajectory(env)
        obs, _ = env.reset(100)
        reference = {k: env.render(camera, 320, 240) for k, camera in YAM_CAMERAS.items()}
        for frame in range(3):
            action = env.hold_action()
            trace.add(frame, obs, action, action)
            obs, *_ = env.step(action)
        output = list(player.render(trace.rows, YAM_CAMERAS))
        assert len(output) == 3
        for key, image in reference.items():
            rgb = output[0][key]
            assert rgb.shape == (240, 320, 3) and rgb.dtype == np.uint8
            # A cropped wrist projection raises this scene's mean error above 30.
            assert np.abs(rgb.astype(np.int16) - image).mean() < 12
    finally:
        env.close()


def test_merge_matches_one_collection(tmp_path):
    os.environ.setdefault("MUJOCO_GL", "egl")
    pytest.importorskip("mink")
    dataset = pytest.importorskip("lerobot.datasets.lerobot_dataset")
    pq = pytest.importorskip("pyarrow.parquet")
    from deploybench.cli import main

    task = "box_packing"

    def collect(name, seeds, *extra):
        flags = ["--seeds", seeds, "--timeout", "0.4", "--hours", "0.01", "--workers", "1", "--renderer", "mujoco"]
        assert main(["demos", "collect", task, *flags, *extra, "--out", str(tmp_path / name)]) == 0
        return str(tmp_path / name)

    whole = collect("whole", "100:104", "--renderers", "2")
    a, b, late = collect("a", "100:102"), collect("b", "102:104"), collect("late", "103:104")
    merged = str(tmp_path / "merged")
    assert main(["demos", "merge", task, "--inputs", b, a, "--out", merged]) == 0
    assert main(["demos", "verify", task, "--out", merged]) == 0
    sets = [dataset.LeRobotDataset(f"deploybench/{task}", root=f"{r}/{task}/lerobot") for r in (whole, merged)]
    assert [d.meta.total_episodes for d in sets] == [4, 4]
    rows = [pq.read_table(f"{r}/{task}/lerobot/data").sort_by("index") for r in (whole, merged)]
    assert rows[0].equals(rows[1])
    for key, stats in sets[0].meta.stats.items():
        if key.startswith("observation.images"):
            continue  # Encoders may differ in the last bit between processes.
        for stat, value in stats.items():
            np.testing.assert_allclose(sets[1].meta.stats[key][stat], value, atol=1e-6, err_msg=f"{key} {stat}")
    logs = [(tmp_path / r / task / "episodes.jsonl").read_text() for r in ("whole", "merged")]
    assert logs[0] == logs[1]
    for inputs in ([a, late], [a, a]):
        with pytest.raises(ValueError, match="overlap or leave a gap"):
            main(["demos", "merge", task, "--inputs", *inputs, "--out", str(tmp_path / "bad")])
    assert not (tmp_path / "bad" / task).exists()
