import json
from concurrent.futures import Future
from types import SimpleNamespace

import pytest

from deploybench.cli import main
from deploybench.demonstrations import parallel


@pytest.mark.parametrize(
    "flags",
    [
        ["--workers", "0"],
        ["--out", "same", "--trajectories", "same"],
        ["--batch-size", "8"],
        ["--renderer", "mjwarp", "--batch-size", "-1"],
        ["--devices", "0", "0"],
        ["--devices", "-1"],
        ["--worlds", "4"],
        ["--renderers", "0"],
        ["--worlds", "0", "--backend", "steel"],
        ["--backend", "steel", "--workers", "2"],
    ],
)
def test_invalid_parallel_options(flags):
    with pytest.raises(SystemExit):
        main(["demos", "collect", "box_packing", *flags])


def test_bounded_ordered_scheduler(tmp_path, monkeypatch):
    submitted = []
    routed = []
    executors = []

    class Pool:
        def __init__(self, workers, **kwargs):
            self.device = kwargs.get("initargs", (None,))[0]
            executors.append(self)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def submit(self, fn, *args):
            future = Future()
            if fn is parallel._simulate:
                path, seed, _ = args
                path.touch()
                submitted.append(seed)
                future.set_result({"frames": 10})
            elif fn is parallel._export:
                path, _, index, seed, *_ = args
                path.mkdir()
                routed.append((index, seed, self.device))
                future.set_result(None)
            return future

    monkeypatch.setattr(parallel, "ProcessPoolExecutor", Pool)
    args = SimpleNamespace(
        workers=2, devices=[0, 2], trajectories=None, renderer="mujoco", seeds=range(100, 2**31), batch_size=32
    )
    existing = tmp_path / "000001"
    existing.mkdir()
    (existing / "record.json").write_text(json.dumps({"frames": 15}))
    paths = list(parallel.episodes(args, tmp_path, {"command": "collect"}, 36))
    assert len(executors) == 3
    assert [p.name for p in paths] == [f"{i:06d}" for i in range(4)]
    assert routed == [(0, 100, 0), (2, 102, 0), (3, 103, 2)]
    assert 101 not in submitted
    assert max(submitted) <= 105
    assert not (tmp_path / "trajectories/100.npz").exists()


def test_renderers_share_each_gpu(tmp_path, monkeypatch):
    started = []

    class Pool:
        def __init__(self, workers, **kwargs):
            self.name = len(started)
            started.append(kwargs.get("initargs", (None,))[0])

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def submit(self, fn, *args):
            future = Future()
            if fn is parallel._export:
                args[0].mkdir()
                (args[0] / "renderer").write_text(str(self.name))
            elif fn is parallel._simulate:
                args[0].touch()
            future.set_result({"frames": 10})
            return future

    monkeypatch.setattr(parallel, "ProcessPoolExecutor", Pool)
    args = SimpleNamespace(
        workers=2,
        devices=[0, 1],
        renderers=2,
        trajectories=None,
        renderer="mujoco",
        seeds=range(100, 108),
        batch_size=8,
    )
    paths = list(parallel.episodes(args, tmp_path, {"command": "collect"}, 80))
    assert started == [None, 0, 1, 0, 1]  # One simulation pool, then two renderers per GPU.
    assert [p.name for p in paths] == [f"{i:06d}" for i in range(8)]
    assert [int((p / "renderer").read_text()) for p in paths] == [1, 2, 3, 4] * 2


@pytest.mark.parametrize(
    ("workers", "vram", "ram", "expected"),
    [
        (16, 24000, 45000, 128),  # RTX 4090 host
        (16, 48000, 200000, 128),
        (6, 4000, 11000, 8),  # 8 GiB laptop shared with a desktop
        (2, 4000, 11000, 16),
        (6, 2100, 64000, 1),
    ],
)
def test_auto_worlds_fit_both_memories(workers, vram, ram, expected):
    from deploybench.demonstrations.steel_pool import auto_worlds

    assert auto_worlds(workers, vram=vram, ram=ram) == expected


def test_oversized_runs_are_refused_before_starting():
    from deploybench.demonstrations.steel_pool import check_memory

    check_memory(64, 16, vram=24000, ram=45000)
    check_memory(16, 12, vram=24000, ram=45000, planner=True)
    with pytest.raises(MemoryError):
        check_memory(64, 16, vram=24000, ram=45000, planner=True)
    for free in (dict(vram=24000, ram=18000), dict(vram=4000, ram=45000)):
        with pytest.raises(MemoryError, match="--worlds auto"):
            check_memory(64, 16, **free)


def test_steel_seeds_alternate_between_devices(tmp_path, monkeypatch):
    from deploybench.demonstrations import steel_pool

    log = []

    class Pool:
        def __init__(self, config, episode, worlds, workers, *, device):
            self.device = device
            assert (worlds, workers) == (2, 3 // 2)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def submit(self, path, seed, config):
            assert path is None
            log.append((self.device, seed))
            future = Future()
            future.set_result({"frames": 10, "seed": seed})
            return future

    monkeypatch.setattr(steel_pool, "SteelPool", Pool)
    monkeypatch.setattr(steel_pool, "gpu_name", lambda device: f"gpu-{device}")
    monkeypatch.setattr(steel_pool, "free_memory", lambda device: dict(vram=24000, ram=45000))
    args = SimpleNamespace(workers=3, worlds=2, devices=[0, 1], trajectories=None, seeds=range(100, 107))
    paths = list(
        parallel.episodes(args, tmp_path, {"command": "validate", "task": "t", "fps": 30, "backend": "steel"}, 0)
    )
    assert sorted(log) == [(0, 100), (0, 102), (0, 104), (0, 106), (1, 101), (1, 103), (1, 105)]
    assert [json.loads((p / "record.json").read_text())["seed"] for p in paths] == list(range(100, 107))


@pytest.mark.parametrize("backend", ["mujoco", "steel"])
def test_cached_validation_needs_no_simulation_pool(tmp_path, monkeypatch, backend):
    import numpy as np

    pytest.importorskip("mujoco")

    def unexpected(*args):
        pytest.fail("a cache hit should not start a solver")

    for name in ("_MujocoProducers", "_SteelProducers"):
        monkeypatch.setattr(parallel, name, unexpected)
    cache = tmp_path / "cache" / "box_packing"
    cache.mkdir(parents=True)
    config = dict(task="box_packing", backend=backend, fps=30)
    record = dict(seed=100, frames=2, physics_dt=0.005)
    np.savez(cache / "100.npz", config=json.dumps(config), record=json.dumps(record), qpos=np.zeros((2, 3)))
    args = SimpleNamespace(task="box_packing", trajectories=cache.parent, seeds=range(100, 101))
    work = tmp_path / "work"
    work.mkdir()
    with pytest.raises(ValueError, match="Trajectory mismatch"):
        list(parallel.episodes(args, work, dict(config, command="validate", fps=20), 0))
    paths = list(parallel.episodes(args, work, dict(config, command="validate"), 0))
    assert json.loads((paths[0] / "record.json").read_text()) == dict(record, episode_index=0, cameras={})
    assert (cache / "100.npz").exists()


def test_parallel_validation_skips_unrequested_trajectories(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    def validate(task, env, expert, seed, mode, limit, writer, **kwargs):
        assert writer is None
        return dict(seed=seed, frames=limit)

    monkeypatch.setattr(parallel, "ProcessPoolExecutor", lambda workers, **kwargs: ThreadPoolExecutor(workers))
    monkeypatch.setattr(parallel, "_station", lambda *_: (SimpleNamespace(sim=SimpleNamespace(dt=0.005)), object))
    monkeypatch.setattr(parallel, "rollout", validate)
    args = SimpleNamespace(workers=2, trajectories=None, seeds=range(100, 103))
    config = dict(command="validate", task="box_packing", fps=30, backend="mujoco", mode="raw", limit_s=1)
    paths = list(parallel.episodes(args, tmp_path, config, 0))
    assert not (tmp_path / "trajectories").exists()
    assert [json.loads((p / "record.json").read_text()) for p in paths] == [
        dict(seed=seed, frames=30, episode_index=i, physics_dt=0.005, cameras={}) for i, seed in enumerate(args.seeds)
    ]
    # A completed checkpoint still resumes without replaying the expert.
    monkeypatch.setattr(parallel, "rollout", lambda *_args, **_kwargs: pytest.fail("already validated"))
    assert list(parallel.episodes(args, tmp_path, config, 0)) == paths


@pytest.mark.parametrize(
    "count,expected",
    [(1, [(0, 1)]), (5, [(0, 3), (1, 2)]), (100, [(0, 8), (1, 8)])],
)
def test_steel_auto_sizes_each_device_for_its_seeds(monkeypatch, count, expected):
    from contextlib import ExitStack, nullcontext

    from deploybench.demonstrations import steel_pool

    allocations = []

    def pool(config, episode, worlds, workers, *, device):
        allocations.append((device, worlds))
        return nullcontext()

    monkeypatch.setattr(steel_pool, "SteelPool", pool)
    monkeypatch.setattr(steel_pool, "gpu_name", lambda device: "test")
    monkeypatch.setattr(steel_pool, "free_memory", lambda device: dict(vram=2400, ram=45000))
    args = SimpleNamespace(workers=4, worlds="auto", devices=[0, 1], seeds=range(100, 100 + count))
    with ExitStack() as stack:
        producers = parallel._SteelProducers(stack, args, {"task": "box_packing", "fps": 30})
        assert allocations == expected
        assert producers.capacity == sum(worlds for _, worlds in expected)
