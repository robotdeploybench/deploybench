"""Bounded CPU trajectory producers, one persistent render/encode process per device."""

import atexit
import fcntl
import hashlib
import json
import multiprocessing as mp
import os
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from functools import lru_cache, partial
from importlib.metadata import distribution, version
from pathlib import Path
from time import perf_counter

from . import ROBOT, station
from .checkpoint import staging, write_json
from .record import Recorder
from .rollout import rollout


def settings(args):
    root = Path(__file__).resolve().parents[1]
    source = hashlib.sha256()
    for path in sorted(root.rglob("*.py")) + [root / "assets/manifest.json"]:
        if path.is_file():
            source.update(path.relative_to(root).as_posix().encode())
            source.update(path.read_bytes())
    result = dict(
        renderer=args.renderer,
        pipeline=1,
        mujoco=version("mujoco"),
        source_sha256=source.hexdigest(),
        numpy=version("numpy"),
        mink=version("mink"),
    )
    if args.backend == "steel":
        # Replicated worlds reproduce the single-world solver exactly. The world count
        # is recorded per episode and may change when a run resumes.
        result.update(newton=version("newton"), newton_revision=_revision("newton"), solver_warp=version("warp-lang"))
    if args.renderer == "mjwarp":
        result.update(mjwarp=version("mujoco-warp"), warp=version("warp-lang"), batch_size=args.batch_size)
    return result


def _revision(package):
    """Commit of a source-pinned dependency. Development versions alone do not identify it."""
    origin = json.loads(distribution(package).read_text("direct_url.json") or "{}")
    return origin.get("vcs_info", {}).get("commit_id", "unknown")


@lru_cache(maxsize=1)
def _station(task, fps, backend, robot):
    env, factory = station(task, fps=fps, backend=backend, robot=robot)
    atexit.register(env.close)
    return env, factory


def _player_station(config):
    """Station that replays saved poses. Steel uses its own physics step but needs no solver here."""
    if config["backend"] == "mujoco":
        return _station(config["task"], config["fps"], "mujoco", config.get("robot", ROBOT))
    from deploybench.sim.steel_lane import Blueprint, lane_factory

    with lane_factory(Blueprint):
        return _station(config["task"], config["fps"], config["backend"], config.get("robot", ROBOT))


def _simulate(path, seed, config):
    env, factory = _station(config["task"], config["fps"], config["backend"], config.get("robot", ROBOT))
    return _trace(env, factory(), path, seed, config)


def _trace(env, expert, path, seed, config, **provenance):
    """Run one seed, recording replay data only for collection or an explicit cache."""
    with ExitStack() as stack:
        trace = None
        if path is not None:
            from .trajectory import Trajectory, load

            lock = stack.enter_context(path.with_suffix(".lock").open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX)
            if path.exists():
                return load(path, seed, config)[0]
            trace = Trajectory(env)
        start = perf_counter()
        record = rollout(
            config["task"],
            env,
            expert,
            seed,
            config["mode"],
            round(config["limit_s"] * config["fps"]),
            trace,
            mistake_probability=config.get("mistake_probability", 0.1),
            pause_probability=config.get("pause_probability", 0.4),
        )
        record["physics_dt"] = env.sim.dt
        record.update(provenance)
        if trace is not None:
            trace.save(path, record, config)
        print(f"Simulated seed {seed} in {perf_counter() - start:.2f}s", flush=True)
        return record


def _start_renderer(device, config):
    if device is not None:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        os.environ["CUDA_VISIBLE_DEVICES"] = visible.split(",")[device] if visible is not None else str(device)
        os.environ.pop("MUJOCO_EGL_DEVICE_ID", None)
    _player_station(config)
    # Overlap the LeRobot/Torch import with the first CPU rollouts.
    import lerobot.datasets.lerobot_dataset  # noqa: F401


@lru_cache(maxsize=1)
def _player(env, renderer, cameras, batch_size):
    if renderer == "mjwarp":
        from .warp_render import WarpPlayback

        return WarpPlayback(env, dict(cameras), batch_size)
    from .trajectory import Playback

    return Playback(env)


def _export(path, trace, index, seed, config, renderer, batch_size):
    from .trajectory import load

    env, _ = _player_station(config)
    record, rows = load(trace, seed, config)
    if record["physics_dt"] != env.sim.dt:
        raise ValueError("Trajectory and renderer use different physics steps")
    with staging(path, partial=f".partial-{index}") as tmp:
        writer = Recorder(tmp, config["task"], env)
        try:
            player = _player(env, renderer, tuple(writer.cameras.items()), batch_size)
            start = perf_counter()
            writer.replay(rows, player.render(rows, writer.cameras))
        finally:
            writer.dataset.finalize()
        # LeRobot 0.4.4 may drop frames on encoder queue timeouts. Refuse to
        # checkpoint an incomplete video so that rerunning can recover.
        import av

        videos = list((tmp / "lerobot/videos").rglob("*.mp4"))
        if len(videos) != len(writer.cameras):
            raise ValueError("Missing camera video")
        for video in videos:
            with av.open(str(video)) as container:
                if container.streams.video[0].frames != record["frames"]:
                    raise ValueError(f"Incomplete video for seed {seed}: {video}")
        write_json(tmp / "record.json", dict(record, episode_index=index, cameras=writer.cameras))
        print(f"Rendered and encoded seed {seed} in {perf_counter() - start:.2f}s", flush=True)


class _SteelProducers:
    """One simulation owner per GPU. Seeds alternate between owners, so none runs twice."""

    def __init__(self, stack, args, config):
        from .steel_pool import PLANNERS, SteelPool, auto_worlds, check_memory, default_workers, free_memory, gpu_name

        devices = args.devices or [None]
        if args.worlds == "auto":
            devices = devices[: len(args.seeds)]
        # CPU processes and host memory are shared by the engines of all selected GPUs.
        workers = max(1, (args.workers or default_workers()) // len(devices))
        self.pools = []
        self.capacity = 0
        for i, device in enumerate(devices):
            worlds = args.worlds
            free = dict(free_memory(device), planner=config["task"] in PLANNERS)
            free["ram"] //= len(devices) - len(self.pools)
            if worlds == "auto":
                # submit() assigns every nth seed to this device. Each idle lane
                # would still compile a station and reserve solver memory.
                assigned = len(args.seeds[i :: len(devices)])
                worlds = min(assigned, auto_worlds(workers, **free))
                print(f"Selected {worlds} Steel worlds and {min(workers, worlds)} CPU processes", flush=True)
            check_memory(worlds, workers, **free)
            self.capacity += worlds
            self.pools.append(
                stack.enter_context(
                    SteelPool(
                        {k: config[k] for k in ("task", "fps")},
                        partial(_trace, steel_worlds=worlds, steel_gpu=gpu_name(device)),
                        worlds,
                        min(workers, worlds),
                        device=device,
                    )
                )
            )

    def submit(self, index, path, seed, config):
        return self.pools[index % len(self.pools)].submit(path, seed, config)


class _MujocoProducers:
    def __init__(self, stack, args, config):
        self.pool = stack.enter_context(ProcessPoolExecutor(args.workers or 1, mp_context=mp.get_context("spawn")))
        self.capacity = args.workers or 1

    def submit(self, index, path, seed, config):
        return self.pool.submit(_simulate, path, seed, config)


def _cached_record(trace, seed, config):
    """Validate the complete archive without starting a simulation worker."""
    from .trajectory import load

    with trace.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        return load(trace, seed, config)[0]


def episodes(args, work, config, goal):
    """Commit the shortest prefix reaching the target, even if later seeds finish first."""
    collect = config["command"] == "collect"
    cache = args.trajectories / args.task if args.trajectories else None
    if collect and cache is None:
        cache = work / "trajectories"
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)
    excluded = {"command", "target_hours", "seed_start", "seed_stop", "renderer", "batch_size", "mjwarp", "warp"}
    simulation = {k: v for k, v in config.items() if k not in excluded}
    ctx = mp.get_context("spawn")
    with ExitStack() as stack:
        steel = config.get("backend") == "steel"
        start = partial(_SteelProducers if steel else _MujocoProducers, stack, args, simulation)
        producers = None if args.trajectories else start()
        devices = (args.devices or [None]) if collect else []
        renderers = [
            stack.enter_context(
                ProcessPoolExecutor(1, mp_context=ctx, initializer=_start_renderer, initargs=(device, simulation))
            )
            for _ in range(getattr(args, "renderers", None) or 1)
            for device in devices
        ]
        if not (work / "000000").exists():
            for renderer in renderers:
                renderer.submit(os.getpid)
        pending = deque()
        rendering = deque()
        seeds = iter(enumerate(args.seeds))
        frames = 0
        while not collect or frames < goal:
            while not pending or (producers is not None and len(pending) < producers.capacity + 1):
                job = next(seeds, None)
                if job is None:
                    break
                index, seed = job
                path = work / f"{index:06d}"
                trace = cache / f"{seed}.npz" if cache is not None else None
                future = None
                if not path.exists() and not (args.trajectories and trace.exists()):
                    if producers is None:
                        producers = start()
                    future = producers.submit(index, trace, seed, simulation)
                pending.append((index, seed, path, trace, future))
            if not pending:
                break
            index, seed, path, trace, future = pending.popleft()
            done = None
            if future is None and path.exists():
                frames += json.loads((path / "record.json").read_text())["frames"]
            else:
                result = future.result() if future is not None else _cached_record(trace, seed, simulation)
                if collect:
                    frames += result["frames"]
                    device_pool = renderers[index % len(renderers)]
                    done = device_pool.submit(
                        _export, path, trace, index, seed, simulation, args.renderer, args.batch_size
                    )
                else:
                    with staging(path) as tmp:
                        write_json(tmp / "record.json", dict(result, episode_index=index, cameras={}))
            rendering.append((path, trace, done))
            if len(rendering) >= max(1, 2 * len(renderers)):
                yield _finish(rendering.popleft(), args.trajectories)
        for *_, future in pending:
            if future:
                future.cancel()
        for job in rendering:
            yield _finish(job, args.trajectories)


def _finish(job, keep):
    path, trace, done = job
    if done:
        done.result()
    if not keep and trace is not None:
        trace.unlink(missing_ok=True)
    return path
