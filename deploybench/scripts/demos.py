"""Collect independent local LeRobot v3 datasets."""

import argparse
import json
import math
import shutil
from pathlib import Path

from deploybench.demonstrations import FPS, ROBOT, TASKS, check_station, station
from deploybench.demonstrations.checkpoint import assemble, staging, workspace, write_json
from deploybench.demonstrations.record import Recorder
from deploybench.demonstrations.rollout import INDEXED_TASKS, rollout
from deploybench.sim.registry import BACKENDS, SOLVERS


def seeds(value):
    try:
        start, stop = map(int, value.split(":"))
    except ValueError:
        raise argparse.ArgumentTypeError("expected START:STOP") from None
    if start < 20 or stop <= start:
        raise argparse.ArgumentTypeError("use a nonempty range outside evaluation seeds 0:20")
    return range(start, stop)


def world_count(value):
    if value == "auto":
        return value
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError("expected a positive count or auto")
    return count


def run(args, *, episode_runner=None):
    """Collect online by default, or inject a deterministic replay of planned commands."""
    robot = check_station(args.task, getattr(args, "robot", None), args.backend)
    duration = args.seconds if args.task in INDEXED_TASKS else args.timeout
    config = dict(
        version=1,
        command=args.command,
        task=args.task,
        robot=robot,
        fps=args.fps,
        backend=args.backend,
        mode=args.motion,
        limit_s=duration,
        target_hours=args.hours,
        seed_start=args.seeds.start,
        seed_stop=args.seeds.stop,
    )
    if args.motion == "ocbench":
        config.update(
            ocbench_version=1, mistake_probability=args.mistake_probability, pause_probability=args.pause_probability
        )
    parallel = any(
        getattr(args, key, None) is not None
        for key in ("workers", "renderer", "trajectories", "devices", "batch_size", "worlds", "renderers")
    )
    if parallel:
        from deploybench.demonstrations.parallel import episodes, settings

        if episode_runner or (SOLVERS[args.backend].batched and not getattr(args, "worlds", None)):
            raise ValueError("Parallel runs require the built-in expert, and Steel also needs --worlds")
        if args.command == "collect":
            args.renderer = args.renderer or "mujoco"
        args.batch_size = args.batch_size or 32
        config.update(settings(args))
    with workspace(args.out / args.task, config) as work:
        if work is None:
            return
        if parallel:
            paths = episodes(args, work, config, math.ceil(args.hours * 3600 * args.fps))
            _assemble(args, work, config, paths)
            return
        env, factory = station(args.task, robot=robot, fps=args.fps, backend=args.backend)
        try:
            paths = _episodes(args, env, factory, work, config, episode_runner or rollout)
            _assemble(args, work, config, paths, env.sim.dt)
        finally:
            env.close()


def _episodes(args, env, factory, work, config, episode_runner):
    collect = args.command == "collect"
    for index, seed in enumerate(args.seeds):
        path = work / f"{index:06d}"
        if not path.exists():
            with staging(path) as tmp:
                writer = Recorder(tmp, args.task, env) if collect else None
                try:
                    result = episode_runner(
                        args.task,
                        env,
                        factory(),
                        seed,
                        args.motion,
                        round(config["limit_s"] * args.fps),
                        writer,
                        mistake_probability=args.mistake_probability,
                        pause_probability=args.pause_probability,
                    )
                    if writer:
                        writer.save(0)
                finally:
                    if writer:
                        writer.dataset.finalize()
                write_json(
                    tmp / "record.json",
                    dict(result, episode_index=index, cameras=writer.cameras if writer else {}, physics_dt=env.sim.dt),
                )
        yield path


def _assemble(args, work, config, paths, dt=None):
    goal = math.ceil(args.hours * 3600 * args.fps)
    collect = args.command == "collect"
    records = []
    frames = good = total = 0
    cameras = None
    for index, path in enumerate(paths):
        seed = args.seeds[index]
        result = json.loads((path / "record.json").read_text())
        current = result.pop("cameras")
        if dt is None:
            dt = result["physics_dt"]
        if cameras is None:
            cameras = current
        if (
            result["seed"] != seed
            or result["episode_index"] != index
            or result.pop("physics_dt") != dt
            or current != cameras
        ):
            raise ValueError(f"Checkpoint mismatch at {path}")
        records.append(result)
        frames += result["frames"]
        good += result["successes"]
        total += result["attempts"]
        summary = dict(
            config,
            cameras=cameras,
            episodes=index + 1,
            frames=frames,
            hours=frames / args.fps / 3600,
            target_met=frames >= goal,
            successes=good,
            attempts=total,
            success_rate=good / total if total else None,
            physics_dt=dt,
        )
        write_json(work / "summary.json", summary)
        print(seed, result["end"], summary, flush=True)
        if collect and frames >= goal and "pipeline" not in config:
            break
    final = work / "final"
    if final.exists():
        shutil.rmtree(final)
    final.mkdir()
    write_json(final / "run.json", config)
    write_json(final / "summary.json", summary)
    with (final / "episodes.jsonl").open("w") as log:
        for record in records:
            log.write(json.dumps(record) + "\n")
    if collect:
        assemble(work, final, records, cameras)


def add_arguments(parser):
    parser.add_argument("command", choices=["validate", "collect", "verify", "merge"])
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("--robot", help=f"robot card for collection (default {ROBOT}) or expected dataset robot")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--inputs", type=Path, nargs="+", help="Output roots with adjacent seed ranges to merge")
    parser.add_argument("--fps", type=int, default=FPS, help="Control and recording frequency in Hz (default 30)")
    parser.add_argument("--backend", choices=BACKENDS, default="mujoco")
    parser.add_argument("--motion", choices=["ocbench", "curved", "raw"], default="ocbench")
    parser.add_argument("--mistake-probability", type=float, default=0.1, help="OCBench error chance per episode")
    parser.add_argument(
        "--pause-probability", type=float, default=0.4, help="OCBench dwell chance per eligible approach"
    )
    parser.add_argument("--seconds", type=float, default=180, help="Camshaft horizon or Artichoke batch time limit")
    parser.add_argument("--timeout", type=float, default=600, help="Watchdog for stalled finite tasks")
    parser.add_argument("--hours", type=float, default=10)
    parser.add_argument("--seeds", type=seeds)
    parser.add_argument("--workers", type=int, help="CPU processes for experts, IK and MuJoCo physics")
    parser.add_argument("--worlds", type=world_count, help="Steel episodes simulated together on each GPU, or auto")
    parser.add_argument("--renderer", choices=["mujoco", "mjwarp"], help="Render saved poses in a separate process")
    parser.add_argument("--renderers", type=int, help="Render and encode processes per GPU (default 1)")
    parser.add_argument("--batch-size", type=int, help="MJWarp frames per batch (default 32)")
    parser.add_argument("--devices", type=int, nargs="+", help="Visible GPU indices, one render process per device")
    parser.add_argument("--trajectories", type=Path, help="Keep and reuse pre-action trajectory files by task and seed")


def execute(args, parser):
    if (
        args.fps <= 0
        or not all(math.isfinite(x) and x > 0 for x in (args.hours, args.timeout, args.seconds))
        or min(args.timeout, args.seconds) * args.fps < 1
    ):
        parser.error("invalid frequency or duration")
    if not (0 <= args.mistake_probability <= 1 and 0 <= args.pause_probability <= 1):
        parser.error("probabilities must be between 0 and 1")
    if any(v is not None and v < 1 for v in (args.workers, args.batch_size, args.renderers)):
        parser.error("workers, renderers and batch size must be positive")
    if args.worlds and not SOLVERS[args.backend].batched:
        parser.error("--worlds requires --backend steel. Native MuJoCo uses --workers")
    if (
        SOLVERS[args.backend].batched
        and not args.worlds
        and (args.workers or args.trajectories or args.renderer or args.renderers)
    ):
        parser.error("parallel Steel collection requires --worlds")
    if args.devices and (min(args.devices) < 0 or len(set(args.devices)) != len(args.devices)):
        parser.error("expected unique nonnegative GPU indices")
    if args.batch_size and args.renderer != "mjwarp":
        parser.error("--batch-size requires --renderer mjwarp")
    if (args.command == "merge") != bool(args.inputs):
        parser.error("merge requires --inputs, and only merge accepts it")
    if args.command == "merge":
        from deploybench.demonstrations.merge import merge

        if args.out is None:
            parser.error("merge requires a new --out directory")
        merge(args.task, args.inputs, args.out, robot=args.robot)
        return
    if args.out is None:
        args.out = Path("runs/validation" if args.command == "validate" else "runs/expert-v1")
    if args.command != "collect" and (args.renderer or args.renderers or (args.devices and not args.worlds)):
        parser.error("renderer and device options require collect")
    if args.command == "verify" and (args.workers or args.trajectories or args.worlds):
        parser.error("workers and trajectories require validate or collect")
    if args.trajectories:
        cache = (args.trajectories / args.task).resolve()
        if any(cache.is_relative_to((args.out / name).resolve()) for name in (args.task, f".{args.task}.inprogress")):
            parser.error("use a trajectory directory outside the dataset and its staging directory")
    if args.command == "verify":
        from deploybench.demonstrations.verify import verify

        verify(args.out / args.task, robot=args.robot)
        return
    if args.seeds is None:
        args.seeds = range(100, 300 if args.command == "validate" else 2**31)
    try:
        check_station(args.task, args.robot, args.backend)
    except ValueError as exc:
        parser.error(str(exc))
    run(args)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="deploybench demos")
    add_arguments(parser)
    execute(parser.parse_args(argv), parser)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
