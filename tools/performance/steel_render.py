"""Compare overlapped simulation and rendering with two separate passes, in memory.

Renderer processes replay saved poses, as the collector does, while the selected
simulator produces the next ones. ``--encode`` also runs LeRobot's H.264 encoder and
image statistics into temporary files that are deleted at once. No dataset is written.
"""

import argparse
import json
import multiprocessing as mp
import queue
import tempfile
import threading
import time
from concurrent.futures import ProcessPoolExecutor, wait
from functools import lru_cache, partial
from pathlib import Path

from deploybench.core.observations import YAM_CAMERAS
from deploybench.demonstrations import TASKS, station
from deploybench.demonstrations.rollout import rollout


def simulate(env, expert, task, seed, frames):
    from deploybench.demonstrations.trajectory import Trajectory

    trace = Trajectory(env)
    rollout(task, env, expert, seed, "ocbench", frames, trace)
    return {k: trace.rows[k] for k in ("qpos", "mocap_pos", "mocap_quat", "hidden", "obs/time")}


@lru_cache(maxsize=1)
def _native(task):
    return station(task)


def simulate_native(task, seed, frames):
    env, factory = _native(task)
    return simulate(env, factory(), task, seed, frames)


@lru_cache(maxsize=1)
def _player(task, backend, renderer, batch):
    from deploybench.demonstrations.parallel import _player, _player_station

    env, _ = _player_station(dict(task=task, fps=30, backend=backend))
    return _player(env, renderer, tuple(YAM_CAMERAS.items()), batch)


def encode(frames, root):
    """Use LeRobot's camera threads with the collector's codec and thread settings."""
    from lerobot.datasets.video_utils import _CameraEncoderThread

    threads = {}
    for key in YAM_CAMERAS:
        frame_queue, result = queue.Queue(maxsize=30), queue.Queue()
        options = dict(fps=30, vcodec="h264", pix_fmt="yuv420p", g=2, crf=30, preset=None, encoder_threads=2)
        thread = _CameraEncoderThread(
            video_path=Path(root) / f"{key}.mp4",
            frame_queue=frame_queue,
            result_queue=result,
            stop_event=threading.Event(),
            **options,
        )
        thread.start()
        threads[key] = thread, frame_queue, result
    count = 0
    for views in frames:
        count += 1
        for key, image in views.items():
            threads[key][1].put(image.copy())
    for _, frame_queue, _ in threads.values():
        frame_queue.put(None)
    for thread, _, result in threads.values():
        status, value = result.get()
        thread.join()
        if status != "ok":
            raise RuntimeError(value)
    return count


def render(task, backend, renderer, batch, save, rows):
    start = time.perf_counter()
    frames = _player(task, backend, renderer, batch).render(rows, YAM_CAMERAS)
    if save:
        with tempfile.TemporaryDirectory(dir="/dev/shm") as root:
            count = encode(frames, root)
    else:
        count = sum(1 for _ in frames)
    return count, time.perf_counter() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("--backend", choices=["mujoco", "steel"], default="steel")
    parser.add_argument("--renderer", choices=["mujoco", "mjwarp"], default="mujoco")
    parser.add_argument("--worlds", type=int, default=64)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--renderers", type=int, default=1)
    parser.add_argument("--encode", action="store_true", help="Include H.264 encoding and image statistics")
    parser.add_argument("--seconds", type=float, default=2)
    parser.add_argument("--out")
    args = parser.parse_args()
    frames = round(args.seconds * 30)
    seeds = range(100, 100 + 2 * args.worlds)
    ctx = mp.get_context("spawn")
    if args.backend == "steel":
        from deploybench.demonstrations.steel_pool import SteelPool, check_memory, free_memory

        check_memory(args.worlds, args.workers, **free_memory())
        pool = SteelPool(dict(task=args.task, fps=30), simulate, args.worlds, args.workers)
        submit = partial(pool.submit, args.task)
    else:
        pool = ProcessPoolExecutor(args.workers, mp_context=ctx)
        submit = partial(pool.submit, simulate_native, args.task)
    view = partial(render, args.task, args.backend, args.renderer, args.batch_size, args.encode)
    with pool, ProcessPoolExecutor(args.renderers, mp_context=ctx) as renderer:
        warm = [f.result() for f in [submit(seed, 3) for seed in seeds]]
        # Every process compiles its station before the clock starts.
        wait([renderer.submit(view, warm[0]) for _ in range(6 * args.renderers)])

        start = time.perf_counter()
        traces = [f.result() for f in [submit(seed, frames) for seed in seeds]]
        simulated = time.perf_counter() - start
        counts = [f.result() for f in [renderer.submit(view, rows) for rows in traces]]
        separate = time.perf_counter() - start
        total = sum(n for n, _ in counts)

        # Render each trace as soon as it is ready, while the next seeds simulate.
        start = time.perf_counter()
        pending = [renderer.submit(view, f.result()) for f in [submit(seed, frames) for seed in seeds]]
        done = [f.result() for f in pending]
        overlapped = time.perf_counter() - start
    row = dict(
        {k: v for k, v in vars(args).items() if k != "out"},
        frames=total,
        simulate_fps=round(total / simulated, 1),
        render_fps=round(total / (separate - simulated), 1),
        render_fps_overlapped=round(args.renderers * total / sum(s for _, s in done), 1),
        overlapped_fps=round(total / overlapped, 1),
        separate_s=round(separate, 2),
        overlapped_s=round(overlapped, 2),
    )
    print(json.dumps(row), flush=True)
    if args.out:
        with open(args.out, "a") as log:
            log.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
