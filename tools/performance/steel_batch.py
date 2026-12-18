"""Closed-loop expert throughput in memory, without cameras or dataset files.

Compares the single-world Steel backend, batched Steel and native MuJoCo workers
on identical seeds. Every row reports warm throughput and a digest of all poses
and events, so a faster run that changes the physics is visible.
"""

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import subprocess
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import psutil

from deploybench.demonstrations import TASKS, station
from deploybench.demonstrations.rollout import rollout


class Digest:
    """Hash pre-action coordinates and executed commands instead of storing them."""

    def __init__(self, env):
        self.env, self.value = env, hashlib.sha256()

    def add(self, frame, obs, raw, action):
        self.value.update(self.env.sim.data.qpos.tobytes())
        self.value.update(np.asarray(action).tobytes())


def episode(env, expert, task, seed, limit):
    start, cpu = time.perf_counter(), time.thread_time()
    sink = Digest(env)
    record = rollout(task, env, expert, seed, "ocbench", limit, sink)
    sink.value.update(json.dumps(record["events"], default=lambda x: x.tolist()).encode())
    return dict(
        seed=seed,
        digest=sink.value.hexdigest()[:16],
        cpu_s=time.thread_time() - cpu,
        wall_s=time.perf_counter() - start,
        **{k: record[k] for k in ("frames", "end", "successes", "attempts")},
    )


@lru_cache(maxsize=1)
def _station(task, backend):
    return station(task, backend=backend)


def _local(task, backend, seed, limit):
    env, factory = _station(task, backend)
    return episode(env, factory(), task, seed, limit)


class Monitor:
    """Peak resident memory of this process tree, peak device memory and mean GPU use."""

    def __init__(self):
        query = ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]
        self.name = subprocess.check_output(query, text=True).splitlines()[0]
        self.rss = self.vram = 0
        self.gpu = []
        self.trace = []  # One (seconds, RSS GiB, device MiB) sample per minute.
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        query = ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"]
        root = psutil.Process()
        floor = 4 * 2**30
        start = time.perf_counter()
        while not self._stop.wait(0.5):
            total = 0
            for process in [root, *root.children(recursive=True)]:
                try:
                    total += process.memory_info().rss
                except psutil.Error:
                    pass
            self.rss = max(self.rss, total)
            if psutil.virtual_memory().available < floor:
                # Lab machines are shared. Stop this benchmark, and nothing else, before they swap.
                print("Stopped with less than 4 GiB of host memory available", flush=True)
                for process in root.children(recursive=True):
                    process.kill()
                os._exit(3)
            try:
                used, busy = map(int, subprocess.check_output(query, text=True).splitlines()[0].split(","))
            except (OSError, ValueError, subprocess.CalledProcessError):
                continue
            self.vram = max(self.vram, used)
            elapsed = time.perf_counter() - start
            if elapsed >= 60 * (len(self.trace) + 1):
                self.trace.append((round(elapsed), round(total / 2**30, 3), used))
            self.gpu.append(busy)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *_):
        self._stop.set()
        self._thread.join()

    def summary(self):
        return dict(
            rss_gib=round(self.rss / 2**30, 2), vram_mib=self.vram, gpu_util=round(float(np.mean(self.gpu or [0])), 1)
        )


def measure(args, seeds):
    limit = round(args.seconds * 30)
    jobs = [(args.task, seed, limit) for seed in seeds]
    stats = {}
    with Monitor() as monitor:
        if args.mode == "batch":
            from deploybench.demonstrations.steel_pool import PLANNERS, SteelPool, check_memory, free_memory

            check_memory(args.worlds, args.workers, planner=args.task in PLANNERS, **free_memory())
            options = dict(row_watermark=True) if args.watermarks else {}
            options["align"] = args.align
            start = time.perf_counter()
            with SteelPool(dict(task=args.task, fps=30), episode, args.worlds, args.workers, **options) as pool:
                pool.wait_ready()
                # The first steps capture the CUDA graphs. Keep them out of the warm interval.
                pool.submit(args.task, seeds[0], 3).result()
                warm = time.perf_counter()
                results = [f.result() for f in [pool.submit(*job) for job in jobs]]
                end = time.perf_counter()
            stats = pool.stats
        else:
            backend = "steel" if args.mode == "steel" else "mujoco"
            start = time.perf_counter()
            with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as pool:
                list(pool.map(_local, *zip(*[(args.task, backend, seeds[0], 3)] * (4 * args.workers), strict=True)))
                warm = time.perf_counter()
                futures = [pool.submit(_local, task, backend, seed, n) for task, seed, n in jobs]
                results = [f.result() for f in futures]
                end = time.perf_counter()
    frames = sum(r["frames"] for r in results)
    return dict(
        gpu=monitor.name,
        task=args.task,
        mode=args.mode,
        worlds=args.worlds if args.mode == "batch" else args.workers,
        workers=args.workers,
        episodes=len(results),
        frames=frames,
        startup_s=round(warm - start, 2),
        warm_s=round(end - warm, 2),
        transitions_per_s=round(frames / (end - warm), 1),
        real_time=round(frames / 30 / (end - warm), 2),
        successes=sum(r["successes"] for r in results),
        attempts=sum(r["attempts"] for r in results),
        expert_ms=round(1e3 * sum(r["cpu_s"] for r in results) / frames, 3),
        digest=hashlib.sha256("".join(r["digest"] for r in results).encode()).hexdigest()[:16],
        **monitor.summary(),
        stats={k: round(v, 3) for k, v in stats.items()},
        memory=monitor.trace,
        ends=[r["end"] for r in results],
        digests={r["seed"]: r["digest"] for r in results},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("--mode", choices=["steel", "batch", "mujoco"], default="batch")
    parser.add_argument("--worlds", type=int, default=32)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seeds", default="100:132")
    parser.add_argument("--seconds", type=float, default=20)
    parser.add_argument("--align", type=int, help="Physics steps between shared episode starts")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--watermarks", action="store_true", help="Record peak constraint rows and contacts")
    parser.add_argument("--out", help="Append one JSON row per run")
    args = parser.parse_args()
    seeds = range(*map(int, args.seeds.split(":")))
    if seeds.start < 20:
        parser.error("seeds 0 through 19 are reserved for evaluation")
    for _ in range(args.repeat):
        row = measure(args, seeds)
        print(json.dumps({k: v for k, v in row.items() if k not in ("ends", "digests", "memory")}), flush=True)
        if args.out:
            with open(args.out, "a") as log:
                log.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
