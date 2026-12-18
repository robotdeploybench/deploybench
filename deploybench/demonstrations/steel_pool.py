"""Run scripted experts on one batched Steel engine and return one future per seed.

One process owns the GPU. Worker processes host several lanes, one thread each,
so the Python experts, IK and judges run on separate cores. A lane handles one
episode at a time and can reset while its neighbors keep working.
"""

from __future__ import annotations

import ctypes
import gc
import itertools
import multiprocessing as mp
import os
import queue
import signal
import subprocess
import sys
import threading
import traceback
from concurrent.futures import Future
from multiprocessing import connection
from time import perf_counter

from . import ROBOT, station

# Conservative allowances in MiB, above the largest use measured on any task.
BASE_VRAM, WORLD_VRAM = 2048, 40
ENGINE_RAM, WORKER_RAM, LANE_RAM, PLANNER_RAM = 2500, 500, 100, 1000
MAX_AUTO_WORLDS = 128
PLANNERS = ("artichoke",)  # experts that predict in private Steel worlds


def default_workers():
    """Leave half of the logical CPUs to rendering, encoding and the solver thread."""
    return max(1, (os.cpu_count() or 2) // 2)


def required_memory(worlds, workers, *, planner=False):
    """Device and host memory to reserve, in MiB. A planner keeps a second world and model per lane."""
    return dict(
        vram=BASE_VRAM + worlds * WORLD_VRAM * (1 + planner),
        ram=ENGINE_RAM + min(workers, worlds) * WORKER_RAM + worlds * (PLANNER_RAM if planner else LANE_RAM),
    )


def auto_worlds(workers, *, vram, ram, planner=False):
    """Largest power of two that fits the free device memory and 60% of the available host memory (MiB).

    Rendering, encoding and other users need the rest.
    """
    worlds = 1
    while worlds < MAX_AUTO_WORLDS:
        need = required_memory(2 * worlds, workers, planner=planner)
        if need["vram"] > vram or need["ram"] > 0.6 * ram:
            break
        worlds *= 2
    return worlds


def check_memory(worlds, workers, *, vram, ram, planner=False):
    """Refuse a run that could exhaust a shared machine, before starting any process."""
    need = required_memory(worlds, workers, planner=planner)
    if need["vram"] > vram or need["ram"] > 0.85 * ram:
        raise MemoryError(
            f"{worlds} worlds with {min(workers, worlds)} CPU processes may need {need['vram']} MiB of device "
            f"and {need['ram']} MiB of host memory. {vram} and {ram} MiB are free. Use --worlds auto or fewer workers"
        )


def _query(device, field):
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    index = visible.split(",")[device or 0] if visible else str(device or 0)
    command = ["nvidia-smi", f"--id={index}", f"--query-gpu={field}", "--format=csv,noheader,nounits"]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()


def gpu_name(device=None):
    """Device model. Trajectories repeat exactly on one model but can differ between models."""
    return _query(device, "name")


def free_memory(device=None):
    """Free device and available host memory in MiB. Never creates a CUDA context."""
    with open("/proc/meminfo") as info:
        ram = next(int(line.split()[1]) // 1024 for line in info if line.startswith("MemAvailable"))
    return dict(vram=int(_query(device, "memory.free")), ram=ram)


def _follow_parent():
    """Release the GPU if the collector is killed. Its pipes alone would not wake idle lanes."""

    def watch():
        connection.wait([mp.parent_process().sentinel])
        os._exit(1)

    threading.Thread(target=watch, daemon=True).start()


def _engine(config, options, conns, setup, report, device):
    """Own the CUDA context: compile the station, publish its layout, then serve the lanes."""
    _follow_parent()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    if device is not None:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        os.environ["CUDA_VISIBLE_DEVICES"] = visible.split(",")[device] if visible else str(device)
    shared, batches = [], []
    try:
        import numpy as np
        import warp as wp

        from deploybench.sim.steel_batch import SteelBatch
        from deploybench.sim.steel_lane import FAMILIES, Blueprint, Engine, SharedRows, lane_factory

        wp.config.quiet = True
        start = perf_counter()
        align = options.pop("align", None)
        with lane_factory(Blueprint):
            env, _ = station(config["task"], fps=config["fps"], backend="steel", robot=config.get("robot", ROBOT))
        model = env.sim.model
        # Newton picks its narrow-phase kernel from the number of shape pairs. On small
        # scenes a lone world rounds contacts differently, so always allocate a second one.
        # A planner that predicts with Steel needs a second world per lane.
        batches = [SteelBatch(model, max(2, len(conns)), **options) for _ in range(1 + (config["task"] in PLANNERS))]
        batch = batches[0]
        layout = {k: (v.shape, v.dtype.str) for k, v in batch.host.items()}
        layout |= {"q_out": layout["q"], "qd_out": layout["qd"], "dirty": ((batch.worlds, len(FAMILIES)), "|u1")}
        for _ in batches:
            shared.append(SharedRows(layout))
            shared[-1].arrays["dirty"][:] = 0
        template = {k: np.array(v[0]) for k, v in batch.host.items()}
        names = [rows.block.name for rows in shared]
        blueprint = (layout, names, template, batch.links, batch.geoms, batch.drives)
        for pipe in setup:
            pipe.send(blueprint)
        report.put(("ready", None, perf_counter() - start))
        # Control at 30 Hz and judges at 20 Hz share a boundary every 0.1 s.
        preview = (batches[1], shared[1].arrays) if len(batches) > 1 else None
        engine = Engine(batch, conns, shared[0].arrays, align=align or round(0.1 / batch.dt), preview=preview)
        engine.run()
        stats = dict(batch.stats, rounds=engine.rounds, lane_steps=engine.lane_steps, worlds=len(conns))
        if preview:
            stats |= {f"preview_{k}": v for k, v in batches[1].stats.items()} | {
                "preview_lane_steps": engine.preview_steps
            }
        stats |= batch.solver.constraint_row_watermarks() if options.get("row_watermark") else {}
        report.put(("engine", None, stats))
    except SystemExit:
        pass  # Cancelled after the target was reached or the collector failed.
    except BaseException:
        report.put(("fatal", None, traceback.format_exc()))
        raise
    finally:
        for conn in conns:
            conn.close()
        for item in (*shared, *batches):
            item.close()


_compiling = threading.Lock()


def _lane(config, conn, index, arrays, blueprint, jobs, report, episode):
    from deploybench.sim.steel_lane import START, STOP, Port, SteelLane, lane_factory

    _, _, template, links, geoms, drives = blueprint
    env = None
    try:
        ports = [
            Port(conn, {k: v[index] for k, v in rows.items()}, template, group) for group, rows in enumerate(arrays)
        ]
        port = ports[0]

        def lane(model, take_ownership=False):
            sim = SteelLane(model, port, links, geoms, drives, take_ownership=take_ownership)
            sim.preview_port = ports[1] if len(ports) > 1 else None
            return sim

        # Compiling a scene briefly needs several times its final memory. Take turns within
        # a process, then return the free blocks of this thread's allocator arena.
        with _compiling, lane_factory(lane):
            env, factory = station(config["task"], fps=config["fps"], backend="steel", robot=config.get("robot", ROBOT))
            gc.collect()
            ctypes.CDLL(None).malloc_trim(0)
        report.put(("lane", index, None))
        while (job := jobs.get()) is not None:
            number, args = job
            port.request(START)
            failure = result = None
            try:
                result = episode(env, factory(), *args)
            except Exception:
                failure = traceback.format_exc()
            try:
                # Retires the world and confirms that the solver dropped nothing.
                port.request(STOP)
            except RuntimeError as exc:
                failure = failure or str(exc)
            report.put(("failed", number, failure) if failure else ("done", number, result))
    except (EOFError, BrokenPipeError, ConnectionResetError):
        pass  # The engine reports its own failure.
    except BaseException:
        report.put(("fatal", None, traceback.format_exc()))
    finally:
        if env is not None:
            env.close()
        conn.close()


def _worker(config, conns, setup, jobs, report, episode):
    from deploybench.sim.steel_lane import SharedRows

    _follow_parent()
    try:
        blueprint = setup.recv()
    except EOFError:
        return  # The engine failed before it could publish the station.
    shared = [SharedRows(blueprint[0], name) for name in blueprint[1]]
    arrays = [rows.arrays for rows in shared]
    threads = [
        threading.Thread(target=_lane, args=(config, conn, i, arrays, blueprint, jobs, report, episode))
        for i, conn in conns
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    for rows in shared:
        rows.close()


class SteelPool:
    """Executor with ``worlds`` concurrent episodes. ``episode(env, expert, *args)`` runs in a lane."""

    def __init__(self, config, episode, worlds, workers, *, device=None, **options):
        if not 1 <= workers <= worlds:
            raise ValueError("use between one and as many workers as worlds")
        ctx = mp.get_context("spawn")
        self._jobs, self._report = ctx.Queue(), ctx.Queue()
        self._numbers = itertools.count()
        self._futures = {}
        self._lock = threading.Lock()
        self._error = None
        self.worlds = worlds
        self.stats = {}
        self.ready = threading.Event()
        self._lanes = 0
        ends = [ctx.Pipe() for _ in range(worlds)]
        setup = [ctx.Pipe(duplex=False) for _ in range(workers)]
        self._engine = ctx.Process(
            target=_engine,
            args=(config, options, [a for a, _ in ends], [s for _, s in setup], self._report, device),
            name="steel-engine",
        )
        self._workers = [
            ctx.Process(
                target=_worker,
                args=(
                    config,
                    [(i, ends[i][1]) for i in range(w, worlds, workers)],
                    setup[w][0],
                    self._jobs,
                    self._report,
                    episode,
                ),
                name=f"steel-lanes-{w}",
            )
            for w in range(workers)
        ]
        for process in (self._engine, *self._workers):
            process.start()
        # Only the children may hold these ends, or a dead peer would go unnoticed.
        for pair in (*ends, *setup):
            for end in pair:
                end.close()
        self._listener = threading.Thread(target=self._listen, daemon=True)
        self._listener.start()

    def submit(self, *args) -> Future:
        with self._lock:
            if self._error:
                raise RuntimeError(self._error)
            number, future = next(self._numbers), Future()
            self._futures[number] = future
        self._jobs.put((number, args))
        return future

    def _fail(self, message):
        with self._lock:
            self._error = self._error or message
            futures, self._futures = self._futures, {}
        for future in futures.values():
            if not future.cancelled():
                future.set_exception(RuntimeError(message))
        self.ready.set()

    def _listen(self):
        processes = (self._engine, *self._workers)
        while True:
            try:
                kind, number, value = self._report.get(timeout=1)
            except queue.Empty:
                dead = [p for p in processes if p.exitcode not in (None, 0)]
                if dead:
                    self._fail(f"{dead[0].name} exited with code {dead[0].exitcode}")
                if all(p.exitcode is not None for p in processes):
                    return
                continue
            if kind == "fatal":
                self._fail(value)
            elif kind == "engine":
                self.stats.update(value)
            elif kind == "ready":
                self.stats["setup_s"] = value
            elif kind == "lane":
                self._lanes += 1
                if self._lanes == self.worlds:
                    self.ready.set()
            else:
                with self._lock:
                    future = self._futures.pop(number, None)
                if future and not future.cancelled():
                    if kind == "done":
                        future.set_result(value)
                    else:
                        future.set_exception(RuntimeError(value))

    def wait_ready(self):
        """Block until every lane has compiled its station."""
        self.ready.wait()
        if self._error:
            raise RuntimeError(self._error)

    def shutdown(self, *, cancel=False):
        """Finish outstanding episodes, or stop at once when nobody waits for them."""
        with self._lock:
            wanted = any(not future.cancelled() for future in self._futures.values())
        if cancel or self._error or (self._futures and not wanted):
            self._engine.terminate()
        try:
            # Cancelled seeds that never started must not delay the lanes.
            while not wanted or cancel:
                self._jobs.get_nowait()
        except queue.Empty:
            pass
        for _ in range(self.worlds):
            self._jobs.put(None)
        for process in (self._engine, *self._workers):
            process.join()
        self._listener.join()

    def __enter__(self):
        return self

    def __exit__(self, kind, *_):
        self.shutdown(cancel=kind is not None)
