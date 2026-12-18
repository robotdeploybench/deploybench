"""Measure warm RGB throughput, pre-encoding image error and memory on matched YAM frames."""

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import warp as wp

from deploybench.core.observations import YAM_CAMERAS
from deploybench.demonstrations import TASKS, station
from deploybench.demonstrations.trajectory import Playback, Trajectory
from deploybench.demonstrations.warp_render import WarpPlayback


def sweep(task, out):
    env, factory = station(task)
    try:
        obs, _ = env.reset(100)
        expert = factory()
        expert.reset(env, obs)
        trajectory = Trajectory(env)
        reference = []
        for i in range(256):
            action = expert.act(obs)
            if action is None:
                action = env.hold_action()
            trajectory.add(i, obs, action, action)
            reference.append(np.stack([env.render(c, 320, 240) for c in YAM_CAMERAS.values()]))
            obs, *_ = env.step(action)
        env.sim.reset()
        for batch in [0, 1, 8, 32, 64, 128, 256]:
            gc.collect()
            player = WarpPlayback(env, YAM_CAMERAS, batch) if batch else Playback(env)
            next(player.render(trajectory.rows, YAM_CAMERAS))
            if batch:
                player.stats.clear()
            start = time.perf_counter()
            frames = list(player.render(trajectory.rows, YAM_CAMERAS))
            elapsed = time.perf_counter() - start
            errors = np.array(
                [
                    np.abs(np.stack(list(frame.values())).astype(np.int16) - ref).mean(axis=(1, 2, 3))
                    for frame, ref in zip(frames, reference, strict=True)
                ]
            )
            row = dict(
                task=task,
                batch=batch,
                frames=len(frames),
                seconds=elapsed,
                mae=errors.mean(axis=0).tolist(),
                timings=dict(getattr(player, "stats", {})),
                pool_bytes=wp.get_mempool_used_mem_current() if batch else 0,
            )
            print(row, flush=True)
            with out.open("a") as file:
                file.write(json.dumps(row) + "\n")
            env.sim.model.geom_group[:] = player.groups
            env.sim.model.geom_rgba[:, 3] = player.alpha
            del player, frames
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    args = parser.parse_args()
    for task in args.tasks:
        sweep(task, args.out)
