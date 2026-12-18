"""Probe solver parity on a batch of independent expert-driven YAM snapshots."""

import argparse
import copy
import json
from time import perf_counter

import mujoco
import mujoco_warp as mjw
import numpy as np
import warp as wp

from deploybench.demonstrations import station


def probe(worlds, steps):
    """Compare one frozen-control interval. The task process stays outside both solvers."""
    env, factory = station("box_folding_jig")
    try:
        m = env.sim.model
        samples = []
        for seed in range(100, 100 + worlds):
            expert = factory()
            obs, _ = env.reset(seed)
            expert.reset(env, obs)
            for _ in range(90):
                obs, *_ = env.step(expert.act(obs))
            samples.append(copy.copy(env.sim.data))
        for sample in samples:
            np.testing.assert_array_equal(sample.eq_active, samples[0].eq_active)
            np.testing.assert_array_equal(sample.tree_asleep >= 0, samples[0].tree_asleep >= 0)
        model = mjw.put_model(m)
        data = mjw.put_data(m, copy.copy(samples[0]), nworld=worlds, nconmax=512, njmax=2048)
        for name in ("qpos", "qvel", "ctrl", "qacc_warmstart", "qfrc_applied", "xfrc_applied", "time"):
            getattr(data, name).assign(np.asarray([getattr(s, name) for s in samples], dtype=np.float32))
        start = perf_counter()
        for sample in samples:
            mujoco.mj_step(m, sample, nstep=steps)
        cpu = perf_counter() - start
        # Compile on an independent copy so the measured initial states stay aligned.
        warm = mjw.put_data(m, copy.copy(samples[0]), nworld=worlds, nconmax=512, njmax=2048)
        for _ in range(steps):
            mjw.step(model, warm)
        with wp.ScopedCapture() as capture:
            mjw.step(model, data)
        wp.synchronize_device()
        start = perf_counter()
        for _ in range(steps):
            wp.capture_launch(capture.graph)
        wp.synchronize_device()
        gpu = perf_counter() - start
        if data.overflow.numpy().any():
            raise RuntimeError("Solver overflow")
        delta = np.abs(data.qpos.numpy() - np.stack([s.qpos for s in samples]))
        if not np.isfinite(delta).all():
            raise ValueError("Invalid GPU state")
        print(
            json.dumps(
                dict(
                    worlds=worlds,
                    steps=steps,
                    cpu_s=cpu,
                    gpu_s=gpu,
                    max_qpos_error=delta.max(),
                    mean_qpos_error=delta.mean(),
                    contacts=int(data.nacon.numpy()[0]),
                )
            )
        )
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worlds", type=int, default=8)
    parser.add_argument("--steps", type=int, default=5)
    args = parser.parse_args()
    probe(args.worlds, args.steps)
