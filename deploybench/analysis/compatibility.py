"""Measure reset/hold, camera and sampled reference reach independently per card."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from deploybench.cli import check_robot_choice, verify_run
from deploybench.core.registry import _resolve, spec
from deploybench.core.results import read_run
from deploybench.sim.registry import BACKENDS
from deploybench.tasks.common.demos import manifest_config


def reach(env, actions, samples=10):
    """Independent cold starts for paired arm targets. A reach check is not a planned path."""
    if not len(actions) or samples < 1:
        raise ValueError("need at least one reference target")
    result = []
    for idx in np.linspace(0, len(actions) - 1, min(samples, len(actions)), dtype=int):
        paired = actions[idx].reshape(len(env.arm_names), 8)
        targets = {name: env._to_mount(a[:3], a[3:7]) for name, a in zip(env.arm_names, paired, strict=True)}
        q = env.ik.home.copy()
        for _ in range(200):
            q = env.ik.solve(q, targets)
        poses = env.ik.tcp_poses(q)
        errors = [np.linalg.norm(poses[k][0] - p) for k, (p, _) in targets.items()]
        rotations = [2 * np.arccos(np.clip(abs(poses[k][1] @ r), 0, 1)) for k, (_, r) in targets.items()]
        span = env.ik.upper - env.ik.lower
        valid = np.isfinite(span) & (span > 0)
        margin = np.minimum(env.ik.upper - q, q - env.ik.lower)[valid] / span[valid]
        result.append(
            dict(
                index=int(idx),
                mm=float(max(errors) * 1000),
                deg=float(np.rad2deg(max(rotations))),
                margin=float(margin.min()),
            )
        )
    return result


def check(source, robot, backend):
    if not verify_run(source)[0]:
        raise ValueError("reference run does not verify")
    m, _, _ = read_run(source)
    task = spec(m["task_id"])
    env = _resolve(task.entry_point)(robot=robot, backend=backend, task_cfg=manifest_config(task.id, m["config"]))
    try:
        obs, _ = env.reset(seed=m["protocol"]["seed"])
        if not all(np.isfinite(obs[k]).all() for k in ("robot_qpos", "tcp_pos", "tcp_quat")):
            raise ValueError("non-finite reset")
        with np.load(source / "demo.npz") as data:
            poses = reach(env, data["action"][~data["action_held"]])
        cameras = {}
        for name in env.scene.cameras:
            frame = env.render(name, 160, 120)
            if frame.shape != (120, 160, 3) or frame.dtype != np.uint8:
                raise ValueError(f"invalid RGB camera {name}")
            cameras[name] = round(float(frame.std()), 2)
        start = env.process.time
        pairs = set()
        step = env.sim.step

        def sample(n=1):
            for _ in range(n):
                step(1)
                pairs.update(tuple(sorted(p)) for p in env.sim.contacts() if any(x.startswith("robot/") for x in p))

        env.sim.step = sample
        for _ in range(100):
            obs, *_ = env.step(None)
            if not np.isfinite(obs["robot_qpos"]).all():
                raise FloatingPointError("nonfinite hold")
        return dict(
            hold_s=env.process.time - start,
            contacts=sorted(pairs),
            action_dim=env.action_dim,
            camera_std=cameras,
            poses=poses,
            within=sum(p["mm"] <= 10 and p["deg"] <= 5 and p["margin"] >= 0 for p in poses),
        )
    finally:
        env.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--robot", required=True)
    parser.add_argument("--backend", choices=BACKENDS, default="mujoco")
    args = parser.parse_args(argv)
    manifest, _, _ = read_run(args.source)
    check_robot_choice(manifest["task_id"], args.robot)
    row = dict(backend=args.backend, robot=args.robot, task=manifest["task_id"], run_id=manifest["run_id"])
    try:
        row.update(check(args.source, args.robot, args.backend))
    except (ValueError, RuntimeError, NotImplementedError, FloatingPointError) as exc:
        row["error"] = str(exc)
    with args.out.open("x") as out:
        json.dump(row, out, indent=1, allow_nan=False)
    return int("error" in row)


if __name__ == "__main__":
    raise SystemExit(main())
