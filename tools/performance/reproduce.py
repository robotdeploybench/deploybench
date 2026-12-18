"""Replay the five-task CPU comparison. See docs/simulation.md#inspect-a-development-cycle."""

import hashlib
import importlib
import json
import sys
import time
from pathlib import Path

import numpy as np

from deploybench import registered_tasks
from deploybench.cli import main, verify_run
from deploybench.core.registry import _resolve, spec
from deploybench.core.results import read_run
from deploybench.tasks.common.runner import WALL_CLOCK_FIELDS, make_controller

SECONDS = {
    "ArtichokeLoading-v0": 120,
    "BoxFolding-v0": 40,
    "BoxPacking-v0": 150,
    "CamshaftTending-v0": 65,
    "ScrewSorting-v0": 180,
}
SEEDS = range(4)


def batch(root, parallel):
    for i, task in enumerate(sorted(registered_tasks())):
        out = root / str(i)
        run = ["run", task, "--development", "--seconds", "60"]
        start = time.perf_counter()
        if parallel:
            commands = [[*run, "--seeds", *map(str, SEEDS), "--workers", "4", "--out", str(out)]]
        else:
            commands = [[*run, "--seed", str(k), "--out", str(out / f"seed{k:05d}")] for k in SEEDS]
        for command in commands:
            if main(command):
                raise RuntimeError(command)
        print("WALL", task, round(time.perf_counter() - start, 4), flush=True)


def result(path, task, seed):
    ok, errors = verify_run(path)
    if not ok:
        raise ValueError((path, errors))
    manifest, events, summary = read_run(path)
    if (manifest["task_id"], manifest["protocol"]["seed"]) != (task, seed):
        raise ValueError(path)
    for key in WALL_CLOCK_FIELDS:
        events[-1].pop(key, None)
        summary["metrics"].pop(key, None)
    return events, summary["metrics"]


def compare(before, after):
    for i, task in enumerate(sorted(registered_tasks())):
        for seed in SEEDS:
            subdir = Path(str(i)) / f"seed{seed:05d}"
            if result(before / subdir, task, seed) != result(after / subdir, task, seed):
                raise ValueError((task, seed))
        print(task, "verified and matched")


def _record_tick(digest, env, action, reward, done, truncated, info):
    d = env.sim.data
    for value in (action, env._q_cmd, d.qpos, d.qvel, d.ctrl, reward, done, truncated):
        digest.update(b"NONE" if value is None else np.ascontiguousarray(value).tobytes())
    digest.update(json.dumps(info["events"], sort_keys=True).encode())


def orders():
    """Time the five finite YAM orders on seed zero, including the trace audit."""
    from deploybench.core.registry import make
    from deploybench.evaluation.design import ORDER_SECONDS, ROBOT, RULES, TASKS
    from deploybench.evaluation.orders import preview_config, preview_expert, target
    from deploybench.evaluation.protocol import OrderMonitor

    for task in TASKS:
        start = time.perf_counter()
        env = make(task, allow_development=True, robot=ROBOT, task_cfg=preview_config(task))
        try:
            built = time.perf_counter()
            obs, _ = env.reset(seed=0)
            reset = time.perf_counter()
            ctrl = preview_expert(task)
            monitor = OrderMonitor(task, RULES, ORDER_SECONDS)
            digest = hashlib.sha256()
            loop = time.perf_counter()
            ctrl.reset(env, obs)
            for _ in range(monitor.limit):
                action = ctrl.act(obs)
                obs, reward, done, truncated, info = env.step(action)
                stop = monitor(env, obs)
                _record_tick(digest, env, action, reward, done, truncated, info)
                if stop:
                    break
            elapsed = time.perf_counter() - loop
            if monitor.reason != "complete" or monitor.units != target(task):
                raise RuntimeError((task, monitor.reason, monitor.units))
            print(
                task,
                monitor.steps,
                monitor.units,
                digest.hexdigest(),
                built - start,
                reset - built,
                elapsed,
                flush=True,
            )
        finally:
            env.close()


def expert(task):
    viewer = _resolve(spec(task).viewer)
    env = importlib.import_module(viewer.env_module).make_env()
    try:
        controller = make_controller(viewer.expert)
        obs, _ = env.reset(0)
        digest = hashlib.sha256()
        audit_seconds = 0.0
        start = time.perf_counter()
        controller.reset(env, obs)
        steps = 0
        for _ in range(round(SECONDS[task] / 0.05)):
            steps += 1
            action = controller.act(obs)
            obs, reward, done, truncated, info = env.step(action)
            stamp = time.perf_counter()
            _record_tick(digest, env, action, reward, done, truncated, info)
            audit_seconds += time.perf_counter() - stamp
            if done and getattr(env, "stop_on_terminated", False):
                break
        elapsed = time.perf_counter() - start - audit_seconds
        print(task, steps, round(elapsed, 4), digest.hexdigest())
    finally:
        env.close()


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["orders"]:
            orders()
        case ["serial" | "parallel" as mode, root]:
            output = Path(root)
            output.mkdir(parents=True, exist_ok=False)
            batch(output, mode == "parallel")
        case ["compare", before, after]:
            compare(Path(before), Path(after))
        case ["expert", task] if task in SECONDS:
            expert(task)
        case _:
            raise SystemExit("Expected orders, serial DIR, parallel DIR, compare BEFORE AFTER or expert TASK")
