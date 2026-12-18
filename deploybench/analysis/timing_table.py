"""Timing table (RTB-2.1.4): what one environment costs, per task and robot card, so RL compute can be planned.

    nice -n 10 python -m deploybench.analysis.timing_table                       # all tasks, all robot cards
    nice -n 10 python -m deploybench.analysis.timing_table --task BoxPacking-v0 --robot i2rt_yam_bimanual

For every (task, robot) cell it measures, in one fresh subprocess (so peak RSS is per cell) and strictly one
cell after the other (timing must not be disturbed; the machine's load average is recorded at start and end):

- build: ``make_env`` wall time, after the imports (first build of the process);
- reset: mean over ``--resets`` seeds;
- throughput of the full loop (``controller.act`` + ``env.step``) with rendering off, with one camera (the
  first of the scene) and with every camera, rendered at the env's default size once per control step, for
  the ``hold`` controller and for the task's scripted expert where it accepts the robot (otherwise the
  refusal is reported);
- physics steps/s (control steps x physics steps per control step / wall) and the real-time factor
  (simulated time / wall time);
- peak resident memory of the cell's process.

Each measurement is time-boxed (``--budget``, at most 20 s wall; 10 untimed warm-up steps first). Output:
a markdown table on stdout and ``runs/timing_table/timing_table.{md,json}`` (git-ignored). Numbers are for this
machine only; read them with the load average and CPU count recorded in the output.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

MAX_BUDGET_S = 20.0
WARMUP_STEPS = 10
RENDER_MODES = ("off", "cam1", "all")
RENDER_LABEL = {"off": "no render", "cam1": "1 camera", "all": "all cameras"}
CONTROLLERS = ("hold", "expert")


# ---- pure helpers (no simulator): aggregation and formatting, unit-tested ---------------------------------------


def summarize_times(values: list[float]) -> dict[str, float | int]:
    """Mean, sample standard deviation (0 for one value), min, max and n of a list of durations."""
    if not values:
        raise ValueError("no values to summarize")
    return {
        "mean": statistics.fmean(values),
        "sd": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
        "n": len(values),
    }


def throughput(
    control_steps: int, physics_per_control: int, control_dt: float, wall_s: float
) -> dict[str, float | int]:
    """Physics steps/s and real-time factor (simulated seconds per wall second) of a timed loop."""
    if wall_s <= 0 or control_steps <= 0:
        raise ValueError("a throughput needs a positive step count and wall time")
    return {
        "control_steps": control_steps,
        "wall_s": wall_s,
        "physics_steps_per_s": control_steps * physics_per_control / wall_s,
        "rtf": control_steps * control_dt / wall_s,
    }


def _cell(m: dict[str, Any] | None) -> str:
    if not m:
        return "-"
    return f"{m['physics_steps_per_s']:,.0f} ({m['rtf']:.1f}x)"


def _plain(x: float | None, spec: str) -> str:
    return "-" if x is None else format(x, spec)


def format_table(cells: list[dict[str, Any]]) -> str:
    """Markdown table: one row per (task, robot); throughput cells read ``physics steps/s (real-time factor)``."""
    head = ["Task", "Robot", "Cams", "Build s", "Reset s (mean ± sd)"]
    head += [f"{c.title()} {RENDER_LABEL[r]}" for c in CONTROLLERS for r in RENDER_MODES]
    head += ["Peak RSS MB"]
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] * 5 + ["---:"] * (len(head) - 5)) + "|"]
    notes: list[str] = []
    for c in cells:
        if "error" in c:
            row = [c["task"], c["robot"], "-", "-", "error: " + c["error"][:60]] + ["-"] * (len(head) - 5)
        else:
            reset = c["reset_s"]
            row = [
                c["task"],
                c["robot"],
                str(c["n_cameras"]),
                _plain(c["build_s"], ".2f"),
                f"{reset['mean']:.3f} ± {reset['sd']:.3f}",
            ]
            for ctrl in CONTROLLERS:
                runs = c.get(ctrl) or {}
                row += [_cell(runs.get(r)) for r in RENDER_MODES]
            row.append(_plain(c["peak_rss_mb"], ".0f"))
            if c.get("expert_unavailable"):
                notes.append(f"{c['task']} / {c['robot']}: expert not run: {c['expert_unavailable']}")
        lines.append("| " + " | ".join(row) + " |")
    out = "\n".join(lines)
    if notes:
        out += "\n\n" + "\n".join(f"- {n}" for n in notes)
    return out


# ---- measurement (needs the simulator) --------------------------------------------------------------------------


def _loop(env: Any, ctrl: Any, render: str, budget_s: float, seed: int) -> dict[str, Any]:
    """Time ``act`` + ``step`` (+ renders) for ``budget_s`` wall seconds after ``WARMUP_STEPS`` untimed steps."""
    obs, _ = env.reset(seed=seed)
    ctrl.reset(env, obs)
    cameras = {"off": (), "cam1": tuple(env.scene.cameras[:1]), "all": tuple(env.scene.cameras)}[render]

    def one(obs: dict) -> dict:
        obs, _reward, terminated, truncated, _info = env.step(ctrl.act(obs))
        for cam in cameras:
            env.render(cam)
        if terminated or truncated:
            obs, _ = env.reset(seed=seed)
            ctrl.reset(env, obs)
        return obs

    for _ in range(WARMUP_STEPS):
        obs = one(obs)
    steps, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < budget_s:
        obs = one(obs)
        steps += 1
    wall = time.perf_counter() - t0
    return throughput(steps, env._steps_per_control, env._steps_per_control * env.sim.dt, wall)


def measure_cell(task_id: str, robot: str, budget_s: float, resets: int) -> dict[str, Any]:
    """Build the env for one (task, robot) and measure it. Runs in its own process."""
    from deploybench.core.registry import spec
    from deploybench.tasks.common.runner import make_controller

    task = spec(task_id)
    make_env = importlib.import_module(task.entry_point.partition(":")[0]).make_env
    expert = importlib.import_module(task.viewer.partition(":")[0]).VIEW.expert
    t0 = time.perf_counter()
    env = make_env(robot=robot)
    build_s = time.perf_counter() - t0
    out: dict[str, Any] = {"task": task_id, "robot": robot, "build_s": build_s, "n_cameras": len(env.scene.cameras)}
    out["physics_dt"] = float(env.sim.dt)
    out["physics_per_control"] = int(env._steps_per_control)
    times = []
    for seed in range(resets):
        t0 = time.perf_counter()
        env.reset(seed=seed)
        times.append(time.perf_counter() - t0)
    out["reset_s"] = summarize_times(times)
    for name in CONTROLLERS:
        try:
            ctrl = make_controller("hold" if name == "hold" else expert)
            obs, _ = env.reset(seed=0)
            ctrl.reset(env, obs)
            ctrl.act(obs)
        except Exception as err:  # the expert refuses robots it cannot drive
            out[f"{name}_unavailable"] = str(err)[:200]
            continue
        out[name] = {r: _loop(env, ctrl, r, budget_s, 0) for r in RENDER_MODES}
    env.close()
    out["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0  # Linux: kilobytes
    return out


def _task_robots(tasks: list[str] | None, robots: list[str] | None) -> list[tuple[str, str]]:
    from deploybench.core.registry import registered_tasks
    from deploybench.embodiments import catalog

    pairs = [
        (t, r) for t in (tasks or registered_tasks()) for r in catalog.ids_for_task(t) if not robots or r in robots
    ]
    if not pairs:
        raise ValueError("No compatible robots for the selected tasks")
    return pairs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", action="append", help="task id (repeatable; default: all registered)")
    parser.add_argument("--robot", action="append", help="robot card id (repeatable; default: all)")
    parser.add_argument("--budget", type=float, default=5.0, help=f"wall seconds per measurement (<= {MAX_BUDGET_S:g})")
    parser.add_argument("--resets", type=int, default=5, help="seeds averaged for the reset time")
    parser.add_argument("--out", type=Path, default=Path("runs/timing_table"))
    parser.add_argument("--cell", nargs=2, metavar=("TASK", "ROBOT"), help=argparse.SUPPRESS)  # internal: one cell
    args = parser.parse_args(argv)
    if not 0 < args.budget <= MAX_BUDGET_S:
        parser.error(f"--budget must be in (0, {MAX_BUDGET_S:g}]")
    os.environ.setdefault("MUJOCO_GL", "egl")
    if args.cell:
        print(json.dumps(measure_cell(*args.cell, args.budget, args.resets)))
        return 0

    load_start = os.getloadavg()
    cells = []
    for task_id, robot in _task_robots(args.task, args.robot):
        cmd = [sys.executable, "-m", "deploybench.analysis.timing_table", "--cell", task_id, robot]
        cmd += ["--budget", str(args.budget), "--resets", str(args.resets)]
        print(f"measuring {task_id} / {robot} ...", file=sys.stderr, flush=True)
        proc = subprocess.run(cmd, capture_output=True, text=True)  # one simulation process at a time
        if proc.returncode:
            last = (proc.stderr.strip().splitlines() or ["failed"])[-1]
            cells.append({"task": task_id, "robot": robot, "error": last})
        else:
            cells.append(json.loads(proc.stdout.strip().splitlines()[-1]))
    load_end = os.getloadavg()
    meta = {
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "load_average_start": load_start,
        "load_average_end": load_end,
        "cpu_count": os.cpu_count(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "budget_s": args.budget,
        "resets": args.resets,
        "mujoco_gl": os.environ["MUJOCO_GL"],
    }
    table = format_table(cells)
    caption = (
        "Cells: physics steps/s (real-time factor). One camera = the scene's first camera; renders happen once per "
        "control step at the env's default size.\n"
        f"Load average at start {load_start[0]:.2f} {load_start[1]:.2f} {load_start[2]:.2f}, at end "
        f"{load_end[0]:.2f} {load_end[1]:.2f} {load_end[2]:.2f}; {meta['cpu_count']} CPUs."
    )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "timing_table.md").write_text(table + "\n\n" + caption + "\n")
    (args.out / "timing_table.json").write_text(json.dumps({"meta": meta, "cells": cells}, indent=1))
    print(table + "\n\n" + caption)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
