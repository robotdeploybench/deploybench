"""Native policy evaluation using the same model lifetimes as single-task inference."""

import json
import math
import os
import re
from argparse import ArgumentParser, Namespace
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

from deploybench.cli import add_policy_parsers, verify_loaded_run
from deploybench.core.registry import registered_tasks
from deploybench.core.registry import spec as task_spec
from deploybench.core.results import read_run
from deploybench.evaluation.experiments import load
from deploybench.metrics import aggregate_sessions
from deploybench.policies import CHECKPOINTS
from deploybench.policies.registry import POLICIES, load_runner
from deploybench.sim.registry import BACKENDS


def _mapping(value, allowed, label):
    if not isinstance(value, dict) or value.keys() - set(allowed):
        raise ValueError(f"invalid {label}, expected keys from {list(allowed)}")
    return value


def _string(value):
    return isinstance(value, str) and bool(value.strip())


def _plan(args, parsers):
    try:
        settings = load(args.settings)
    except Exception as exc:
        raise ValueError(f"cannot read {args.settings}") from exc
    keys = ("out", "seconds", "seeds", "backend", "save_video", "prompts", "local", "policies")
    cfg = _mapping(settings.get("inference") if isinstance(settings, dict) else None, keys, "inference")
    seeds = cfg.get("seeds")
    if not isinstance(seeds, list) or not seeds or any(type(s) is not int or not 0 <= s < 2**32 for s in seeds):
        raise ValueError("expected a nonempty list of unsigned 32-bit seeds")
    if len(set(seeds)) != len(seeds) or len(set(args.policies)) != len(args.policies):
        raise ValueError("duplicate seed or policy")
    seconds = cfg.get("seconds")
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("seconds must be finite and positive")
    available = registered_tasks()
    tasks = args.task or available
    if len(set(tasks)) != len(tasks):
        raise ValueError("duplicate task")
    prompts = _mapping(cfg.get("prompts"), available, "prompts")
    for task in tasks:
        if not _string(prompts.get(task)):
            raise ValueError(f"missing prompt for {task}")
    out = cfg.get("out", "runs")
    video = cfg.get("save_video")
    backend = cfg.get("backend", "mujoco")
    if not _string(out) or video not in (None, "top", "all") or backend not in BACKENDS:
        raise ValueError("invalid out, save_video or backend")
    if any(backend not in task_spec(task).backends for task in tasks):
        raise ValueError(f"{backend} is not supported by every task in this sweep")
    local = _mapping(cfg.get("local", {}), ("device", "horizon"), "local")
    policies = _mapping(cfg.get("policies"), POLICIES, "policies")
    plans = []
    for name in args.policies:
        parser = parsers[name]
        spec = POLICIES[name]
        robot = args.robot or spec.robots[0]
        for task in tasks:
            spec.select_robot(task_spec(task), robot)
        fields = list(spec.options)
        if spec.max_horizon is not None:
            fields.extend(("device", "horizon"))
        overrides = _mapping(policies.get(name), fields, name)
        options = {key: parser.get_default(key) for key in fields}
        if spec.max_horizon is not None:
            options.update(local)
        options.update(overrides)
        for key, value in options.items():
            if key == "horizon":
                valid = type(value) is int and 1 <= value <= parser.get_default("max_horizon")
            elif key == "device":
                valid = _string(value) and re.fullmatch(r"cuda:[0-9]+", value)
            elif key == "offline":
                valid = isinstance(value, bool)
            elif name == "groot" and key == "revision":
                valid = value is None or (_string(value) and not Path(options["checkpoint"]).is_dir())
            else:
                valid = _string(value)
            if not valid:
                raise ValueError(f"invalid {name} {key}")
        source = CHECKPOINTS[name]
        if "num_steps" in source:
            options["num_steps"] = source["num_steps"]
        if options.get("checkpoint", source["checkpoint"]) == source["checkpoint"]:
            options.setdefault("checkpoint", source["checkpoint"])
            if "revision" in source and options.get("revision") is None:
                options["revision"] = source["revision"]
        plans.append(
            dict(
                cmd=name,
                out=out,
                seeds=seeds,
                seconds=seconds,
                backend=backend,
                save_video=video,
                prompts={task: prompts[task] for task in tasks},
                robot=robot,
                **options,
            )
        )
    return plans


def _write(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _episodes(args, *, plan):
    """Only score an episode when the runner requests the next one after normal completion."""
    scores = {}
    root = args.out
    root.mkdir(parents=True)
    _write(root / "config.json", plan)
    for task, prompt in args.prompts.items():
        summaries = []
        directory = root / task
        directory.mkdir()
        for seed in args.seeds:
            out = directory / f"seed-{seed}"
            print(f"{args.cmd} {task} seed={seed} -> {out}", flush=True)
            episode = Namespace(**vars(args))
            episode.task, episode.prompt, episode.seed, episode.out = task, prompt, seed, out
            yield episode
            manifest, events, summary = read_run(out)
            ok, problems = verify_loaded_run(manifest, events, summary)
            if not ok or manifest["task_id"] != task or manifest["protocol"]["seed"] != seed:
                raise ValueError(f"{out}: episode failed verification {problems}")
            summaries.append(summary)
            scores[task] = aggregate_sessions(summaries)
            _write(directory / "scores.json", scores[task])
            _write(root / "scores.json", scores)


def evaluate_policies(args, parsers):
    plans = _plan(args, parsers)
    if args.dry_run:
        print(json.dumps(plans, indent=2))
        return 0
    os.environ.setdefault("MUJOCO_GL", "egl")
    for plan in plans:
        name = plan["cmd"]
        runner = load_runner(name)
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
        root = Path(plan["out"]) / f"{name}-{stamp}"
        policy = Namespace(
            **plan,
            seed=plan["seeds"][0],
            nvidia=False,
            viewer=False,
            camera_preview=False,
            video_camera=None,
            live_robot_id=None,
        )
        policy.out = root
        policy.episode_plan = partial(_episodes, plan=plan)
        runner(policy)
        if name == "molmoact2" and plan is not plans[-1]:
            # Subsequent local models use worker processes that cannot reuse Torch's cache.
            import gc

            import torch

            gc.collect()
            torch.cuda.empty_cache()
        print(f"{root / 'scores.json'}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    # Use the same defaults and horizon limits as the single-policy commands.
    policies = add_policy_parsers(ArgumentParser().add_subparsers())
    parser = ArgumentParser(prog="deploybench eval")
    parser.add_argument("policies", nargs="+", choices=tuple(policies))
    parser.add_argument("--task", action="append", choices=registered_tasks(), help="repeat to select a task subset")
    parser.add_argument("--robot", help="require this mount for every selected task and policy")
    parser.add_argument("--settings", type=Path, default=Path("configs/benchmark.yaml"))
    parser.add_argument("--dry-run", action="store_true", help="show the plan without loading models or writing files")
    args = parser.parse_args(argv)
    try:
        return evaluate_policies(args, policies)
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        parser.error(str(exc))
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
