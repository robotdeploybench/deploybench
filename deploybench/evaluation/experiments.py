"""Reproducible session batches. Each child starts before importing any physics or policy runtime."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from deploybench.cli import verify_loaded_run
from deploybench.core.fingerprint import digest, fingerprint
from deploybench.core.provenance import software
from deploybench.core.registry import _resolve, spec
from deploybench.core.results import read_run
from deploybench.core.timing import Timing
from deploybench.embodiments.catalog import ids_for_task
from deploybench.policies.interface import Inputs
from deploybench.tasks.common.protocol import PUBLIC_SEEDS
from deploybench.tasks.common.runner import BUILTIN_CONTROLLERS, level_config, protocol_seconds

PARTITIONS = ("development", "calibration", "held_out")
FILES = ("manifest.json", "events.jsonl", "summary.json")


# Includes previously reported trials, even if they were described as unseen at the time.
# See the README.md in each task package.
DEVELOPMENT_SEEDS = {
    *PUBLIC_SEEDS,
    42,
    *range(100, 112),
    *range(200, 216),
    *range(300, 312),
    *range(400, 408),
    *range(500, 524),
}


def _controller(task, row):
    view = _resolve(task.viewer)
    controller = row.get("controller", "hold")
    if controller == "expert":
        controller = view.level_experts.get(row.get("level"), view.expert)
    if not isinstance(controller, str):
        raise ValueError("controller must be a name or module:callable")
    controller = BUILTIN_CONTROLLERS.get(controller, controller)
    if "policy" in row or controller != "hold":
        factory = row.get("policy", controller)
        module, _, name = factory.partition(":") if isinstance(factory, str) else ("", "", "")
        if not name.isidentifier() or not all(k.isidentifier() for k in module.split(".")):
            raise ValueError("expected a module:callable factory")
    if controller == BUILTIN_CONTROLLERS["expert_video"] and task.id != "BoxFolding-v0":
        raise ValueError("expert_video requires BoxFolding-v0")
    if controller in (view.expert, *view.level_experts.values(), BUILTIN_CONTROLLERS["expert_video"]):
        if controller in view.level_experts.values() and controller != view.level_experts.get(row.get("level")):
            raise ValueError("level-specific expert requires its matching setup")
    return controller


def load(path: Path) -> dict:
    if path.suffix == ".json":

        def distinct(pairs):
            if len(dict(pairs)) != len(pairs):
                raise ValueError("duplicate JSON key")
            return dict(pairs)

        return json.loads(path.read_text(), object_pairs_hook=distinct)
    try:
        import yaml
    except ImportError as exc:
        raise SystemExit("Install deploybench[experiments] to read YAML") from exc

    class Loader(yaml.SafeLoader):
        def construct_mapping(self, node, deep=False):
            obj = super().construct_mapping(node, deep)
            if len(obj) != len(node.value):
                raise ValueError("duplicate YAML key")
            return obj

    return yaml.load(path.read_text(), Loader=Loader)


def _keys(obj, allowed):
    if not isinstance(obj, dict) or obj.keys() - set(allowed):
        raise ValueError(f"expected a mapping with keys from {allowed}")


def _ids(values):
    if (
        not isinstance(values, list)
        or any(type(v) is not int or v < 0 for v in values)
        or len(values) != len(set(values))
    ):
        raise ValueError("expected distinct nonnegative integer IDs")
    return set(values)


def prepare(config: dict, partition: str) -> dict:
    _keys(config, ["seeds", "conditions", "workers", "threads", "gpus", "timeout_s"])
    _keys(config["seeds"], PARTITIONS)
    seen = set()
    for key in PARTITIONS:
        seeds = _ids(config["seeds"].get(key, []))
        if seeds & seen:
            raise ValueError("seed partitions overlap")
        if key != "development" and seeds.intersection(DEVELOPMENT_SEEDS):
            raise ValueError("public and known tuning seeds are development only")
        seen.update(seeds)
    if not config["seeds"].get(partition):
        raise ValueError("empty partition")
    if not isinstance(config["conditions"], dict) or not config["conditions"]:
        raise ValueError("provide named conditions")
    for key in ("workers", "threads", "timeout_s"):
        if type(config.get(key, 1)) is not int or config.get(key, 1) < 1:
            raise ValueError(f"invalid {key}")
    devices = _ids(config.get("gpus", []))
    if devices and config.get("workers", 1) > len(devices):
        raise ValueError("assign one GPU per worker")
    conditions = {}
    seen = set()
    for label, row in config["conditions"].items():
        if not isinstance(label, str) or not label.replace("-", "").replace("_", "").isalnum():
            raise ValueError("invalid condition label")
        _keys(
            row,
            [
                "task",
                "level",
                "seconds",
                "backend",
                "robot",
                "controller",
                "policy",
                "timing",
                "cameras",
                "normalized",
                "control_mode",
                "state",
            ],
        )
        task = spec(row["task"])
        values = level_config(task.id, row["level"]) if "level" in row else _resolve(task.config)()
        duration = protocol_seconds(_resolve(task.protocol), values.to_dict())
        budget = row.get("seconds", duration)
        if (
            type(budget) not in (int, float)
            or not math.isfinite(budget)
            or budget <= 0
            or abs(round(budget * 20) - budget * 20) > 1e-8
        ):
            raise ValueError("invalid duration")
        if partition != "development" and budget != duration:
            raise ValueError("non-development trials require the protocol time budget")
        settings = row.get("timing", {})
        _keys(settings, asdict(Timing()))
        if settings.get("delay_ms") is not None and type(settings["delay_ms"]) not in (int, float):
            raise ValueError("delay_ms must be numeric")
        timing = Timing(**settings)
        robots = ids_for_task(task.id)
        robot = row.get("robot", robots[0])
        if robot not in robots:
            raise ValueError(f"unsupported robot {robot!r} for {task.id}")
        if "controller" in row and "policy" in row:
            raise ValueError("choose one controller or policy")
        controller = _controller(task, row)
        if "policy" not in row and (
            timing.asynchronous or any(k in row for k in ("cameras", "state", "normalized", "control_mode"))
        ):
            raise ValueError("detached inputs require a policy")
        if "policy" in row:
            Inputs(
                control_mode=row.get("control_mode", "eef_abs_pose"),
                cameras=row.get("cameras", []),
                normalized=row.get("normalized", False),
                state=row.get("state", False),
            )
        backend = row.get("backend", "mujoco")
        if backend not in task.backends:
            raise ValueError("unsupported backend")
        args = ["run", task.id, "--development", "--seconds", str(budget), "--backend", backend]
        for key in ("level", "robot", "policy"):
            if key in row:
                args.extend(["--" + key, row[key]])
        if "policy" not in row:
            args.extend(["--controller", row.get("controller", "hold")])
        if "control_mode" in row:
            args.extend(["--control-mode", row["control_mode"]])
        for camera in row.get("cameras", []):
            args.extend(["--camera", camera])
        for key in ("normalized", "state"):
            if row.get(key):
                args.append("--" + key)
        args.extend(["--latency", timing.mode, "--period-ticks", str(timing.period_ticks)])
        if timing.delay_ms is not None:
            args.extend(["--delay-ms", str(timing.delay_ms)])
        if timing.max_age_ticks is not None:
            args.extend(["--max-age-ticks", str(timing.max_age_ticks)])
        if timing.asynchronous:
            args.append("--async-inference")
        config_hash = digest(values.to_dict())
        # Compare resolved execution semantics. CLI strings distinguish 2 from 2.0 and
        # omit optional arguments whose explicit defaults produce the same session.
        identity = (
            task.id,
            config_hash,
            robot,
            backend,
            budget,
            timing,
            controller,
            row.get("policy"),
            tuple(row.get("cameras", ())),
            row.get("control_mode", "eef_abs_pose"),
            row.get("normalized", False),
            row.get("state", False),
        )
        if identity in seen:
            raise ValueError("duplicate condition")
        seen.add(identity)
        conditions[label] = {
            "args": args,
            "fingerprint": fingerprint(task.id),
            "config_hash": config_hash,
            "backend": backend,
            "seconds": budget,
            "timing": asdict(timing),
            "robot": row.get("robot"),
            "policy": row.get("policy"),
        }
    # Never copy other cohorts' seed values into the run directory.
    return {
        "partition": partition,
        "seeds": config["seeds"][partition],
        "conditions": conditions,
        "settings": {k: v for k, v in config.items() if k not in ("seeds", "conditions")},
        "software": software(),
        "design_sha256": digest(config),
    }


def checksums(folder):
    return {f: hashlib.sha256((folder / f).read_bytes()).hexdigest() for f in FILES}


def _check_clocks(condition, m, end, summary):
    cfg = Timing(**condition["timing"])
    timing = end["timing"]
    # verify_run checks schedule accounting. Also enforce the task's control rate and
    # experiment budget, and prevent extra event fields from overriding export identities.
    _keys(
        timing,
        (
            "mode",
            "applied",
            "waiting_ticks",
            "stale_actions",
            "unapplied",
            "queries",
            "inference_s",
            "charged_s",
            "operational_s",
        ),
    )
    steps = end["steps"]
    duration = end["sim_s"]
    hz = _resolve(spec(m["task_id"]).env_spec).action.rate_hz
    # A full carton can end packing early after the required dwell.
    completed = (
        m["task_id"] == "BoxPacking-v0"
        and summary["counts"]["cartons_complete"] == 1
        and summary["counts"]["packed"] == m["config"]["carton"]["capacity"]
        and duration < condition["seconds"]
    )
    if (
        not math.isclose(steps / hz, duration, abs_tol=1e-8)
        or not math.isclose(end["t"], duration, abs_tol=1e-8)
        or end["requested_s"] != condition["seconds"]
        or not (
            completed
            or ("order" in condition and 0 < duration <= condition["seconds"])
            or math.isclose(duration, condition["seconds"], abs_tol=1e-8)
        )
    ):
        raise ValueError("inconsistent session duration or control steps")
    if type(end["wall_s"]) not in (float, int) or not math.isfinite(end["wall_s"]) or end["wall_s"] < 0:
        raise ValueError("invalid wall clock")
    if cfg.mode == "latency_coupled" and cfg.delay_ms is not None:
        delay = math.ceil(cfg.delay_ms * hz / 1000 - 1e-10)
        # Each completed query consumes a full delay. The final one can straddle the horizon.
        if delay and timing["waiting_ticks"] < (timing["queries"] - 1) * delay + 1:
            raise ValueError("missing coupled waiting ticks")


def checked(folder, condition, seed):
    manifest, _, _ = checked_run(folder, condition, seed)
    return manifest["run_id"]


def checked_run(folder, condition, seed):
    """Read a fresh snapshot per trial and reuse it only after all checks pass."""
    m, events, summary = read_run(folder)
    valid, errors = verify_loaded_run(m, events, summary)
    if not valid:
        raise ValueError(f"{folder}: {errors}")
    args = condition.get("args")
    task = condition["task"] if "order" in condition else args[1]
    if (
        m["task_id"] != task
        or m["task_fingerprint"] != condition["fingerprint"]
        or digest(m["config"]) != condition["config_hash"]
        or type(m["protocol"]["seed"]) is not int
        or m["protocol"]["seed"] != seed
        or m["protocol"]["seconds"] != condition["seconds"]
        or m["protocol"]["timing"] != condition["timing"]
        or m["backend"] != condition["backend"]
        or m["embodiment"] != (condition["robot"] or ids_for_task(task)[0])
    ):
        raise ValueError(f"wrong trial identity in {folder}")
    if condition["policy"] is not None:
        inputs = Inputs(
            cameras=[args[i + 1] for i, key in enumerate(args) if key == "--camera"],
            state="--state" in args,
            normalized="--normalized" in args,
            control_mode=args[args.index("--control-mode") + 1] if "--control-mode" in args else "eef_abs_pose",
        )
        recorded = m["controller"]["config"].get("inputs")
        if isinstance(recorded, dict):
            recorded = {"control_mode": "eef_abs_pose", **recorded}
        if m["controller"]["name"] != condition["policy"] or recorded != asdict(inputs):
            raise ValueError("policy or input mismatch")
    elif args is not None:
        requested = args[args.index("--controller") + 1]
        if requested in ("hold", "random") and m["controller"]["name"] != requested:
            raise ValueError("controller mismatch")
        if requested in ("expert", "expert_video") and m["controller"]["name"] in ("hold", "random"):
            raise ValueError("controller mismatch")
    _check_clocks(condition, m, events[-1], summary)
    duration = events[-1]["sim_s"]
    if any("t" in e and (type(e["t"]) not in (int, float) or not 0 <= e["t"] <= duration + 1e-8) for e in events):
        raise ValueError("event timestamp outside session")
    return m, events, summary


def indexed(plan, index):
    if any(type(r["seed"]) is not int for r in index):
        raise ValueError("invalid index seed")
    by_key = {(r["condition"], r["seed"]): r for r in index}
    if len(by_key) != len(index) or set(by_key) != {(name, s) for name in plan["conditions"] for s in plan["seeds"]}:
        raise ValueError("index must cover each scheduled session exactly once")
    return by_key


def attempts(parent, partition):
    folders = sorted(parent.glob("attempt-*"), key=lambda p: (len(p.name), p.name))
    if any(p.name != f"attempt-{i:04d}" or not p.is_dir() or p.is_symlink() for i, p in enumerate(folders)):
        raise ValueError(f"invalid attempt history at {parent}")
    if any((p / "summary.json").exists() for p in folders[:-1]) or (partition != "development" and len(folders) > 1):
        raise ValueError(f"ambiguous attempt history at {parent}")
    return folders


def _resume(root, plan, jobs):
    # Check the *whole* batch before any worker launches a missing trial. Never silently
    # regenerate a published receipt from an edited artifact or replace a completed attempt.
    index = root / "index.json"
    previous = indexed(plan, load(index)) if index.exists() else {}
    completed = {}
    for name, seed in jobs:
        parent = root / name / f"seed{seed:05d}"
        folders = attempts(parent, plan["partition"])
        saved = previous.get((name, seed))
        receipt = parent / "result.json"
        if saved and "failed" not in saved and (not receipt.exists() or load(receipt) != saved):
            raise ValueError(f"modified result at {parent}")
        if (
            saved
            and "failed" in saved
            and not any(p.name == saved["failed"] and (p / "failure.json").exists() for p in folders)
        ):
            raise ValueError(f"missing failure record at {parent}")
        if receipt.exists():
            data = load(receipt)
            if (
                not folders
                or data["condition"] != name
                or data["seed"] != seed
                or type(data["seed"]) is not int
                or data["attempt"] != folders[-1].name
                or (folders[-1] / "failure.json").exists()
                or data["hashes"] != checksums(folders[-1])
                or data["run_id"] != checked(folders[-1], plan["conditions"][name], seed)
            ):
                raise ValueError(f"modified result at {parent}")
            completed[name, seed] = data
        elif folders:
            folder = folders[-1]
            if (folder / "summary.json").exists():
                if (folder / "failure.json").exists():
                    raise ValueError(f"inspect failed run with summary at {folder}")
                checked(folder, plan["conditions"][name], seed)
            elif plan["partition"] != "development":
                raise ValueError(f"non-development trial interrupted at {parent}, adjudicate before rerunning")
    if len({r["run_id"] for r in completed.values()}) != len(completed):
        raise ValueError("duplicate run IDs")
    return completed


def _atomic(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def run(config: dict, partition: str, root: Path, *, resume=False):
    import fcntl

    plan = prepare(config, partition)
    if partition != "development" and plan["software"]["git"]["dirty"] is not False:
        raise ValueError("non-development trials require a clean source checkout")
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        index = root / "design.json"
        if index.exists():
            if not resume or load(index) != plan:
                raise ValueError("output exists, resume requires the same design and software")
        else:
            if any(p.name != ".lock" for p in root.iterdir()):
                raise ValueError("refusing existing output")
            _atomic(index, plan)
        jobs = [(name, s) for name in plan["conditions"] for s in plan["seeds"]]
        completed = _resume(root, plan, jobs) if resume else {}
        workers = config.get("workers", 1)

        def lane(i):
            env = os.environ.copy()
            for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
                env[key] = str(config.get("threads", 1))
            if config.get("gpus"):
                env["CUDA_VISIBLE_DEVICES"] = str(config["gpus"][i])
            results = []
            for name, seed in jobs[i::workers]:
                parent = root / name / f"seed{seed:05d}"
                parent.mkdir(parents=True, exist_ok=True)
                condition = plan["conditions"][name]
                receipt = parent / "result.json"
                if (name, seed) in completed:
                    results.append(completed[name, seed])
                    continue
                old = attempts(parent, partition)
                if old and (old[-1] / "summary.json").exists():
                    folder = old[-1]
                else:
                    folder = parent / f"attempt-{len(old):04d}"
                    folder.mkdir()
                    cmd = [
                        sys.executable,
                        "-m",
                        "deploybench.cli",
                        *condition["args"],
                        "--seed",
                        str(seed),
                        "--out",
                        str(folder),
                    ]
                    try:
                        with (folder / "console.log").open("w") as log:
                            subprocess.run(
                                cmd,
                                env=env,
                                timeout=config.get("timeout_s"),
                                stdout=log,
                                stderr=subprocess.STDOUT,
                                check=True,
                            )
                    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                        _atomic(folder / "failure.json", {"error": type(exc).__name__})
                        results.append({"condition": name, "seed": seed, "failed": folder.name})
                        continue
                if (folder / "failure.json").exists():
                    raise ValueError(f"inspect failed run with summary before retrying {folder}")
                data = {
                    "condition": name,
                    "seed": seed,
                    "attempt": folder.name,
                    "run_id": checked(folder, condition, seed),
                    "hashes": checksums(folder),
                    "gpu": env.get("CUDA_VISIBLE_DEVICES"),
                    "threads": config.get("threads", 1),
                }
                _atomic(receipt, data)
                results.append(data)
            return results

        with ThreadPoolExecutor(max_workers=min(len(jobs), workers)) as executor:
            results = [row for group in executor.map(lane, range(min(len(jobs), workers))) for row in group]
        ids = [r["run_id"] for r in results if "run_id" in r]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate run IDs")
        _atomic(root / "index.json", results)
        return len(ids) == len(jobs)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("design", type=Path)
    parser.add_argument("--partition", choices=PARTITIONS, default="development")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    config = load(args.design)
    if args.dry_run:
        print(json.dumps(prepare(config, args.partition), indent=2))
        return 0
    return int(not run(config, args.partition, args.out, resume=args.resume))


if __name__ == "__main__":
    raise SystemExit(main())
