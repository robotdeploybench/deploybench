"""Fail closed on changed cohorts, missing controls, incomplete or ambiguous histories."""

import json
from collections import defaultdict
from contextlib import ExitStack
from itertools import groupby
from pathlib import Path

from deploybench.core.fingerprint import digest
from deploybench.core.results import _json_default
from deploybench.evaluation import experiments as exp

from .design import ORDER_PROFILES
from .meter import Budget
from .session import episode, verify_attempts


def _probes(root, task, seed, verify_only, robot, order_seconds, design_hash, backend):
    if not verify_only:
        from deploybench.evaluation.audit_integrity import SPECS, run_probe

    evidence = {}
    # A hinged blank has no loose parts for the sweep and grasp probes.
    extra = ("collide",) if task == "BoxFolding-v0" else ("sweep", "hold")
    for probe in ("idle", "random", "thrash", *extra):
        file = root / "controls" / f"{task}-{seed}-{probe}.json"
        if not file.exists() and not verify_only:
            file.parent.mkdir(parents=True, exist_ok=True)
            opts = {"backend": backend} if backend != "mujoco" else {}
            if order_seconds is not None:
                from .orders import preview_config

                opts["task_cfg"] = preview_config(task, order_seconds)
            result = run_probe(SPECS[task], probe, seed, 60, robot=robot, **opts)
            if not result:
                raise ValueError(f"missing probe {task} {probe}")
            result = json.loads(json.dumps(result, default=_json_default))
            exp._atomic(file, dict(design=design_hash, result=result, checksum=digest(result)))
        data = exp.load(file)
        r = data["result"]
        if (
            data["design"] != design_hash
            or data["checksum"] != digest(r)
            or (r["task"], r["seed"], r["probe"], r["seconds"]) != (task, seed, probe, 60)
            or r.get("robot") != robot
            or r.get("backend", "mujoco") != backend
            or r["bad"]
            or r["held_fires"]
            or (probe in ("idle", "random", "thrash", "sweep", "collide") and r["fires"])
        ):
            raise ValueError(f"review control evidence: {file}")
        evidence[file.name] = data["checksum"]
    return evidence


def _parallel(fn, jobs, workers):
    if workers == 1:
        return [fn(*args) for args in jobs]
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    # Spawn avoids inheriting a renderer or a live SDK connection.
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = [pool.submit(fn, *args) for args in jobs]
        return [f.result() for f in futures]


def controls(plan, root, *, verify_only=False, workers=1):
    # Send workers only the fields probes use and one digest of the full design.
    design_hash = digest(plan)
    ordered = plan.get("profile") in ORDER_PROFILES
    jobs = [
        (
            root,
            t,
            s,
            verify_only,
            plan["robot"],
            condition["seconds"] if ordered else None,
            design_hash,
            condition.get("backend", "mujoco"),
        )
        for t, condition in plan["tasks"].items()
        for s in plan["seeds"]
    ]
    return {key: value for part in _parallel(_probes, jobs, workers) for key, value in part.items()}


def _attempt(plan, root, job, parent, folders, budget=None, expected_scene=None, client=None):
    if len(folders) >= plan["settings"].get("max_attempts", 3):
        raise ValueError(f"attempt limit reached for {parent}")
    folder = parent / f"attempt-{len(folders):04d}"
    folder.mkdir(parents=True)
    print(job, folder, flush=True)
    try:
        opts = {} if expected_scene is None else {"expected_scene": expected_scene}
        if client is not None:
            opts["client"] = client
        episode(plan, job, folder, budget or Budget(plan), **opts)
    except Exception as exc:
        exp._atomic(folder / "failure.json", {"error": type(exc).__name__})
        # A recording can fail after the simulator wrote its summary. Preserve
        # the invalid evidence without allowing it to count as a valid trial.
        if (folder / "summary.json").exists():
            (folder / "summary.json").rename(folder / "invalid-summary.json")
        raise
    _, _, row = verify_attempts(plan, root, job, Budget(plan), recover=True)
    if row is None or row["session_units_per_min"] is None:
        raise ValueError("no scored window")
    return row


def scan(plan, root, *, recover=False):
    budget = Budget(plan)
    pending = []
    rows = []
    ids = set()
    scenes = {}
    expected = set()
    for job in plan["jobs"]:
        parent, folders, row = verify_attempts(plan, root, job, budget, recover=recover)
        if parent in expected:
            raise ValueError("duplicate job")
        expected.add(parent)
        if row is None:
            pending.append((job, parent, folders))
        else:
            if row["run_id"] in ids:
                raise ValueError("duplicate run ID")
            if "scene_hash" in row:
                key = job["task"], job["seed"]
                if scenes.setdefault(key, row["scene_hash"]) != row["scene_hash"]:
                    raise ValueError("initial scene differs across systems")
            ids.add(row["run_id"])
            rows.append(row)
    if any(p.parent not in expected for pattern in ("result.json", "attempt-*") for p in root.rglob(pattern)):
        raise ValueError("unscheduled result")
    return budget, pending, rows


def run(plan, root: Path, *, resume=False, controls_only=False, workers=1):
    import fcntl

    if workers < 1 or (workers != 1 and not controls_only):
        raise ValueError("parallelism is restricted to offline controls")
    calibration = plan.get("profile") == "calibration"
    if not controls_only and plan.get("profile") in ORDER_PROFILES:
        if plan["budget_warnings"]:
            raise ValueError("projected costs exceed limits, inspect --dry-run")
        if plan["software"]["git"]["dirty"]:
            raise ValueError("freeze the code before live inference")
    if not controls_only and any(m["blockers"] for m in plan["models"].values()):
        raise ValueError("unresolved prerequisites, inspect --dry-run")
    if not controls_only and not resume and plan["budget_warnings"]:
        import warnings

        warnings.warn("; ".join(plan["budget_warnings"]), RuntimeWarning, stacklevel=2)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        file = root / "design.json"
        if file.exists():
            if not resume or exp.load(file) != plan:
                raise ValueError("resume requires the identical design and software")
        elif any(f.name != ".lock" for f in root.iterdir()):
            raise ValueError("existing output without design")
        else:
            exp._atomic(file, plan)
        budget, pending, rows = scan(plan, root, recover=True)
        index = root / "controls.json"
        checks = controls(plan, root, verify_only=index.exists(), workers=workers)
        if index.exists() and exp.load(index) != checks:
            raise ValueError("changed integrity checks")
        exp._atomic(index, checks)
        experts = [(plan, root, *item) for item in pending if item[0]["model"] == "expert"]
        rows.extend(_parallel(_attempt, experts, workers))
        if not calibration:
            reference = defaultdict(float)
            for row in rows:
                if row["model"] == "expert":
                    reference[row["task"]] += row["session_units_per_min"]
            if any(reference[t] <= 0 for t in plan["tasks"]):
                raise ValueError("expert reference must be positive for every task")
        if controls_only:
            return
        scenes = {(r["task"], r["seed"]): r["scene_hash"] for r in rows if "scene_hash" in r}
        for name, group in groupby(pending, key=lambda item: item[0]["model"]):
            if name == "expert":
                continue
            with ExitStack() as stack:
                client = None
                model = plan["models"][name]
                if model["adapter"] == "praxis":
                    from .adapters import praxis_worker

                    client = stack.enter_context(praxis_worker(model, plan["rules"].get("timeout_s", 120)))
                local = model["options"].get("transport") == "local"
                if local:
                    from deploybench.policies.yam_local import local_client

                    client = stack.enter_context(local_client(name))
                for job, parent, folders in group:
                    if local:
                        client.reset(job["seed"])
                    key = job["task"], job["seed"]
                    row = _attempt(plan, root, job, parent, folders, budget, scenes.get(key), client)
                    if "scene_hash" in row:
                        scenes[key] = row["scene_hash"]
