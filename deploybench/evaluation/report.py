"""Rebuild a local YAM preview comparison from verified, immutable raw cohorts."""

import fcntl
import os
import tempfile
from pathlib import Path

from deploybench.core.fingerprint import digest
from deploybench.evaluation.experiments import _atomic, load
from deploybench.reporting.views import render

from .batch import controls, scan
from .design import design, registry
from .export import score, write
from .protocol import OrderMonitor, fold_progress

ART = "ArtichokeLoading-v0"
FOLD = "BoxFolding-v0"


def _replay_fold(folder, row, current):
    """Recover the secondary diagnostic for legacy recordings without inference."""
    from deploybench.core.registry import make
    from deploybench.tasks.common.demos import ReplayController

    from .orders import preview_config
    from .scene import scene_hash

    env = make(FOLD, allow_development=True, robot=current["robot"], task_cfg=preview_config(FOLD))
    try:
        obs, _ = env.reset(seed=row["seed"])
        ctrl = ReplayController(folder)
        if not ctrl.exact or scene_hash(env) != row["scene_hash"]:
            raise ValueError("incompatible folding replay")
        ctrl.reset(env, obs)
        monitor = OrderMonitor(FOLD, current["rules"], current["tasks"][FOLD]["seconds"])
        for _ in ctrl.actions:
            obs, *_ = env.step(ctrl.act(obs))
            if monitor(env, obs):
                break
        result = monitor.result()
        if monitor.steps != len(ctrl.actions) or any(result[k] != v for k, v in row["telemetry"]["order"].items()):
            raise ValueError("folding replay changed the primary outcome")
        return result
    finally:
        env.close()


def _validate(plan, current, legacy):
    if "ablation" in plan:
        raise ValueError("control ablations must stay outside the preview leaderboard")
    version = "deploybench.yam/8" if legacy else current["version"]
    if plan["profile"] != "preview" or plan["version"] != version:
        raise ValueError("expected a matching scored preview, check protocol version")
    if not plan["models"] or not plan["models"].keys() <= registry(include_local=True).keys():
        raise ValueError("unregistered model")
    if not plan["tasks"] or not plan["tasks"].keys() <= current["tasks"].keys():
        raise ValueError("invalid task selection")
    seeds = plan["seeds"]
    if not seeds or any(type(s) is not int or s not in current["seeds"] for s in seeds):
        raise ValueError("invalid preview seeds")
    jobs = [dict(model=m, task=t, seed=s) for m in ["expert", *plan["models"]] for t in plan["tasks"] for s in seeds]
    if plan["jobs"] != jobs or plan["ready_models"] != list(plan["models"]):
        raise ValueError("invalid preview jobs or unready models")
    rules = current["rules"].copy()
    if legacy:
        del rules["fold_progress"]
    if plan["rules"] != rules or any(
        plan[k] != current[k] for k in ("robot", "cameras", "clock", "control_hz", "assets")
    ):
        raise ValueError("incompatible evaluation protocol")
    goals = {t: current["agent"]["goals"][t] for t in plan["tasks"]}
    if legacy and ART in goals:
        goals[ART] = plan["agent"]["goals"][ART]  # This task is always discarded below.
    if plan["agent"] != dict(current["agent"], goals=goals):
        raise ValueError("incompatible agent instructions or tools")
    for task, cfg in plan["tasks"].items():
        if not (legacy and task == ART) and cfg != current["tasks"][task]:
            raise ValueError(f"incompatible task {task}")


def _identity(model):
    # Per-batch budget ceilings and preflight estimates do not identify the policy.
    options = {k: v for k, v in model["options"].items() if k not in ("max_calls", "max_usd")}
    return {k: v for k, v in model.items() if k not in ("estimate", "blockers", "options", "tasks")} | {
        "options": options
    }


def _merge(cells, row):
    key = row["model"], row["task"], row["seed"]
    previous = cells.get(key)
    if previous is None:
        cells[key] = row
    elif previous["evidence"] != row["evidence"]:
        if row["model"] != "expert":
            raise ValueError(f"conflicting episodes for {key}, use a separate report directory")
        for k in ("scene_hash", "actual_s", "charged_s", "useful", "stop_reason", "task_progress"):
            if previous.get(k) != row.get(k):
                raise ValueError(f"mismatched experts for {key}")


def _collect(sources, folder):
    backend = load(sources[0][0] / "design.json")["settings"].get("backend", "mujoco")
    current = design(list(registry()), dict(profile="preview", backend=backend))
    models, cells, catalog = {}, {}, []
    for root, legacy, prior in sources:
        plan = load(root / "design.json")
        if plan["settings"].get("backend", "mujoco") != backend or (legacy and backend != "mujoco"):
            raise ValueError("cannot merge different simulation backends")
        _validate(plan, current, legacy)
        checks = controls(plan, root, verify_only=True)
        if checks != load(root / "controls.json"):
            raise ValueError(f"changed controls in {root}")
        budget, pending, rows = scan(plan, root)
        if pending or budget.overrun:
            raise ValueError(f"unfinished cohort or accounting overrun in {root}")
        entry = dict(
            path=os.path.relpath(root, folder.parent.parent),
            legacy=legacy,
            design=digest(plan),
            controls=digest(checks),
            receipts=digest([r["evidence"] for r in rows]),
        )
        if prior and prior != entry:
            raise ValueError(f"previously published evidence changed in {root}")
        catalog.append(entry)
        raw = folder / "cohorts" / entry["design"].split(":")[1]
        write(plan, rows, raw, origin="preview", control_hash=entry["controls"])
        for name, model in plan["models"].items():
            if name in models and _identity(models[name]) != _identity(model):
                raise ValueError(f"changed model revision or settings for {name}")
            models[name] = model
        for row in rows:
            task = row["task"]
            if legacy and task == ART:
                continue
            parent = root / row["model"] / task / f"seed_{row['seed']:03d}"
            attempt = parent / load(parent / "result.json")["attempt"]
            row.update(source=plan["version"], video=attempt / "video.mp4", cohort=raw.name)
            model = plan["models"].get(row["model"])
            if model and "usd_per_million" in model:
                row["output_cap"] = model["options"].get("max_tokens", plan["agent"]["max_tokens"])
            if task == FOLD:
                order = _replay_fold(attempt, row, current) if legacy else row["telemetry"]["order"]
                marks = order["fold_milestones"]
                if order["task_progress"] != fold_progress(marks, row["useful"]):
                    raise ValueError("inconsistent folding progress")
                row.update(task_progress=order["task_progress"], fold_milestones=marks)
            _merge(cells, row)
    for (name, task, seed), row in cells.items():
        expert = cells["expert", task, seed]
        if not expert["success"] or row["scene_hash"] != expert["scene_hash"]:
            raise ValueError("missing matched successful reference")
        if row["source"] == "deploybench.yam/8" and (name, ART, seed) not in cells:
            raise ValueError("carry-over requires replacement loading runs for every seed")
    rows = list(cells.values())
    table, tasks = score(models, rows)
    label = current["version"] + (" (Steel)" if backend == "steel" else "")
    render(folder, label, table, tasks, rows)
    _atomic(folder / "sources.json", catalog)


def publish(roots, destination, *, carry_v8=()):
    """Serialize simultaneous seed finishes. Switch current only after a full rebuild."""
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    current = destination / "current"
    with (destination / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        prior = load(current / "sources.json") if current.exists() else []
        sources = {(destination / item["path"]).resolve(): (item["legacy"], item) for item in prior}
        for paths, legacy in ((roots, False), (carry_v8, True)):
            for path in paths:
                root = Path(path).resolve()
                if root in sources and sources[root][0] != legacy:
                    raise ValueError("conflicting import modes")
                sources.setdefault(root, (legacy, None))
        if not sources:
            raise ValueError("no cohorts to report")
        with tempfile.TemporaryDirectory(dir=destination) as temp:
            stage = Path(temp) / "snapshot"
            stage.mkdir()
            _collect([(root, *args) for root, args in sources.items()], stage)
            snapshot = destination / ("snapshot-" + Path(temp).name)
            stage.rename(snapshot)
            # Compute relative links at the final depth, before exposing the snapshot.
            # A cohort and its reports can then move together between hosts.
            for episode in snapshot.rglob("seed_*"):
                if episode.is_symlink() and episode.readlink().is_absolute():
                    target = os.path.relpath(episode.readlink(), episode.parent)
                    episode.unlink()
                    episode.symlink_to(target, target_is_directory=True)
            link = Path(temp) / "current"
            link.symlink_to(snapshot.name, target_is_directory=True)
            link.replace(current)
    return current / "index.html"
