"""Score only matched task/seed cells. No imputation, best-of selection or clipping."""

import csv
import math
import statistics
import tempfile
from pathlib import Path

import numpy as np

from deploybench.core.fingerprint import digest
from deploybench.evaluation.experiments import _atomic, load

from .batch import controls, scan
from .design import SEEDS, TASKS, design, number
from .meter import billed, charges
from .session import attempt_errors


def score(models, rows, seeds=SEEDS):
    rates = {}
    orders = {}
    ids = set()
    for r in rows:
        model, task, seed = r["model"], r["task"], r["seed"]
        key = model, task, seed
        if (
            model not in ["expert", *models]
            or task not in TASKS
            or type(seed) is not int
            or seed not in seeds
            or key in rates
            or r["run_id"] in ids
        ):
            raise ValueError("invalid or duplicate scored trial")
        ids.add(r["run_id"])
        rate = r["session_units_per_min"]
        rates[key] = None if rate is None else number(rate, zero=True)
        if "success" in r:
            orders[key] = r
    table = []
    by_task = []
    ref = {}
    for model in ["expert", *models]:
        points = {}
        success = []
        completion = []
        for task in TASKS:
            values = [rates.get((model, task, s)) for s in seeds]
            mean = None if None in values else statistics.fmean(values)
            if model == "expert":
                if mean == 0:
                    raise ValueError(f"zero expert reference for {task}")
                ref[task] = mean
            pts = 100 * (mean / ref[task]) if mean is not None and ref[task] else None
            points[task] = pts
            trials = [orders.get((model, task, s)) for s in seeds]
            tsr = cr = None
            if all(trials):
                tsr = 100 * statistics.fmean(t["success"] for t in trials)
                cr = statistics.fmean(t["completion_rate"] for t in trials)
                success.append(tsr)
                completion.append(cr)
            progress = [trial["task_progress"] for trial in trials if trial and "task_progress" in trial]
            by_task.append(
                dict(
                    model=model,
                    task=task,
                    rate=mean,
                    task_progress=statistics.fmean(progress) if len(progress) == len(seeds) else None,
                    reference_rate=ref[task],
                    score=pts,
                    nt=pts,
                    tsr=tsr,
                    cr=cr,
                    stddev=None if mean is None or len(values) < 2 else statistics.stdev(values),
                )
            )
        if model == "expert":
            continue
        total = None if None in points.values() else statistics.fmean(points.values())
        row = models[model]
        table.append(
            dict(
                rank=None,
                model=model,
                score=total,
                nt=total,
                tsr=statistics.fmean(success) if len(success) == len(TASKS) else None,
                cr=statistics.fmean(completion) if len(completion) == len(TASKS) else None,
                status="partial" if total is None else ("preliminary" if len(seeds) == 1 else "complete"),
                **points,
                checkpoint=row["checkpoint"],
                revision=row["options"].get("revision"),
                adapter=row["adapter"],
                control_mode=row["control_mode"],
            )
        )
    table.sort(key=lambda r: (r["score"] is None, -(r["score"] or 0), r["model"]))
    for i, r in enumerate(table):
        if r["score"] is not None:
            r["rank"] = table[i - 1]["rank"] if i and table[i - 1]["score"] == r["score"] else i + 1
    return table, by_task


def metrics(model, calls, useful):
    def total(field):
        vals = [x.get(field) for x in calls]
        return None if not vals or None in vals else sum(vals)

    latency = [r["latency_s"] for r in calls if "latency_s" in r]
    cost = total("usd")
    return dict(
        calls=len(calls),
        tokens=total("tokens"),
        input_tokens=total("input_tokens"),
        cached_tokens=total("cached_tokens"),
        cache_write_tokens=total("cache_write_tokens"),
        output_tokens=total("output_tokens"),
        usd=cost,
        budget_debit_usd=math.fsum(billed(x) for x in calls),
        usd_per_unit=cost / useful if useful and cost is not None else None,
        gpu_request_s=sum(latency) if model.get("adapter") in ("yam-act", "praxis") and latency else None,
        retries=sum("retry" in r for r in calls),
        backoff_s=math.fsum(r.get("backoff_s", 0) for r in calls),
        pacing_s=math.fsum(r.get("pacing_s", 0) for r in calls),
        latency_p50_s=float(np.percentile(latency, 50)) if latency else None,
        latency_p95_s=float(np.percentile(latency, 95)) if latency else None,
    )


def diagnostics(errors, calls, telemetry, row):
    # Keep latent causes unknown without independent evidence. A drop alone does not identify a perception failure.
    return dict(
        attempt_errors="|".join(errors),
        timeouts=sum("timeout" in c.get("error", "").lower() for c in calls),
        invalid_actions=telemetry.get("fallback_holds"),
        manipulation_events=sum(row.get("assist_" + k, 0) for k in ("dropped", "spilled", "misseated"))
        if row
        else None,
        task_failures=row.get("assist_wrong") if row else None,
        perception=None,
        planning=None,
    )


def write(plan, rows, out, *, origin, unfinished=None, control_hash=None):
    calibration = plan.get("profile") == "calibration"
    table, tasks = ([], []) if calibration else score(plan["models"], rows, plan["seeds"])
    index = {(r["model"], r["task"], r["seed"]): r for r in rows}
    eff = []
    failures = []
    seeds = []
    costs = {m: [] for m in plan["models"]}
    evidence = []
    for job in plan["jobs"]:
        key = job["model"], job["task"], job["seed"]
        row = index.get(key)
        if row:
            calls = row["calls"]
            errors = row.get("attempt_errors", [])
            telemetry = row["telemetry"]
            seeds.append(
                {k: v for k, v in row.items() if k not in ("calls", "telemetry", "evidence", "attempt_errors")}
            )
            evidence.append(dict(**job, receipt=row["evidence"]))
        else:
            calls, errors = (unfinished or {}).get(key, ([], []))
            telemetry = {}
            seeds.append({**job, "run_id": None, "session_units_per_min": None})
        name = job["model"]
        diag = metrics(plan["models"].get(name, {}), calls, row["useful"] if row else None)
        eff.append(
            dict(**job, **diag, wall_s=row and row["wall_s"], assists_per_hour=row and row["session_assists_per_hour"])
        )
        if name in costs:
            costs[name].append(diag)
        failures.append(
            dict(
                **job,
                **diagnostics(errors, calls, telemetry, row),
                missing=row is None,
                stop_reason=row and row.get("stop_reason"),
                unscored=row is not None and row["session_units_per_min"] is None,
                request_errors=sum("error" in c for c in calls),
                interrupted_calls=sum("latency_s" not in c for c in calls),
                clipped_ticks=telemetry.get("joint_target_clipped_ticks"),
                zero_output=None if not row else row["useful"] == 0,
                interventions=row and row["assists"],
                **{k: row and row.get("assist_" + k) for k in ("dropped", "spilled", "rework", "wrong", "misseated")},
            )
        )
    totals = {
        m: {
            "budget_debit_usd": math.fsum(d["budget_debit_usd"] for d in ds),
            "calls": sum(d["calls"] for d in ds),
            "usd": None if any(d["usd"] is None for d in ds) else math.fsum(d["usd"] for d in ds),
        }
        for m, ds in costs.items()
    }
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        folder = Path(tmp)
        if plan.get("profile") == "preview":
            references = [r for r in tasks if r["model"] == "expert"]
            if len(plan["tasks"]) == len(TASKS) and all(
                r["nt"] is not None and r["tsr"] is not None for r in references
            ):
                reference = {metric: statistics.fmean(r[metric] for r in references) for metric in ("nt", "tsr", "cr")}
                _atomic(folder / "expert.json", dict(**reference, tasks=references))
        if not calibration:
            _atomic(folder / "leaderboard.json", dict(origin=origin, group=plan["group"], rows=table))
        _atomic(folder / "costs.json", totals)
        _atomic(
            folder / "evaluation_manifest.json",
            dict(origin=origin, design=plan, design_hash=digest(plan), controls_hash=control_hash, receipts=evidence),
        )
        for filename, records in (
            ("leaderboard", table),
            ("per_task", tasks),
            ("per_seed", seeds),
            ("efficiency", eff),
            ("failures", failures),
        ):
            if not records:
                continue
            fields = list(dict.fromkeys(k for record in records for k in record))
            with (folder / (filename + ".csv")).open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                writer.writerows(records)
        folder.rename(out)


def export(root, out):
    plan = load(root / "design.json")
    expected = design(list(plan["models"]), plan["settings"])
    # Credentials may have been cleared since collection. Never require them for reporting.
    for key, m in expected["models"].items():
        m["blockers"] = plan["models"][key]["blockers"]
    for k in ("ready_models", "excluded_models"):
        expected[k] = [name for name, m in plan["models"].items() if bool(m["blockers"]) == (k == "excluded_models")]
    if plan != expected:
        raise ValueError("export requires matching software, cohort and configuration")
    checks = controls(plan, root, verify_only=True)
    if checks != load(root / "controls.json"):
        raise ValueError("missing or changed integrity evidence")
    _, pending, rows = scan(plan, root)
    unfinished = {
        (job["model"], job["task"], job["seed"]): (
            [c for f in folders for c in charges(f / "calls.jsonl")],
            attempt_errors(folders),
        )
        for job, _, folders in pending
    }
    origin = plan["profile"] if plan["profile"] in ("preview", "calibration") else "native-development"
    write(plan, rows, out, origin=origin, unfinished=unfinished, control_hash=digest(checks))
