"""Verify a DeployBench experiment and export whole-session results."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from xml.sax.saxutils import escape

from deploybench.analysis import estimate
from deploybench.experiments import DEVELOPMENT_SEEDS, PARTITIONS, attempts, checked, checksums, indexed, load, prepare
from deploybench.fingerprint import digest

# Use the registered task's retained counts and rate, including its own scoring window.
TASKS = {
    "ArtichokeLoading-v0": ("loaded", "loads_per_min", ("spilled", "dropped")),
    "BoxPacking-v0": ("packed", "boxes_per_min", ("rework", "spilled", "dropped")),
    "BoxFolding-v0": ("folded", "folded_per_min", ("timeout", "strayed", "dropped")),
    "CamshaftTending-v0": ("loaded", "loaded_per_min", ("spilled", "dropped", "misseated")),
    "ScrewSorting-v0": ("correct", "sorted_per_min", ("dropped", "wrong")),
}
ENDPOINTS = ("useful", "session_units_per_min", "task_units_per_min", "assists", "session_assists_per_hour")


def production(summary):
    unit, rate, interventions = TASKS[summary["task_id"]]
    counts, metrics = summary["counts"], summary["metrics"]
    useful = counts[unit]
    assists = sum(counts[k] for k in interventions)
    start, end = summary["window_s"]
    elapsed = summary["timing"]["operational_s"]
    scored = end > start
    if useful < 0 or not math.isfinite(elapsed) or elapsed <= 0:
        raise ValueError("invalid retained production or operational clock")
    return {
        "useful": useful,
        "assists": assists,
        **{f"assist_{k}": counts[k] for k in interventions},
        "scored_window": scored,
        "session_units_per_min": 60 * useful / elapsed if scored else None,
        "session_assists_per_hour": 3600 * assists / elapsed if scored else None,
        "task_units_per_min": metrics[rate] if scored else None,
        "task_assists_per_hour": metrics.get("assists_per_hour") if scored else None,
        "score_start_s": min(start, end),
        "score_end_s": metrics.get("completion_s") or end,
        "completion_s": metrics.get("completion_s"),
        "completion_with_latency_s": metrics.get("completion_with_latency_s"),
    }


def _session(root, plan, result):
    name, seed = result["condition"], result["seed"]
    condition = plan["conditions"][name]
    attempt = result.get("failed", result.get("attempt", ""))
    parent = root / name / f"seed{seed:05d}"
    folders = attempts(parent, plan["partition"])
    if not folders or attempt != folders[-1].name:
        raise ValueError("invalid attempt")
    path = folders[-1]
    receipt = parent / "result.json"
    args = condition["args"]
    row = {
        "partition": plan["partition"],
        "design_sha256": plan["design_sha256"],
        "condition": name,
        "seed": seed,
        "attempt": attempt,
        "task_id": args[1],
        "level": args[args.index("--level") + 1] if "--level" in args else None,
        "task_fingerprint": condition["fingerprint"],
        "config_hash": condition["config_hash"],
        "backend": condition["backend"],
        "seconds": condition["seconds"],
        **condition["timing"],
    }
    if "failed" in result:
        if receipt.exists() or "run_id" in result:
            raise ValueError(f"ambiguous failure at {parent}")
        return {**row, "failure": load(path / "failure.json")["error"], "status": "failed"}
    if load(receipt) != result or result["hashes"] != checksums(path) or (path / "failure.json").exists():
        raise ValueError(f"receipt or checksum mismatch at {parent}")
    run_id = checked(path, condition, seed)
    m = load(path / "manifest.json")
    summary = load(path / "summary.json")
    if run_id != result["run_id"] or m["task_id"] != row["task_id"]:
        raise ValueError("trial identity mismatch")
    clocks, timing = summary["clocks"], summary["timing"]
    return {
        **row,
        "status": "verified",
        "failure": None,
        "run_id": run_id,
        "robot": m["embodiment"],
        "controller": m["controller"]["name"],
        "controller_hash": digest(m["controller"]),
        "software_hash": digest(m["software"]),
        "git_commit": m["software"]["git"]["commit"],
        "dirty": m["software"]["git"]["dirty"],
        "metrics_version": summary["metrics_version"],
        **{k.split(".")[0] + "_sha256": v for k, v in result["hashes"].items()},
        **clocks,
        **timing,
        **production(summary),
    }


def report(root: Path, *, design=None, pairs=(), resamples=5000, seed=0):
    plan = load(root / "design.json")
    labels, seeds = plan["conditions"], plan["seeds"]
    if plan["partition"] not in PARTITIONS or not labels or not seeds:
        raise ValueError("invalid design")
    if design is not None:
        expected = prepare(design, plan["partition"])
        if any(plan[k] != v for k, v in expected.items() if k != "software"):
            raise ValueError("batch differs from supplied design")
    if any(item["args"][1] not in TASKS for item in labels.values()):
        raise ValueError("unsupported task")
    if any(not name.replace("-", "").replace("_", "").isalnum() for name in labels):
        raise ValueError("invalid condition name")
    if any(type(i) is not int or i < 0 for i in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("invalid design seeds")
    if plan["partition"] != "development" and DEVELOPMENT_SEEDS.intersection(seeds):
        raise ValueError("public and known tuning seeds are development only")
    by_key = indexed(plan, load(root / "index.json"))
    groups, conditions, comparisons = {}, [], []
    ids = set()
    for name in labels:
        rows = [_session(root, plan, by_key[name, i]) for i in sorted(seeds)]
        groups[name] = rows
        ok = [r for r in rows if r["status"] == "verified"]
        for r in ok:
            if r["run_id"] in ids:
                raise ValueError("duplicate run ID")
            ids.add(r["run_id"])
        if any(len({r[k] for r in ok}) > 1 for k in ("robot", "controller_hash", "software_hash")):
            raise ValueError(f"mixed robot, controller or software within {name}")
        estimates = {k: estimate([r.get(k) for r in rows], resamples=resamples, seed=seed) for k in ENDPOINTS}
        conditions.append(
            {
                "condition": name,
                "task_id": rows[0]["task_id"],
                "scheduled": len(rows),
                "verified": len(ok),
                "failed": len(rows) - len(ok),
                **estimates,
            }
        )
    for a, b in pairs:
        if a == b or a not in labels or b not in labels:
            raise ValueError("choose two distinct scheduled conditions")
        matched = list(zip(groups[a], groups[b], strict=True))
        fixed = ("task_id", "level", "task_fingerprint", "config_hash", "backend", "seconds", "mode")
        for x, y in matched:
            if any(x[k] != y[k] for k in fixed) or (
                x["status"] == y["status"] == "verified"
                and (x["robot"] != y["robot"] or x["software_hash"] != y["software_hash"])
            ):
                raise ValueError(f"incompatible conditions {a} and {b}")
        deltas = {}
        for key in ENDPOINTS:
            values = [
                y[key] - x[key] if x.get(key) is not None and y.get(key) is not None else None for x, y in matched
            ]
            deltas[key] = estimate(values, resamples=resamples, seed=seed)
        comparisons.append(
            {
                "reference": a,
                "candidate": b,
                "scheduled": len(matched),
                "verified": sum(x["status"] == y["status"] == "verified" for x, y in matched),
                **deltas,
            }
        )
    return {
        "schema": "deploybench.report/1",
        "partition": plan["partition"],
        "design_sha256": plan["design_sha256"],
        "design_checked": design is not None,
        "bootstrap": {"resamples": resamples, "seed": seed, "unit": "seed"},
        "sessions": [r for rows in groups.values() for r in rows],
        "conditions": conditions,
        "candidate_minus_reference": comparisons,
    }


def _interval(r):
    rate = r["session_units_per_min"]
    if rate["mean"] is None:
        return "unavailable"
    value = f"{rate['mean']:.3f}"
    if rate["ci95"]:
        lo, hi = rate["ci95"]
        value += f" [{lo:.3f}, {hi:.3f}]"
    return value


def _figure(rows):
    """Small multiples with independent scales by task."""
    height = 74 + 64 * len(rows)
    width = max(320, max(len(r["condition"]) for r in rows) * 10 + 50)
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width + 680}" height="{height}" font-family="sans-serif" fill="#192b43">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="20" y="30" font-size="18" font-weight="bold">Useful units per operational minute</text>',
        '<text x="20" y="52" font-size="13">Mean and 95% session bootstrap interval · separate scale per task · verified / scheduled</text>',
    ]
    scales = {}
    for r in rows:
        rate = r["session_units_per_min"]
        top = rate["ci95"][1] if rate["ci95"] else rate["mean"] or 0
        scales[r["task_id"]] = max(scales.get(r["task_id"], 0), top)
    for i, r in enumerate(rows):
        y = 98 + 64 * i
        lines.extend(
            [
                f'<text x="20" y="{y - 5}" font-weight="bold">{escape(r["condition"])}</text>',
                f'<text x="20" y="{y + 14}" font-size="13">{escape(r["task_id"])} · {r["verified"]}/{r["scheduled"]}</text>',
                f'<text x="{width + 380}" y="{y + 4}" font-size="14">{_interval(r)}</text>',
            ]
        )
        rate = r["session_units_per_min"]
        if rate["mean"] is not None:
            scale = 340 / (scales[r["task_id"]] or 1)
            lines.append(f'<path d="M{width} {y}h340" stroke="#d2dce5" stroke-width="2"/>')
            if rate["ci95"]:
                lo, hi = rate["ci95"]
                lines.append(
                    f'<path d="M{width + lo * scale} {y}H{width + hi * scale}" stroke="#147873" stroke-width="5"/>'
                )
            lines.append(f'<circle cx="{width + rate["mean"] * scale}" cy="{y}" r="6" fill="#193955"/>')
    return "\n".join([*lines, "</svg>"])


def export(data, out, *, parquet=False):
    rows = data["sessions"]
    columns = list(dict.fromkeys(k for row in rows for k in row))
    if parquet:
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise SystemExit("Install deploybench[experiments] for Parquet") from exc
        table = pa.table({k: [row.get(k) for row in rows] for k in columns})
    document = json.dumps(data, indent=2, allow_nan=False)
    out.mkdir(parents=True, exist_ok=False)
    (out / "report.json").write_text(document + "\n")
    with (out / "sessions.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    if parquet:
        pq.write_table(table, out / "sessions.parquet")
    (out / "throughput.svg").write_text(_figure(data["conditions"]))
    lines = [r"\begin{tabular}{llrl}", r"Task & Condition & Verified & Units/min [95\% CI] \\ \hline"]
    for r in data["conditions"]:
        name = r["condition"].replace("_", r"\_")
        lines.append(f"{r['task_id']} & {name} & {r['verified']}/{r['scheduled']} & {_interval(r)}" + r" \\")
    (out / "throughput.tex").write_text("\n".join([*lines, r"\end{tabular}", ""]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--design", type=Path, help="cross-check against the original JSON or YAML")
    parser.add_argument("--pair", nargs=2, action="append", default=[], metavar=("REFERENCE", "CANDIDATE"))
    parser.add_argument("--resamples", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--parquet", action="store_true")
    args = parser.parse_args(argv)
    data = report(
        args.root,
        design=load(args.design) if args.design else None,
        pairs=args.pair,
        resamples=args.resamples,
        seed=args.seed,
    )
    export(data, args.out, parquet=args.parquet)
    return int(any(r["failed"] for r in data["conditions"]))


if __name__ == "__main__":
    raise SystemExit(main())
