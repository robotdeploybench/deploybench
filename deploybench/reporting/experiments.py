"""Verify a DeployBench experiment and export whole-session results."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from xml.sax.saxutils import escape

from deploybench.evaluation.cohort import report
from deploybench.evaluation.experiments import load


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
