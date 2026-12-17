"""Development evaluation of a BoxPacking-v0 controller on a handful of seeds (not the frozen protocol).

    MUJOCO_GL=egl python -m deploybench.scripts.box_packing_eval --seeds 100 101 102 103 --seconds 120

Runs one session per seed (default controller: the scripted expert), verifies each run, and prints one
line per session plus the pooled numbers (``metrics.aggregate_sessions``). Runs are written under ``--out``
(default ``runs/box_packing_eval``). Use seeds the controller was not tuned on; the protocol's seeds are 0-4.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from deploybench.cli import verify_run
from deploybench.core.results import read_run
from deploybench.embodiments.catalog import ids_for_task
from deploybench.tasks.box_packing.metrics import aggregate_sessions
from deploybench.tasks.box_packing.session import run_session, summary_line


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+", default=[100, 101, 102, 103])
    parser.add_argument("--seconds", type=float, default=120.0)
    parser.add_argument("--controller", default="deploybench.tasks.box_packing.expert:make_expert")
    parser.add_argument("--robot", choices=ids_for_task("BoxPacking-v0"))
    parser.add_argument("--out", type=Path, default=Path("runs/box_packing_eval"))
    args = parser.parse_args(argv)
    summaries = []
    for seed in args.seeds:
        run = run_session(args.out / f"seed{seed}", args.seconds, seed, robot=args.robot, controller=args.controller)
        ok, problems = verify_run(run)
        summary = read_run(run)[2]
        summaries.append(summary)
        c = summary["counts"]
        print(
            f"seed {seed}: {summary_line(summary)}  rework {c['rework']} spilled {c['spilled']} dropped {c['dropped']}  "
            f"rtf {summary['clocks']['rtf']:.1f}  verify {'ok' if ok else problems}",
            flush=True,
        )
    print(json.dumps(aggregate_sessions(summaries), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
