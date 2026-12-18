"""List contact pairs requiring manual review in saved cycle audits. No simulator required."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from deploybench.cli import verify_run
from deploybench.core.results import read_run


def _arm(body):
    # YAM and Panda use nested names (left/...), FR3 arm and tool
    # bodies share a side prefix (left_fr3v2_link..., left_gripper/...).
    owner = body.split("/")[1]
    return owner.partition("_")[0] if owner.startswith(("left_", "right_")) else owner


def reasons(pair):
    """Conservative triage for a scripted cycle, independent of its task score."""
    robot = [name for name in pair if name.startswith("robot/")]
    if not robot:
        raise ValueError("expected a robot contact pair")
    if len(robot) == 2 and _arm(robot[0]) != _arm(robot[1]):
        yield "inter-arm"
    if any(not body.endswith(("_pad", "_finger", "_finger_link")) for body in robot):
        yield "non-finger"


def review(folder, *, archive_fingerprints=None):
    valid, problems = verify_run(folder, archive_fingerprints=archive_fingerprints)
    if not valid:
        raise ValueError(f"{folder}: {problems}")
    manifest, events, _ = read_run(folder)
    audit = json.loads((folder / "stats.json").read_text())
    if (
        audit["replay"]["source_run_id"] != manifest["run_id"]
        or audit["robot"] != manifest["embodiment"]
        or audit["backend"] != manifest["backend"]
        or audit["task"] != manifest["task_id"]
        or audit["seed"] != manifest["protocol"]["seed"]
        or abs(audit["dt"] * audit["steps"] - events[-1]["sim_s"]) > 1e-8
    ):
        raise ValueError(f"audit identity or duration mismatch in {folder}")
    contacts = audit["contacts"]
    return {
        "run_id": manifest["run_id"],
        "task": audit["task"],
        "backend": audit["backend"],
        "replayed": audit["replay"]["identical"],
        "review": [dict(c, flags=flags) for c in contacts if (flags := list(reasons(c["pair"])))],
        "pairs": len(contacts),
        "peak_contact_n": max((c["peak_contact_n"] for c in contacts if c["peak_contact_n"] is not None), default=None),
        "min_joint_margin": min(audit["joint_margin_fraction"].values(), default=None),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--strict", action="store_true", help="fail on flagged body pairs or replay differences")
    parser.add_argument("--archive-fingerprints", type=Path, help="check against a pinned historical task map")
    args = parser.parse_args(argv)
    reports = [review(folder, archive_fingerprints=args.archive_fingerprints) for folder in args.runs]
    print(json.dumps(reports, indent=2, allow_nan=False))
    return int(args.strict and any(r["review"] or not r["replayed"] for r in reports))


if __name__ == "__main__":
    raise SystemExit(main())
