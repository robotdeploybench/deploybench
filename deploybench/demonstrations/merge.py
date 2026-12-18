"""Join datasets collected on different machines from adjacent seed ranges."""

import json

from . import ROBOT
from .checkpoint import join, workspace, write_json

# Everything else, including code and solver versions, must agree between shards.
RANGE = ("seed_start", "seed_stop", "target_hours")


def _settings(config):
    """Settings that must agree. Two CUDA builds of one Warp release count as the same version."""
    same = {k: v for k, v in config.items() if k not in RANGE}
    if "solver_warp" in same:
        same["solver_warp"] = same["solver_warp"].partition("+")[0]
    return same


def merge(task, inputs, out, *, robot=None):
    shards = []
    for root in inputs:
        root = root / task
        config, summary = (json.loads((root / name).read_text()) for name in ("run.json", "summary.json"))
        recorded = config.setdefault("robot", ROBOT)
        if summary.get("robot", ROBOT) != recorded or (robot is not None and robot != recorded):
            raise ValueError(f"Different robot at {root}")
        records = [json.loads(line) for line in (root / "episodes.jsonl").read_text().splitlines()]
        seeds = [r["seed"] for r in records]
        if config["command"] != "collect" or seeds != list(
            range(config["seed_start"], config["seed_start"] + len(seeds))
        ):
            raise ValueError(f"Not a complete collection at {root}")
        shards.append((config, summary, records, root))
    shards.sort(key=lambda shard: shard[0]["seed_start"])
    first, summary = shards[0][:2]
    for (_, _, records, left), (config, other, _, right) in zip(shards, shards[1:], strict=False):
        if _settings(config) != _settings(first):
            raise ValueError(f"Different code, solver or settings at {right}")
        if any(other[k] != summary[k] for k in ("cameras", "physics_dt")):
            raise ValueError(f"Different cameras or physics step at {right}")
        if config["seed_start"] != records[-1]["seed"] + 1:
            raise ValueError(f"Seeds of {left} and {right} overlap or leave a gap")
    config = dict(first, seed_stop=shards[-1][0]["seed_stop"], target_hours=sum(s[0]["target_hours"] for s in shards))
    records = [record for shard in shards for record in shard[2]]
    frames = sum(r["frames"] for r in records)
    good, total = (sum(r[k] for r in records) for k in ("successes", "attempts"))
    hours = frames / config["fps"] / 3600
    with workspace(out / task, config) as work:
        if work is None:
            return
        final = work / "final"
        final.mkdir()
        recorded = config.setdefault("robot", ROBOT)
        if summary.get("robot", ROBOT) != recorded or (robot is not None and robot != recorded):
            raise ValueError(f"Different robot at {root}")
        records = [dict(record, episode_index=i) for i, record in enumerate(records)]
        join([shard[3] for shard in shards], final, records, summary["cameras"])
        write_json(final / "run.json", config)
        result = dict(
            config,
            cameras=summary["cameras"],
            episodes=len(records),
            frames=frames,
            hours=hours,
            target_met=hours >= config["target_hours"],
            successes=good,
            attempts=total,
            success_rate=good / total if total else None,
            physics_dt=summary["physics_dt"],
        )
        write_json(final / "summary.json", result)
        with (final / "episodes.jsonl").open("w") as log:
            log.writelines(json.dumps(record) + "\n" for record in records)
