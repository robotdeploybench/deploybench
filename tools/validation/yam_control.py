"""Rebuild the paired YAM control study from its archived receipts. No inference."""

import csv
import hashlib
import json
import sys
from itertools import product
from pathlib import Path

MODELS = ("pi0.5", "lingbot-vla-v2-6b")
TASKS = ("BoxPacking-v0", "BoxFolding-v0")
SEEDS = (0, 1, 3)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def records(baseline, study):
    reference = read(baseline / "design.json")
    scenes = {}
    for hz, speed in product((20, 30), (2, 4)):
        original = (hz, speed) == (20, 2)
        cohort = baseline if original else study / f"{hz}Hz-{speed}rads/cohort"
        plan = read(cohort / "design.json")
        if not original:
            timing = plan["ablation"]
            if (timing["policy_hz"], timing["speed_rad_s"]) != (hz, speed) or timing["command_step_rad"] != speed / hz:
                raise ValueError("wrong condition")
        if any(plan[k] != reference[k] for k in ("rules", "seeds", "robot", "assets", "clock", "cameras", "version")):
            raise ValueError("protocol changed")
        for model, task, seed in product(("expert", *MODELS), TASKS, SEEDS):
            parent = cohort / model / task / f"seed_{seed:03d}"
            receipt = read(parent / "result.json")
            folder = parent / receipt["attempt"]
            for name, expected in receipt["hashes"].items():
                with (folder / name).open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                        raise ValueError(f"receipt mismatch in {folder / name}")
            meta = read(folder / "telemetry.json")
            order = meta["order"]
            if not read(folder / "recording.json")["replay_identical"]:
                raise ValueError("unverified replay")
            scene = scenes.setdefault((task, seed), meta["scene_hash"])
            if scene != meta["scene_hash"] or plan["tasks"][task] != reference["tasks"][task]:
                raise ValueError("unpaired scene")
            if model == "expert":
                if order["stop"] != "complete":
                    raise ValueError("failed reference")
                continue
            if plan["models"][model] != reference["models"][model]:
                # Per-cohort estimates and task lists depend on the number of tasks.
                for field in ("checkpoint", "options", "worker", "auxiliary"):
                    if plan["models"][model][field] != reference["models"][model][field]:
                        raise ValueError("model changed")
            steps = read(folder / "summary.json")["timing"]["queries"]
            commands = steps if original else meta["applied_joint_commands"]
            if commands != (steps * hz + 19) // 20 or meta["invalid_commands"] or meta["fallback_holds"]:
                raise ValueError("unexpected command trace")
            yield dict(
                model=model,
                task=task,
                seed=seed,
                hz=hz,
                rad_s=speed,
                run_id=receipt["run_id"],
                units=order["units"],
                target=plan["tasks"][task]["target"],
                stop=order["stop"],
                fold_progress=order.get("task_progress", ""),
                seconds=steps / 20,
                commands=commands,
                limited=meta["joint_target_clipped_ticks"],
                scene=scene,
                video_sha256=receipt["hashes"]["video.mp4"],
            )


if __name__ == "__main__":
    rows = list(records(Path(sys.argv[1]), Path(sys.argv[2])))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
