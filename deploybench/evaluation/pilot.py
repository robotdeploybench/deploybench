"""Unscored, equal-duration API calibration, isolated from the cohort exporter."""

from pathlib import Path

from deploybench.evaluation.experiments import _atomic, load

from .cli import DEFAULT_SETTINGS, read_settings
from .design import CHAT, TASKS, design
from .export import metrics
from .meter import Budget, charges
from .session import episode

SECONDS = 4
STEPS = (20, 40)


def pilot(root: Path, name: str, settings: dict):
    if name not in CHAT or name not in settings.get("models", {}):
        raise ValueError("select a configured pilot model")
    plans = {}
    calls_needed = sum(SECONDS * 20 // steps for steps in STEPS) * len(TASKS)
    for steps in STEPS:
        plan = design([name], {**settings, "profile": "launch", "llm_chunk_steps": steps})
        model = plan["models"][name]
        # Calibration is the access check. Scoring still requires operator validation.
        blockers = set(model["blockers"]) - {"revision", "license", "access and action contract verification"}
        if blockers:
            raise ValueError(f"missing pilot prerequisites: {sorted(blockers)}")
        options = model["options"]
        if min(settings["max_calls"], options["max_calls"]) < calls_needed:
            raise ValueError("insufficient call budget for both chunk sizes")
        plans[steps] = plan
    root.mkdir(parents=True, exist_ok=False)
    budget = Budget(plans[20])
    rows = []
    for task in TASKS:
        for steps, plan in plans.items():
            folder = root / task / str(steps)
            folder.mkdir(parents=True)
            job = dict(model=name, task=task, seed=0)
            sample = {
                "version": "deploybench.calibration/1",
                "models": plan["models"],
                "agent": plan["agent"],
                "robot": plan["robot"],
                "cameras": plan["cameras"],
                "settings": plan["settings"],
                "source_hash": plan["source_hash"],
                "jobs": [job],
                "tasks": {task: {"seconds": SECONDS, "backend": plan["tasks"][task]["backend"]}},
            }
            _atomic(folder / "calibration.json", sample)
            episode(sample, job, folder, budget)
            calls = charges(folder / "calls.jsonl")
            if len(calls) != SECONDS * 20 // steps:
                raise ValueError("unexpected decision cadence")
            stats = load(folder / "telemetry.json")
            row = dict(
                task=task, steps=steps, fallbacks=stats["fallback_holds"], **metrics(plan["models"][name], calls, None)
            )
            rows.append(row)
            _atomic(root / "pilot.json", dict(model=name, rows=rows, budget_debit_usd=budget.usd.total()))
            print(row, flush=True)


if __name__ == "__main__":
    import argparse

    from dotenv import load_dotenv

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", help="language model selected in the settings file", required=True)
    parser.add_argument("--settings", type=Path, default=DEFAULT_SETTINGS)
    parser.add_argument(
        "--live", action="store_true", required=True, help="authorize paid calibration within the configured limits"
    )
    args = parser.parse_args()
    load_dotenv(".env", override=False)
    pilot(args.out, args.model, read_settings(args.settings))
