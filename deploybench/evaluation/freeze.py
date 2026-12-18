"""Capture or check a pre-evaluation contract without loading a simulator or controller."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from deploybench import __version__, registered_tasks, spec
from deploybench.assets.library import asset_identity, check_assets
from deploybench.core.fingerprint import digest, fingerprint, recorded_fingerprints
from deploybench.core.provenance import software
from deploybench.core.registry import _resolve
from deploybench.sim.interface import MENAGERIE_COMMIT


def snapshot():
    import importlib

    errors = check_assets()
    if errors:
        raise ValueError(f"asset mismatch: {errors[:3]}")
    expected = recorded_fingerprints()
    if set(registered_tasks()) != set(expected):
        raise ValueError("tasks and fingerprint registry differ")
    tasks = {}
    for name in registered_tasks():
        task = spec(name)
        if fingerprint(name) != expected[name]:
            raise ValueError(f"fingerprint mismatch for {name}")
        if importlib.import_module(task.evidence).check():
            raise ValueError(f"parameter mismatch for {name}")
        tasks[name] = {
            "fingerprint": expected[name],
            "protocol": _resolve(task.protocol),
            "status": task.status,
            "observation": list(_resolve(task.env_spec).names()),
            "summary": task.summarizer,
        }
    base = Path(__file__).resolve().parents[1]
    sources = {str(f.relative_to(base)): hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(base.rglob("*.py"))}
    return {
        "schema": "deploybench.freeze/1",
        "version": __version__,
        "source_digest": digest(sources),
        "assets": asset_identity(),
        "menagerie": MENAGERIE_COMMIT,
        "tasks": tasks,
    }


def freeze(design=None):
    data = {"contract": snapshot(), "software": software()}
    if data["software"]["git"].get("dirty") is not False:
        raise ValueError("freeze requires a clean Git checkout")
    if design:
        from deploybench.evaluation.experiments import load, prepare

        config = load(design)
        for part in config["seeds"]:
            if config["seeds"][part]:
                prepare(config, part)
        data["design_digest"] = digest(config)
    return {**data, "digest": digest(data)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--design", type=Path)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", type=Path)
    mode.add_argument("--check", type=Path)
    args = p.parse_args(argv)
    current = freeze(args.design)
    if args.write:
        args.write.parent.mkdir(parents=True, exist_ok=True)
        with args.write.open("x") as out:
            json.dump(current, out, indent=2, sort_keys=True, allow_nan=False)
    elif json.loads(args.check.read_text()) != json.loads(json.dumps(current)):
        raise SystemExit("frozen environment or design differs")
    print(current["digest"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
