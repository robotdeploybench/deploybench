import json
from pathlib import Path

import yaml

from deploybench.embodiments.control import InvalidCommand as InvalidCommand

_PACKAGE = Path(__file__).resolve().parents[1]
_CONFIG = _PACKAGE / "configs/policies"
if not _CONFIG.is_dir():
    _CONFIG = _PACKAGE.parent / "configs/policies"

# Benchmark fixtures and known Hub commits are internal reproducibility metadata.
HUB = json.loads((_CONFIG / "hub.lock.json").read_text())


def load_policy(path):
    spec = yaml.safe_load(path.read_text())
    if not isinstance(spec, dict) or not isinstance(spec.get("checkpoint"), str) or not spec["checkpoint"].strip():
        raise ValueError(f"{path}: expected a checkpoint ID")
    if path.stem == "dream1":
        return spec
    for key in ("num_steps", "horizon"):
        if type(spec.get(key)) is not int or spec[key] < 1:
            raise ValueError(f"{path}: expected a positive integer for {key}")
    spec["revision"] = HUB["revisions"].get(spec["checkpoint"], "main")
    return {**HUB.get(path.stem, {}), **spec}


CHECKPOINTS = {path.stem: load_policy(path) for path in sorted(_CONFIG.glob("*.yaml"))}
CHECKPOINTS["inspect"] = HUB["inspect"]
