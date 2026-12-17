"""Shared helpers of the reset audit and determinism tests (RTB-2.5.1, RTB-2.6.1, RTB-2.6.2).

Not a test module (leading underscore). ``env_state`` reduces everything that can carry state between two
``reset`` calls to comparable values: the MuJoCo ``MjData`` fields that persist (including the solver warm start),
the model fields the backend edits (hidden bodies), the backend's own bookkeeping and the plain state of the task
process.
"""

from __future__ import annotations

import hashlib
import importlib
import json
from typing import Any

import numpy as np

TASKS = {
    "BoxFolding-v0": "deploybench.tasks.box_folding.env",
    "ArtichokeLoading-v0": "deploybench.tasks.artichoke.env",
    "BoxPacking-v0": "deploybench.tasks.box_packing.env",
    "ScrewSorting-v0": "deploybench.tasks.screw_sorting.env",
    "CamshaftTending-v0": "deploybench.tasks.camshaft.env",
}
EXPERTS = {
    "BoxFolding-v0": "deploybench.tasks.box_folding.expert:make_expert",
    "ArtichokeLoading-v0": "deploybench.tasks.artichoke.expert:make_expert",
    "BoxPacking-v0": "deploybench.tasks.box_packing.expert:make_expert",
    "ScrewSorting-v0": "deploybench.tasks.screw_sorting.expert:make_expert",
    "CamshaftTending-v0": "deploybench.tasks.camshaft.expert:ScriptedExpert",
}
WALL_CLOCK = ("wall_s", "rtf", "controller_latency_ms_mean", "controller_latency_ms_p95")

# MjData fields that survive a step and so can leak into the next session
DATA_FIELDS = (
    "time", "qpos", "qvel", "qacc", "qacc_warmstart", "ctrl", "act",
    "xfrc_applied", "qfrc_applied", "mocap_pos", "mocap_quat",
)  # fmt: skip
# model fields the backend rewrites when it hides or shows a body
MODEL_FIELDS = ("geom_contype", "geom_conaffinity", "geom_group", "geom_rgba")


def make_env(task: str, robot: str | None = None):
    return importlib.import_module(TASKS[task]).make_env(robot=robot)


def digest(*arrays) -> str:
    m = hashlib.sha256()
    for a in arrays:
        m.update(np.ascontiguousarray(a).tobytes())
    return m.hexdigest()


def data_digest(sim) -> dict[str, str]:
    out = {f: digest(getattr(sim.data, f)) for f in DATA_FIELDS}
    out.update({f: digest(getattr(sim.model, f)) for f in MODEL_FIELDS})
    return out


def _plain(v: Any):
    """A comparable, JSON-able copy of a value, or ``NotImplemented`` when it is not plain state."""
    if isinstance(v, np.ndarray):
        return {"__nd__": digest(v), "shape": list(v.shape), "dtype": str(v.dtype)}
    if isinstance(v, np.generic):
        return v.item()
    if v is None or isinstance(v, bool | int | float | str):
        return v
    if isinstance(v, np.random.Generator):
        return json.loads(json.dumps(v.bit_generator.state, default=int))
    if isinstance(v, list | tuple):
        items = [_plain(x) for x in v]
        return NotImplemented if any(x is NotImplemented for x in items) else items
    if isinstance(v, dict) and all(isinstance(k, str | int) for k in v):
        items = {str(k): _plain(x) for k, x in v.items()}
        return NotImplemented if any(x is NotImplemented for x in items.values()) else items
    return NotImplemented


def process_state(process) -> dict[str, Any]:
    """Plain attributes of the task process (NaN and inf are kept as JSON ``NaN``/``Infinity``)."""
    out = {}
    for k, v in sorted(vars(process).items()):
        p = _plain(v)
        if p is not NotImplemented:
            out[k] = p
    return json.loads(json.dumps(out, default=str, sort_keys=True))


def backend_state(sim) -> dict[str, Any]:
    return {"hidden": sorted(int(b) for b in sim._hidden), "kin_stale": bool(sim._kin_stale)}


def env_state(env) -> dict[str, Any]:
    """Everything of an env that should be a function of the seed alone right after ``reset``."""
    return {
        "data": data_digest(env.sim),
        "backend": backend_state(env.sim),
        "process": process_state(env.process),
        "q_cmd": digest(env._q_cmd),
        "gripper_cmd": env._gripper_cmd.tolist(),
        "pending_events": list(env._events),
    }


def obs_digest(obs: dict) -> str:
    arrays = []
    for k in sorted(obs):
        a = np.asarray(obs[k])
        if a.dtype.kind in "fiub":
            arrays.append(a.astype(float))
    return digest(*arrays)


def strip_wall(events: list[dict]) -> list[dict]:
    return [{k: v for k, v in e.items() if k not in WALL_CLOCK} for e in events]


def pool_bodies(env) -> tuple[str, ...]:
    """Names of the free pool bodies (the process hides and shows them), whatever the task calls them."""
    b = env.process.bindings
    for attr in ("bodies", "boxes", "parts"):
        if hasattr(b, attr):
            return tuple(getattr(b, attr))
    raise AttributeError(f"{type(b).__name__} names no pool of bodies")
