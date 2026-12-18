"""Physics solvers available to task specs and commands. No simulation imports at discovery."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from deploybench.sim.interface import SimBackend


@dataclass(frozen=True)
class Solver:
    factory: str
    extra: str
    cuda: bool = False
    batched: bool = False


SOLVERS = {
    "mujoco": Solver("deploybench.sim.mujoco_backend:MujocoBackend", "mujoco"),
    "steel": Solver("deploybench.sim.steel_lane:make_steel", "steel", cuda=True, batched=True),
}
BACKENDS = tuple(SOLVERS)


def make_backend(name: str, model, *, take_ownership: bool = False) -> SimBackend:
    """Construct the requested solver. Only transfer ownership of an unshared, fresh model."""
    if name not in SOLVERS:
        raise NotImplementedError(f"unknown backend {name!r} (available: {', '.join(BACKENDS)})")
    solver = SOLVERS[name]
    module, _, attr = solver.factory.partition(":")
    try:
        factory = getattr(import_module(module), attr)
        return factory(model, take_ownership=take_ownership)
    except ImportError as exc:
        device = " and CUDA" if solver.cuda else ""
        raise ImportError(
            f"{name} requires the {solver.extra} extra{device}. Run uv sync --extra {solver.extra}"
        ) from exc
