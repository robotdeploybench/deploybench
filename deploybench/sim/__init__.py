"""Backend-agnostic simulation layer.

A task's process logic (machine timing, judging, supply, assists) talks only to
:class:`deploybench.sim.interface.SimBackend`. Backends (MuJoCo and Steel)
implement it on top of one compiled scene; robots come from MuJoCo Menagerie
(:mod:`deploybench.embodiments`) and are driven through joint-position targets computed by a
backend-independent IK controller (mink). Importing this package pulls no simulator.
"""

from deploybench.registry import BACKENDS
from deploybench.sim.interface import MENAGERIE_COMMIT, ArmSpec, Embodiment, SimBackend

__all__ = ["BACKENDS", "make_backend", "MENAGERIE_COMMIT", "ArmSpec", "Embodiment", "SimBackend"]


def make_backend(name: str, model, *, take_ownership: bool = False) -> SimBackend:
    """Compile the selected solver lazily. Never substitute a different physics engine.

    A backend changes visibility and collision masks on its private model. Only
    pass ``take_ownership=True`` for a fresh model that no other caller will use.
    """
    if name == "mujoco":
        from deploybench.sim.mujoco_backend import MujocoBackend

        return MujocoBackend(model, take_ownership=take_ownership)
    if name == "steel":
        from deploybench.sim.steel_lane import active_factory

        # Batched collection routes environments built on this thread to a shared engine.
        # These processes need neither Newton nor a CUDA context of their own.
        factory = active_factory()
        if factory is not None:
            return factory(model, take_ownership=take_ownership)
        try:
            from deploybench.sim.steel_backend import SteelBackend
        except ImportError as exc:
            raise ImportError("Steel requires the pinned Newton solver. Run uv sync --extra steel") from exc

        return SteelBackend(model, take_ownership=take_ownership)
    raise NotImplementedError(f"unknown backend {name!r} (available: {', '.join(BACKENDS)})")
