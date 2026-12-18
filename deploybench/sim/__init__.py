"""Backend-agnostic simulation layer.

A task's process logic (machine timing, judging, supply, assists) talks only to
:class:`deploybench.sim.interface.SimBackend`. Backends (MuJoCo and Steel)
implement it on top of one compiled scene; robots come from MuJoCo Menagerie
(:mod:`deploybench.embodiments`) and are driven through joint-position targets computed by a
backend-independent IK controller (mink). Importing this package pulls no simulator.
"""

from typing import TYPE_CHECKING

from deploybench.sim.registry import BACKENDS, make_backend

if TYPE_CHECKING:
    from deploybench.sim.interface import MENAGERIE_COMMIT, ArmSpec, Embodiment, SimBackend

__all__ = ["BACKENDS", "make_backend", "MENAGERIE_COMMIT", "ArmSpec", "Embodiment", "SimBackend"]


def __getattr__(name: str):
    # The registry and CLI must be usable without importing NumPy.
    if name in {"MENAGERIE_COMMIT", "ArmSpec", "Embodiment", "SimBackend"}:
        from deploybench.sim import interface

        return getattr(interface, name)
    raise AttributeError(name)
