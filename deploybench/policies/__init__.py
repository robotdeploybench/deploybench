"""Public policy API. Import array operations only when a controller is requested."""

from typing import TYPE_CHECKING

from deploybench.embodiments.control import InvalidCommand
from deploybench.policies.registry import POLICIES, PolicySpec, load_runner

if TYPE_CHECKING:
    from .chunked import ChunkedController
    from .interface import Inputs, Policy, PolicyClient, Remote, Stay, actions, load_policy
    from .presets import CHECKPOINTS, HUB, load_preset

__all__ = [
    "CHECKPOINTS",
    "HUB",
    "POLICIES",
    "ChunkedController",
    "Inputs",
    "InvalidCommand",
    "Policy",
    "PolicyClient",
    "PolicySpec",
    "Remote",
    "Stay",
    "actions",
    "load_policy",
    "load_preset",
    "load_runner",
]


def __getattr__(name: str):
    if name in {"CHECKPOINTS", "HUB", "load_preset"}:
        from . import presets

        return getattr(presets, name)
    if name == "ChunkedController":
        from .chunked import ChunkedController

        return ChunkedController
    if name in {"Inputs", "Policy", "PolicyClient", "Remote", "Stay", "actions", "load_policy"}:
        from . import interface

        return getattr(interface, name)
    raise AttributeError(name)
