"""Robots (embodiments) from MuJoCo Menagerie at a pinned commit.

Importing this package pulls no simulator: the catalogue is plain data. ``robot_spec``,
``attach_robot``, ``card_root_pose`` and ``home_qpos`` live in :mod:`deploybench.embodiments.build`
(needs mujoco) and are loaded on first access.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from deploybench.embodiments.catalog import get, ids

__all__ = ["attach_robot", "card_root_pose", "get", "home_qpos", "ids", "robot_spec"]

_BUILD = frozenset({"attach_robot", "card_root_pose", "home_qpos", "robot_spec"})


def __getattr__(name: str) -> Any:
    if name in {"get", "ids"}:
        from deploybench.embodiments import catalog

        return getattr(catalog, name)
    if name in _BUILD:
        from deploybench.embodiments import build

        return getattr(build, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
