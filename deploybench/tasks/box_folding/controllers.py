"""Reference controllers of BoxFolding-v0 besides the scripted expert.

``"hold"`` and ``"random"`` are built into the session runner (``deploybench.tasks._runner``,
``deploybench.tasks._controllers``) and work on every task. Put a controller here only when it needs this task's
workspace, e.g. a random walk bounded to the bench instead of around the rest pose.
"""

from __future__ import annotations

from deploybench.tasks._controllers import RandomController


def make_random() -> RandomController:
    """The shared seeded random walk around the rest pose: ``"deploybench.tasks.box_folding.controllers:make_random"``."""
    return RandomController()
