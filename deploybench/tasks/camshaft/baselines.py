"""Floor references for CamshaftTending-v0: ``"hold"`` and ``"random"``.

``"hold"`` (in ``deploybench.tasks._runner``) keeps the rest pose and loads nothing. The random controller is the
shared one (``deploybench.tasks._controllers``; ``make_controller("random")``): a bounded random walk of each arm's
TCP target around its rest pose with random gripper flips. It is re-exported here so the old
``deploybench.tasks.camshaft.baselines:RandomController`` string keeps working.
"""

from __future__ import annotations

from deploybench.tasks._controllers import RandomController

__all__ = ["RandomController"]
