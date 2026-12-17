"""What the shared viewer (``deploybench.scripts.viewer``) needs to know about a task. Simulator-free data.

A task declares one ``VIEW`` in its ``view.py`` and registers it as ``TaskSpec.viewer``
(``"deploybench.tasks.<name>.view:VIEW"``); ``python -m deploybench.scripts.watch --task <id>`` then shows it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field


@dataclass(frozen=True)
class ViewSpec:
    """The task-specific part of the viewer: controller, camera insets, camera pose and the scoreboard."""

    env_module: str  # module with ``CONTROL_DT`` and ``make_env``
    expert: str  # "module:factory" of the default controller
    level_experts: dict[str, str] = field(default_factory=dict)  # protocol level -> its own expert, where one exists
    cameras: tuple[tuple[str, str], ...] = ()  # (camera name, label), left to right; empty: plain viewer, no insets
    lookat: tuple[float, float, float] = (0.55, 0.0, 0.05)  # viewer camera target (m)
    distance: float = 1.8
    azimuth: float = -35.0
    elevation: float = -30.0
    zoom: dict[str, tuple[float, float, float, float]] = field(default_factory=dict)  # camera -> kept (l, t, r, b)
    tally: tuple[str, ...] = ()  # scoreboard counters, in display order
    # event -> optional line to print; updates the counters in place
    on_event: Callable[[dict, dict[str, int]], str | None] = lambda event, tally: None  # noqa: E731
    robot_cameras: dict[str, tuple[tuple[str, str], ...]] = field(default_factory=dict)  # robot id -> cameras
    reference_robot_only: bool = True  # the insets need the cameras of the reference robot
