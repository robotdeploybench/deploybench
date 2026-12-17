"""The one session runner every task shares (the run loop itself is ``_runner.run_controller_session``).

A task's ``session.py`` states what is its own (the per-second trace line and the terminal summary line) and gets
``run_session`` from :func:`session_runner`; the signature and behaviour are the same for every task.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from pathlib import Path
from typing import Any

from deploybench.core.timing import Timing
from deploybench.tasks._runner import Controller, run_controller_session


def fmt(x: float | None, spec: str) -> str:
    """``format(x, spec)``, or ``-`` for a metric that is undefined (None)."""
    return "-" if x is None else format(x, spec)


def session_runner(
    *,
    task_id: str,
    protocol: dict[str, Any],
    config_cls: type,
    env_module: str,
    summarize: Callable[[Any], dict[str, Any]],
    trace_line: Callable[[Any, dict], str],
) -> Callable[..., Path]:
    """Build the task's ``run_session``. ``env_module`` is imported on the first call (it needs the simulator);
    it provides ``CONTROL_DT`` and ``make_env(robot=, task_cfg=)``."""

    def run_session(
        out_dir: str | Path,
        seconds: float | None,
        seed: int,
        *,
        robot: str | None = None,
        backend: str = "mujoco",
        controller: str | Controller = "hold",
        viewer: bool = False,
        realtime: bool = False,
        video_camera: str | tuple[str, ...] | None = None,
        after_step: Callable[[Any, dict], bool] | None = None,
        trace: bool = False,
        task_cfg: Any = None,
        timing: Timing | None = None,
    ) -> Path:
        """Run ``seconds`` of simulated time from ``reset(seed)`` and write a ``deploybench.run/1`` directory.

        ``viewer`` opens MuJoCo's passive viewer (``realtime`` paces the loop to the wall clock),
        ``video_camera`` records ``video.mp4`` from one of ``env.scene.cameras`` and ``trace`` prints a line of
        state per simulated second. Returns the run directory.
        """
        env_mod = importlib.import_module(env_module)
        cfg = task_cfg or config_cls()
        return run_controller_session(
            out_dir,
            seconds,
            seed,
            task_id=task_id,
            protocol=protocol,
            cfg=cfg,
            default_cfg=config_cls(),
            make_env=lambda: env_mod.make_env(robot=robot, task_cfg=cfg, backend=backend),
            control_dt=env_mod.CONTROL_DT,
            summarize=summarize,
            trace_line=trace_line,
            controller=controller,
            viewer=viewer,
            realtime=realtime,
            video_camera=video_camera,
            after_step=after_step,
            trace=trace,
            timing=timing,
        )

    return run_session
