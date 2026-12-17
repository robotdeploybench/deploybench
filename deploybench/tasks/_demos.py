"""Record demonstrations while a session runs: a controller wrapper that works for any task env.

The wrapped controller drives as usual, so the session stays a normal ``deploybench.run/1`` run
that ``deploybench verify`` checks. :meth:`DemoRecorder.save` adds to the run directory:

- ``demo.npz``: one row per control step. ``proprio/*`` is what a real robot measures,
  ``privileged/*`` is simulator state (never a policy input unless the track allows it),
  ``action`` is the env action taken from that observation, and ``expert/*`` holds the
  controller's optional ``annotate()`` labels. ``action`` is kept in double precision and
  ``action_held`` marks the steps where the controller returned ``None`` (``action`` is then the
  equivalent hold action), so ``deploybench.tasks._replay`` can feed back exactly what the env received.
- ``frames/<camera>/<step>.jpg``: the camera images of the same steps.

Outcome labels come from the run's ``events.jsonl``; event times and ``time`` share one clock.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from deploybench.tasks._runner import Controller, controller_card, controller_stats

PROPRIO_KEYS = ("robot_qpos", "robot_qpos_cmd", "tcp_pos", "tcp_quat", "gripper_cmd")


class DemoRecorder:
    """Wraps a controller and keeps every ``(observation, images, action)`` it acts on."""

    def __init__(
        self,
        inner: Controller,
        out_dir: str | Path,
        cameras: tuple[str, ...] = (),
        image_size: tuple[int, int] = (320, 240),
    ) -> None:
        self.inner, self.cameras, self.image_size = inner, tuple(cameras), image_size
        self.frame_dir = Path(out_dir)
        self._rows: dict[str, list] = {}
        self._steps = 0

    @property
    def card(self):
        return controller_card(self.inner)

    @property
    def state(self) -> Any:
        return getattr(self.inner, "state", None)

    def stats(self) -> dict | None:
        return controller_stats(self.inner)

    def reset(self, env, obs: dict) -> None:
        # a camera may also be named by its frame folder ("robot_left_wrist_cam"), as the replay of a demo does
        folders = {c.replace("/", "_"): c for c in env.scene.cameras}
        self.cameras = tuple(c if c in env.scene.cameras else folders.get(c, c) for c in self.cameras)
        unknown = [c for c in self.cameras if c not in env.scene.cameras]
        if unknown:
            raise ValueError(f"unknown camera(s) {unknown}; cameras: {', '.join(env.scene.cameras)}")
        self.env = env
        self._rows, self._steps = {}, 0
        self.inner.reset(env, obs)

    def act(self, obs: dict) -> np.ndarray | None:
        self._capture(self._steps)
        action = self.inner.act(obs)
        taken = self.env.hold_action() if action is None else action
        row = {"action": np.array(taken, dtype=np.float64), "action_held": np.array(action is None)}
        for key, value in obs.items():
            if isinstance(value, (np.ndarray, float, int, bool, np.number)):
                group = "proprio" if key in PROPRIO_KEYS else "privileged"
                name = key if key == "time" else f"{group}/{key}"
                row[name] = np.array(value)
        annotate = getattr(self.inner, "annotate", None)
        if callable(annotate):
            row.update({f"expert/{k}": np.array(v) for k, v in annotate().items()})
        for key, value in row.items():
            self._rows.setdefault(key, []).append(value)
        self._steps += 1
        return action

    def _capture(self, step: int) -> None:
        if not self.cameras:
            return
        from PIL import Image

        for camera in self.cameras:
            folder = self._pending / camera.replace("/", "_")
            folder.mkdir(parents=True, exist_ok=True)
            Image.fromarray(self.env.render(camera, *self.image_size)).save(folder / f"{step:06d}.jpg", quality=90)

    @property
    def _pending(self) -> Path:
        # the run writer needs an empty run directory, so images wait next to it until save()
        return self.frame_dir.with_name(self.frame_dir.name + ".frames")

    def save(self) -> Path:
        """Write ``demo.npz`` (and move the frames) into the run directory. Call after the session."""
        if self._pending.exists():
            self._pending.rename(self.frame_dir / "frames")
        path = self.frame_dir / "demo.npz"
        np.savez_compressed(path, **{k: np.stack(v) for k, v in self._rows.items()})
        return path
