"""Record and replay task demonstrations.

A demo run directory holds what its session is defined by (``manifest.json``: task, seed, length, config, robot and
backend) and the actions the env received (``demo.npz``). :func:`replay_demo` rebuilds that session, feeds the actions
back open loop and records it again. Uses:

- the same demonstration with other cameras or image sizes, without the controller that produced it;
- a check that a demo is a faithful record: the replay is compared with its source and must reproduce it.

**What "reproduce" means.** :func:`compare_runs` compares the event logs (wall-clock fields and the controller's own
state aside) and every array of the two ``demo.npz`` files, step by step, with no tolerance. On one machine and one set
of libraries the physics is bit-for-bit repeatable (``tests/integration/test_determinism_processes.py``), so a replay
there is identical. Across machines or library versions the last bits can differ and contact amplifies them: the report
then says from which control step. A replay that differs is still a valid run of its own (its observations, frames and
events belong together), but it is not the source demonstration.

The task fingerprint covers config, evidence, protocol and models, not code: a change to an env's code leaves the
fingerprint alone and shows up here as a replay that differs.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import fields, is_dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from deploybench import __version__
from deploybench.core.results import ControllerCard, _json_default, read_run
from deploybench.core.timing import Timing
from deploybench.tasks.common.runner import (
    WALL_CLOCK_FIELDS,
    Controller,
    _diff_paths,
    controller_card,
    controller_stats,
)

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


REPORT = "replay.json"
# what the controller says about itself: a replay is a different controller by construction
_CONTROLLER_FIELDS = ("controller_state", "controller_stats")


class ReplayController:
    """Feeds the actions of a recorded demo back, one per control step, whatever the observation is."""

    name = "replay"
    kind = "replay"
    version = __version__
    state = "replay"

    def __init__(self, source: str | Path) -> None:
        source = Path(source)
        manifest, _, _ = read_run(source)
        with np.load(source / "demo.npz") as data:
            action = data["action"]
            self.actions = np.asarray(action, dtype=float)
            has_mask = "action_held" in data.files
            self.held = np.asarray(data["action_held"], dtype=bool) if has_mask else np.zeros(len(action), dtype=bool)
            self._labels = {k.removeprefix("expert/"): data[k] for k in data.files if k.startswith("expert/")}
        # demos recorded before the hold mask kept single-precision actions: the env then receives rounded targets
        self.exact = has_mask and action.dtype == np.float64
        config = manifest["controller"].get("config") or {}
        mode = config.get("control_mode", config.get("inputs", {}).get("control_mode", "eef_abs_pose"))
        self.card = ControllerCard(
            name=self.name,
            kind=self.kind,
            version=self.version,
            config={
                "control_mode": mode,
                "source_run_id": manifest["run_id"],
                "source_controller": manifest["controller"],
            },
        )
        self._step = 0
        self.overrun = 0

    def reset(self, env: Any, obs: dict) -> None:
        if self.card.config["control_mode"] != "eef_abs_pose":
            env.set_control_mode(self.card.config["control_mode"])
        self._step = 0
        self.overrun = 0

    def act(self, obs: dict) -> np.ndarray | None:
        i = self._step
        self._step += 1
        if i >= len(self.actions):  # the replay outlived its source: it has diverged; hold and count
            self.overrun += 1
            return None
        return None if self.held[i] else self.actions[i].copy()

    def annotate(self) -> dict[str, np.ndarray]:
        """The source controller's labels of the step just acted on, so the replayed demo keeps them."""
        if not len(self.actions):
            return {}
        i = min(self._step - 1, len(self.actions) - 1)
        return {k: v[i] for k, v in self._labels.items()}

    def stats(self) -> dict[str, int]:
        return {"replayed_steps": min(self._step, len(self.actions)), "overrun_steps": self.overrun}


def _like(current: Any, value: Any) -> Any:
    if is_dataclass(current) and not isinstance(current, type) and isinstance(value, Mapping):
        return restore_config(current, value)
    if isinstance(current, tuple) and isinstance(value, list):  # JSON has no tuples
        if len(current) == len(value):
            return tuple(_like(c, v) for c, v in zip(current, value, strict=True))
        return tuple(_like(current[0], v) if current else v for v in value)
    return value


def restore_config(default: Any, values: Mapping[str, Any]) -> Any:
    """The task config a manifest recorded: ``default`` (a config dataclass) with the values of ``values``."""
    changes = {
        f.name: _like(getattr(default, f.name), values[f.name]) for f in fields(default) if f.init and f.name in values
    }
    return replace(default, **changes)


def _canonical(value: Any) -> Any:
    return json.loads(json.dumps(value, default=_json_default))


def manifest_config(task_id: str, values: Mapping[str, Any]) -> Any:
    """The config of ``task_id`` with the values a run's manifest recorded; refuses a config it cannot restore."""
    from deploybench.core.registry import _resolve, spec

    cfg = restore_config(_resolve(spec(task_id).config)(), values)
    restored = _canonical(cfg.to_dict())
    if json.dumps(restored, sort_keys=True) != json.dumps(_canonical(values), sort_keys=True):
        raise ValueError(
            f"{task_id}: the recorded config cannot be restored on this version (differs at: "
            f"{', '.join(_diff_paths(restored, _canonical(values)))})"
        )
    return cfg


def comparable_events(events: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """An event log without what a replay cannot share with its source: wall-clock fields and controller states."""
    drop = (*WALL_CLOCK_FIELDS, *_CONTROLLER_FIELDS)
    rows = [{k: v for k, v in e.items() if k not in drop} for e in events if e["type"] != "controller"]
    for row in rows:
        if row.get("timing", {}).get("mode") == "paused_world":
            row["timing"] = {k: v for k, v in row["timing"].items() if k != "inference_s"}
    return rows


def _first_different_row(a: np.ndarray, b: np.ndarray) -> tuple[int | None, float]:
    """First row where two arrays differ (NaN equals NaN) and the largest absolute difference."""
    if a.shape != b.shape:
        return 0, float("inf")
    if not len(a):
        return None, 0.0
    if a.dtype.kind not in "fiub" or b.dtype.kind not in "fiub":
        same = a == b
        diff = np.where(same, 0.0, np.inf)
    else:
        x, y = a.astype(float), b.astype(float)
        same = (x == y) | (np.isnan(x) & np.isnan(y))
        with np.errstate(invalid="ignore"):
            diff = np.where(same, 0.0, np.nan_to_num(np.abs(x - y), nan=np.inf))
    bad = ~same.reshape(len(a), -1).all(axis=1)
    return (int(np.argmax(bad)) if bad.any() else None), float(diff.max(initial=0.0))


def compare_runs(source: str | Path, replay: str | Path) -> dict[str, Any]:
    """How a replay differs from its source demo: events, then every shared ``demo.npz`` array, row by row.

    Row ``i`` of an observation is what the controller saw before action ``i``: a first different step of ``i``
    means the state after action ``i - 1`` is where the two runs part (step 0: the reset itself).
    """
    source, replay = Path(source), Path(replay)
    src_manifest, src_events, _ = read_run(source)
    a, b = comparable_events(src_events), comparable_events(read_run(replay)[1])
    first_event = next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), None)
    if first_event is None and len(a) != len(b):
        first_event = min(len(a), len(b))
    first_step: int | None = None
    max_abs_diff: dict[str, float] = {}
    with np.load(source / "demo.npz") as da, np.load(replay / "demo.npz") as db:
        steps = (len(da["action"]), len(db["action"]))
        n = min(steps)
        only_one = sorted(set(da.files) ^ set(db.files))
        for key in sorted(set(da.files) & set(db.files)):
            row, diff = _first_different_row(da[key][:n], db[key][:n])
            if row is not None:
                max_abs_diff[key] = diff
                first_step = row if first_step is None else min(first_step, row)
    if first_step is None and steps[0] != steps[1]:
        first_step = n
    return {
        "source": str(source),
        "source_run_id": src_manifest["run_id"],
        "steps": list(steps),
        "events": [len(a), len(b)],
        "events_equal": first_event is None,
        "first_different_event": first_event,
        "first_different_step": first_step,
        "max_abs_diff": max_abs_diff,
        "arrays_in_one_only": only_one,
        "identical": first_event is None and first_step is None and not only_one,
    }


def _recorded_cameras(source: Path) -> tuple[tuple[str, ...], tuple[int, int] | None]:
    """Frame folders of a demo and the size of its images, or ``((), None)`` when it has none."""
    frames = source / "frames"
    if not frames.is_dir():
        return (), None
    folders = sorted(p for p in frames.iterdir() if p.is_dir())
    first = next((f for folder in folders for f in sorted(folder.glob("*.jpg"))), None)
    if first is None:
        return tuple(p.name for p in folders), None
    from PIL import Image

    with Image.open(first) as image:
        return tuple(p.name for p in folders), image.size


def replay_demo(
    source: str | Path,
    out_dir: str | Path,
    *,
    cameras: Sequence[str] | None = None,
    image_size: tuple[int, int] | None = None,
    check_fingerprint: bool = True,
    video_camera: str | None = None,
) -> dict[str, Any]:
    """Replay the demo in ``source`` into the new run directory ``out_dir`` and compare the two.

    ``cameras`` and ``image_size`` (width, height) default to those of the source; ``cameras=()`` records state and
    actions only. The run directory gets ``demo.npz``, ``frames/`` and ``replay.json`` (the returned report of
    :func:`compare_runs`, plus ``exact_actions``: False for a source recorded before actions were kept exactly).
    """
    from deploybench.core.fingerprint import fingerprint
    from deploybench.core.registry import _resolve, spec

    source, out_dir = Path(source), Path(out_dir)
    if out_dir.resolve() == source.resolve():
        raise ValueError("the replay needs its own run directory")
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"{out_dir} is not empty")
    manifest, _, _ = read_run(source)
    task = spec(manifest["task_id"])
    if not task.runner:
        raise ValueError(f"{task.id} has no session runner")
    current = fingerprint(task.id)
    if check_fingerprint and current != manifest["task_fingerprint"]:
        raise ValueError(
            f"{source}: recorded on {task.id} with fingerprint {manifest['task_fingerprint']}, this version has "
            f"{current}: not the same task definition"
        )
    cfg = manifest_config(task.id, manifest["config"])
    recorded_cameras, recorded_size = _recorded_cameras(source)
    controller = ReplayController(source)
    recorder = DemoRecorder(
        controller,
        out_dir,
        recorded_cameras if cameras is None else tuple(cameras),
        image_size or recorded_size or (320, 240),
    )
    clock = manifest["protocol"].get("timing") or {}
    timing = Timing() if clock.get("mode") == "paused_world" and clock.get("period_ticks") == 1 else None
    # A bounded order may end on success, failure or stall before its deadline.
    order = manifest["controller"]["config"].get("order_rules")
    monitor = None
    if order:
        from deploybench.evaluation.protocol import OrderMonitor

        monitor = OrderMonitor(task.id, order, manifest["protocol"]["seconds"])
    _resolve(task.runner)(
        out_dir,
        seconds=manifest["protocol"]["seconds"],
        seed=manifest["protocol"]["seed"],
        robot=manifest["embodiment"],
        backend=manifest["backend"] or "mujoco",
        controller=recorder,
        task_cfg=cfg,
        timing=timing,
        video_camera=video_camera,
        after_step=monitor,
    )
    recorder.save()
    report = {**compare_runs(source, out_dir), "exact_actions": controller.exact}
    if monitor is not None:
        expected = read_run(source)[1][-1]["controller_stats"]["order"]
        report["order_equal"] = expected == monitor.result()
        report["identical"] &= report["order_equal"]
    (out_dir / REPORT).write_text(json.dumps(report, indent=1))
    return report
