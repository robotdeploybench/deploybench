"""The session loop and controller plumbing every task shares.

Controllers have ``reset(env, obs)``, ``act(obs) -> action`` (``None`` holds the joint targets) and
a ``state`` string whose changes are logged as ``controller`` events. Built-in: ``"hold"`` and
``"random"`` (``deploybench.tasks.common.controllers``). A ``"module:callable"`` string or any object with that
interface plugs in a policy. Default latency mode is
``paused_world``: simulated time, controller latency and wall time are recorded separately, and the
summary is computed from the event log on disk only, so ``deploybench verify`` re-derives it.
"""

from __future__ import annotations

import functools
import importlib
import time
import warnings
from collections.abc import Callable, Generator
from dataclasses import asdict, is_dataclass
from itertools import count
from pathlib import Path
from typing import Any

import numpy as np

from deploybench import __version__
from deploybench.core.fingerprint import fingerprint
from deploybench.core.registry import TaskSpec, _resolve
from deploybench.core.results import ControllerCard, Protocol, RunManifest, RunWriter, read_run
from deploybench.core.timing import Schedule, Timing
from deploybench.policies.interface import Policy
from deploybench.tasks.common.controllers import Controller as Controller
from deploybench.tasks.common.controllers import HoldController as HoldController

VIDEO_FPS = 10  # one frame every second control step
# session_end fields that depend on the host, not on the simulation: ignored when comparing logs
WALL_CLOCK_FIELDS = (
    "wall_s",
    "rtf",
    "controller_latency_ms_mean",
    "controller_latency_ms_p95",
    "controller_s",
    "additional_s",
)


# controllers every task accepts by name: factories are imported on first use ("expert_video" only
# resolves for BoxFolding-v0: it needs that task's observation)
BUILTIN_CONTROLLERS = {
    "random": "deploybench.tasks.common.controllers:make_random",
    "expert_video": "deploybench.tasks.box_folding.expert_video:make_expert",  # BoxFolding-v0 only: the video-faithful expert
}


def make_controller(controller: str | Controller) -> Controller:
    """Resolve ``"hold"``, ``"random"``, ``"expert_video"`` (BoxFolding-v0) or ``"module:callable"``; objects pass through."""
    if not isinstance(controller, str):
        missing = [m for m in ("reset", "act") if not callable(getattr(controller, m, None))]
        if missing:
            raise TypeError(f"controller {controller!r} lacks {', '.join(missing)}()")
        return controller
    if controller == "hold":
        return HoldController()
    if controller in BUILTIN_CONTROLLERS:
        return make_controller(BUILTIN_CONTROLLERS[controller])
    if ":" in controller:
        module, _, attr = controller.partition(":")
        return make_controller(getattr(importlib.import_module(module), attr)())
    raise ValueError(f"unknown controller {controller!r} (use 'hold', 'random', 'expert_video' or 'module:callable')")


def _jsonable_config(cfg: Any) -> dict[str, Any]:
    if is_dataclass(cfg) and not isinstance(cfg, type):
        return asdict(cfg)
    return dict(cfg) if isinstance(cfg, dict) else {}


def controller_card(ctrl: Controller) -> ControllerCard:
    """The controller's own ``card`` if it has one, else one built from its attributes.

    A controller from outside this package that does not declare ``kind`` is recorded as
    ``unspecified`` rather than guessed, so a learned policy is never filed as scripted.
    """
    card = getattr(ctrl, "card", None)
    if isinstance(card, ControllerCard):
        return card
    builtin = type(ctrl).__module__.startswith("deploybench.")
    return ControllerCard(
        name=str(getattr(ctrl, "name", type(ctrl).__name__)),
        kind=str(getattr(ctrl, "kind", "scripted" if builtin else "unspecified")),
        version=getattr(ctrl, "version", __version__ if builtin else None),
        config=_jsonable_config(getattr(ctrl, "config", None) or getattr(ctrl, "cfg", None)),
        weights=getattr(ctrl, "weights", None),
    )


def _diff_paths(a: Any, b: Any, prefix: str = "") -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        out: list[str] = []
        for k in sorted(set(a) | set(b), key=str):
            out += _diff_paths(a.get(k), b.get(k), f"{prefix}{k}.")
        return out
    return [] if a == b else [prefix.rstrip(".")]


def level_config(task_id: str, level: str) -> Any:
    """The task config of one of the levels of a task's protocol (e.g. a line pace)."""
    from deploybench.core.registry import spec

    task = spec(task_id)
    levels = (_resolve(task.protocol) if task.protocol else {}).get("levels", {})
    if level not in levels:
        raise ValueError(f"{task_id} has no level {level!r} (levels: {', '.join(levels) or 'none'})")
    cfg = _resolve(task.config)()
    for path, value in levels[level].items():
        *parents, name = path.split(".")
        setattr(functools.reduce(getattr, parents, cfg), name, value)
    return cfg


def protocol_seconds(protocol: dict, values: dict) -> float:
    """Resolve the time budget for the active configuration, including shorter levels."""
    session_s = protocol["session_s"]
    for name, own_s in protocol.get("level_session_s", {}).items():  # levels with their own session length
        settings = protocol["levels"][name].items()
        if all(functools.reduce(lambda d, k: d[k], path.split("."), values) == v for path, v in settings):
            session_s = own_s
    return float(session_s)


def protocol_deviations(default_cfg: Any, cfg: Any, protocol: dict, seconds: float | None, viewer: bool) -> list[str]:
    """Departures from the frozen protocol, declared in the manifest (protocol["deviations_allowed"])."""
    out = []
    values = cfg.to_dict()
    session_s = protocol_seconds(protocol, values)
    if seconds is None:
        out.append("open-ended session")
    elif seconds != session_s:
        out.append(f"session length {seconds:g} s (protocol {session_s:g} s)")
    changed = _diff_paths(default_cfg.to_dict(), cfg.to_dict())
    # a value that one of the protocol's own levels sets is part of the protocol, not a departure from it
    allowed = [(path, v) for level in protocol.get("levels", {}).values() for path, v in level.items()]
    changed = [p for p in changed if (p, functools.reduce(lambda d, k: d[k], p.split("."), values)) not in allowed]
    if changed:
        out.append("task config differs from the defaults: " + ", ".join(changed))
    if viewer:
        out.append("interactive viewer attached (mouse perturbations are not logged)")
    return out


def controller_stats(ctrl: Controller) -> dict[str, Any] | None:
    stats = getattr(ctrl, "stats", None)
    stats = stats() if callable(stats) else stats
    return dict(stats) if isinstance(stats, dict) else None


def video_writer(path: Path) -> Any | None:
    """An mp4 writer, or None with a warning when the ``viz`` extra is missing."""
    try:
        import imageio.v2 as imageio
        import imageio_ffmpeg  # noqa: F401 - the mp4 backend; imageio alone cannot write it
    except ImportError:
        warnings.warn('video skipped: install "deploybench[viz]" (imageio, imageio-ffmpeg)', stacklevel=3)
        return None
    return imageio.get_writer(path, fps=VIDEO_FPS, macro_block_size=16)


def run_controller_session(out_dir: str | Path, seconds: float, seed: int, **options: Any) -> Path:
    """Drive the shared step iterator with a native controller."""
    session = controller_steps(out_dir, seconds, seed, **options)
    action = None
    try:
        while True:
            try:
                ctrl, obs = session.send(action)
            except StopIteration as done:
                return done.value[0]
            action = ctrl.act(obs)
    finally:
        session.close()


def controller_steps(
    out_dir: str | Path,
    seconds: float | None,
    seed: int,
    *,
    task_id: str,
    protocol: dict,
    cfg: Any,
    default_cfg: Any,
    make_env: Callable[[], Any],
    control_dt: float,
    summarize: Callable[[list[dict]], dict],
    trace_line: Callable[[Any, dict], str] | None,
    controller: str | Controller = "hold",
    viewer: bool = False,
    realtime: bool = False,
    video_camera: str | tuple[str, ...] | None = None,
    after_step: Callable[[Any, dict], bool] | None = None,
    trace: bool = False,
    timing: Timing | None = None,
) -> Generator[tuple[Controller, dict], np.ndarray | None, tuple[Path, dict, bool]]:
    """Run ``seconds`` of simulated time from ``reset(seed)`` and write a ``deploybench.run/1`` directory.

    ``env`` (built by ``make_env``) must expose ``process`` with ``time``, ``counts`` and
    ``finalize()`` (optional: events still open when the session ends).
    Yield (controller, observation) for each unscheduled command. Return the run directory,
    final observation and terminal flag.
    """
    from deploybench.assets.library import asset_identity
    from deploybench.sim.interface import MENAGERIE_COMMIT

    if seconds is not None and (not np.isfinite(seconds) or seconds <= 0):
        raise ValueError("seconds must be positive")
    ctrl = make_controller(controller)
    if timing is None and isinstance(ctrl, Policy):
        timing = Timing()
    env = make_env()
    schedule = None
    writer: RunWriter | None = None
    video = handle = None
    frame_wh = (0, 0)
    try:
        cameras = video_camera if isinstance(video_camera, tuple) else (() if video_camera is None else (video_camera,))
        for name in cameras:
            if name not in env.scene.cameras:
                raise ValueError(f"unknown camera {name!r}; cameras: {', '.join(env.scene.cameras)}")
        notes = protocol_deviations(default_cfg, cfg, protocol, seconds, viewer)
        if timing:
            schedule = Schedule(ctrl, control_dt, timing)
            if timing.mode != protocol.get("latency_mode"):
                notes.append(f"latency mode {timing.mode}")
            realtime = realtime or timing.asynchronous
        # Experts select the active gripper and motion parameters during reset.
        task_config = cfg.to_dict()
        obs, info = env.reset(seed=seed)
        ctrl.reset(env, obs)
        manifest = RunManifest(
            task_id=task_id,
            task_fingerprint=fingerprint(task_id),
            controller=controller_card(ctrl),
            protocol=Protocol(
                seconds=seconds,
                seed=seed,
                latency_mode=timing.mode if timing else "paused_world",
                notes="; ".join(notes),
            ),
            config=task_config,
            embodiment=env.embodiment.id,
            backend=env.backend_name,
        )
        if timing:
            manifest.protocol.timing = asdict(timing)
        manifest.hardware.update(sim_device=getattr(env.sim, "device_name", "cpu"))
        manifest.software.update(menagerie_commit=MENAGERIE_COMMIT)
        manifest.software.update(asset_identity())
        writer = RunWriter(out_dir, manifest)
        for ev in info["events"]:
            writer.event(ev)
        state = getattr(ctrl, "state", None)
        if state is not None:
            writer.event({"type": "controller", "t": float(obs["time"]), "state": str(state)})
        if video_camera is not None:
            video = video_writer(writer.dir / "video.mp4")
            w, h = env.scene.camera_res[cameras[0]] if len(cameras) == 1 else (320, 240)
            frame_wh = (max(16, w // 16 * 16), max(16, h // 16 * 16))  # codec blocks: no resize warning
        if viewer:
            import mujoco.viewer

            handle = mujoco.viewer.launch_passive(env.sim.model, env.sim.data, show_left_ui=False, show_right_ui=False)
        frame_every = round(1.0 / (VIDEO_FPS * control_dt))
        trace_every = round(1.0 / control_dt)
        ticks = count() if seconds is None else range(max(1, round(seconds / control_dt)))
        lat: list[float] = []
        steps = 0
        t_wall0 = time.perf_counter()
        for i in ticks:
            t_obs = float(obs["time"])
            if schedule:
                action = schedule.step(i, obs)
                lat = schedule.latencies
            else:
                t_a = time.perf_counter()
                action = yield ctrl, obs
                lat.append(time.perf_counter() - t_a)
            new_state = getattr(ctrl, "state", None)
            if new_state != state:
                state = new_state
                writer.event({"type": "controller", "t": t_obs, "state": str(state)})
            if handle is not None:
                with handle.lock():
                    obs, _, terminated, _, info = env.step(action)
                handle.sync()
            else:
                obs, _, terminated, _, info = env.step(action)
            steps += 1
            for ev in info["events"]:
                if ev["type"] == "batch_done":
                    # The measured compute diagnostic remains meaningful with a synthetic
                    # delay. Coupled inference has already spent its time in the world.
                    ev = {**ev, "controller_s": float(sum(lat))}
                    if schedule and timing.mode != "paused_world":
                        ev["additional_s"] = schedule.billed
                writer.event(ev)
            if video is not None and i % frame_every == 0:
                frames = [env.render(camera, *frame_wh).copy() for camera in cameras]
                video.append_data(np.concatenate(frames, axis=1) if len(frames) > 1 else frames[0])
            if trace and trace_line is not None and (i + 1) % trace_every == 0:
                print(f"{trace_line(env, obs)} controller={state}", flush=True)
            if realtime:
                lag = t_wall0 + (i + 1) * control_dt - time.perf_counter()
                if lag > 0:
                    time.sleep(lag)
            if after_step is not None and after_step(env, obs):
                break
            if getattr(ctrl, "stop_requested", False):
                break
            if seconds is not None and terminated and getattr(env, "stop_on_terminated", False):
                break  # the task is done: session_end records the time reached
            if handle is not None and not handle.is_running():
                break  # viewer closed: end the session here; session_end records the time reached
        wall = time.perf_counter() - t_wall0
        finalize = getattr(env.process, "finalize", None)
        if finalize is not None:
            for ev in finalize():
                writer.event(ev)
        sim_s = float(env.process.time)
        if schedule:
            schedule.close()
            wall = time.perf_counter() - t_wall0
        lat_ms = 1000.0 * np.asarray(lat)
        end = {
            "type": "session_end",
            "t": sim_s,
            "sim_s": sim_s,
            "requested_s": seconds,
            "steps": steps,
            "wall_s": wall,
            "rtf": sim_s / wall if wall > 0 else None,
            "controller_latency_ms_mean": float(lat_ms.mean()),
            "controller_latency_ms_p95": float(np.percentile(lat_ms, 95)),
            "controller_state": None if state is None else str(state),
            "process_counts": env.process.counts,  # the env's own tally: a check on the event log
        }
        if schedule:
            end["timing"] = schedule.stats(sim_s)
        stats = controller_stats(ctrl)
        if stats is not None:
            end["controller_stats"] = stats
        writer.event(end)
    finally:
        if schedule and schedule.worker:
            schedule.worker.shutdown(wait=True)
        if handle is not None:
            handle.close()
            # MuJoCo 4.0.1 closes asynchronously. Wait for the render thread to
            # release its simulator before GLFW tears down the shared display.
            deadline = time.monotonic() + 2
            while handle._sim() is not None and time.monotonic() < deadline:
                time.sleep(0.01)
        if video is not None:
            video.close()
        env.close()
        if writer is not None:
            writer.flush()
    # the summary is derived from the event log on disk, exactly as `deploybench verify` does
    _, events, _ = read_run(writer.dir)
    return writer.close(summarize(events)), obs, bool(terminated and getattr(env, "stop_on_terminated", False))


def fmt(x: float | None, spec: str) -> str:
    """``format(x, spec)``, or ``-`` for a metric that is undefined (None)."""
    return "-" if x is None else format(x, spec)


def session_runner(task: TaskSpec, trace_line: Callable[[Any, dict], str]) -> Callable[..., Path]:
    """Bind a registered task's config, protocol and metrics without importing its simulator."""
    config_cls = _resolve(task.config)
    protocol = _resolve(task.protocol)
    summarize = _resolve(task.summarizer)
    env_module, _, factory = task.entry_point.partition(":")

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
            task_id=task.id,
            protocol=protocol,
            cfg=cfg,
            default_cfg=config_cls(),
            make_env=lambda: getattr(env_mod, factory)(robot=robot, task_cfg=cfg, backend=backend),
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
