"""View a task in MuJoCo with a scoreboard and optional camera insets.

    python -m deploybench.sim.watch --task BoxPacking-v0           # via the task registry (see watch.py)
    python -m deploybench.sim.viewer BoxPacking-v0 --seed 3 --seconds 60

The task's ViewSpec defines the controller, camera views and scoreboard.
Interactive previews use the selected mount's camera views when available
and can run without insets. They end when you close the window. Headless
runs and fallback sessions for unsupported views write under ``runs/watch``.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import os
import time
from pathlib import Path

from deploybench.sim import BACKENDS
from deploybench.tasks.common.assets.appearance import LIGHTS, PALETTES, Appearance

os.environ.setdefault("MUJOCO_GL", "egl")  # offscreen camera images; must precede the mujoco import

ASPECT = 16 / 9  # one size for all insets: the wrist cameras' own aspect
RENDER = (480, 270)
GAP = 4  # px between insets
KEY_RESET = ord("R")  # GLFW key code of R
INSET_EVERY = 2  # control steps between camera updates (10 Hz at 20 Hz control)


def _insets(env, viewport, view) -> list:
    """(rectangle, image) per camera: equal tiles in a row along the top of the window."""
    import mujoco
    import numpy as np
    from PIL import Image, ImageDraw

    n = len(view.cameras)
    width = (viewport.width - GAP * (n + 1)) // n
    height = int(width / ASPECT)
    if width < 16 or height > viewport.height // 2:
        return []
    out = []
    for k, (name, label) in enumerate(view.cameras):
        box = view.zoom.get(name)
        if box is None:
            image = Image.fromarray(env.render(name, *RENDER))
        else:  # draw at twice the size, then crop, so the zoomed view stays sharp
            full = Image.fromarray(env.render(name, 2 * RENDER[0], 2 * RENDER[1]))
            image = full.crop(tuple(round(f * full.size[j % 2]) for j, f in enumerate(box)))
        image = image.resize((width, height))
        draw = ImageDraw.Draw(image)
        draw.rectangle([0, 0, 8 + 6 * len(label), 15], fill=(0, 0, 0))
        draw.text((4, 2), label, fill=(255, 255, 0))
        left = viewport.left + GAP + k * (width + GAP)
        bottom = viewport.bottom + viewport.height - height - GAP
        out.append((mujoco.MjrRect(left, bottom, width, height), np.asarray(image)))
    return out


def _take_reset(pressed: list[int]) -> bool:
    """True if R was pressed since the last call; forgets every key seen so far."""
    hit = KEY_RESET in pressed
    pressed.clear()
    return hit


def _level(task_id: str, args: argparse.Namespace) -> dict:
    """``task_cfg`` of the level asked for with ``--level``; empty without one, so the task keeps its default."""
    if args.level is None:
        return {}
    from deploybench.tasks.common.runner import level_config

    try:
        return {"task_cfg": level_config(task_id, args.level)}
    except ValueError as error:
        raise SystemExit(str(error)) from error


def _run_session_view(task_id: str, args: argparse.Namespace, controller: str) -> int:
    """No insets: a normal session with MuJoCo's passive viewer (or headless), recorded under runs/watch."""
    from deploybench.core.registry import spec
    from deploybench.core.results import read_run

    session = importlib.import_module(spec(task_id).runner.partition(":")[0])
    out = Path("runs/watch") / f"{time.strftime('%Y%m%d-%H%M%S')}_{spec(task_id).name.lower()}_seed{args.seed}"
    run_dir = session.run_session(
        out,
        **_level(task_id, args),
        seconds=args.seconds,
        seed=args.seed,
        robot=args.robot,
        backend=getattr(args, "backend", "mujoco"),
        controller=controller,
        viewer=not args.headless,
        realtime=not args.headless,
        trace=True,
    )
    print(session.summary_line(read_run(run_dir)[2]))
    print(f"run directory: {run_dir}")
    return 0


def watch(task_id: str, args: argparse.Namespace) -> int:
    """Show ``task_id`` as ``args`` ask (``seconds``, ``seed``, ``controller``, ``robot``, ``headless``)."""
    from deploybench.cli import check_robot_choice
    from deploybench.core.registry import _resolve, spec

    task = spec(task_id)
    check_robot_choice(task.id, args.robot)
    backend = getattr(args, "backend", "mujoco")
    if backend not in task.backends:
        raise SystemExit(f"{task.id} does not support {backend}. Choose from {', '.join(task.backends)}.")
    if not task.viewer:
        raise SystemExit(f"{task_id} declares no viewer (TaskSpec.viewer)")
    view = _resolve(task.viewer) if isinstance(task.viewer, str) else task.viewer
    env_module = importlib.import_module(view.env_module)
    reference = getattr(env_module, "REFERENCE_ROBOT", None)
    controller = args.controller
    if controller is None:
        controller = view.level_experts.get(args.level, view.expert)
    own = view.robot_cameras.get(args.robot) if args.robot else None
    if own:
        view = dataclasses.replace(view, cameras=own)
    # a view without cameras gets the same window, without insets (so R resets every task)
    window = not args.headless and (not view.reference_robot_only or own or args.robot in (None, reference))
    appearance = Appearance(
        style=getattr(args, "style", "original"),
        lighting=getattr(args, "lighting", "neutral"),
        seed=getattr(args, "appearance_seed", 0),
        jitter_cameras=getattr(args, "jitter_cameras", False),
        tint_objects=getattr(args, "tint_objects", False),
    )
    custom = appearance != Appearance()
    if custom:
        if task_id not in ("BoxFolding-v0", "ScrewSorting-v0", "CamshaftTending-v0", "BoxPacking-v0"):
            raise SystemExit(f"{task_id} has no appearance variants")
        if args.headless:
            raise SystemExit(
                "Appearance options are for the interactive viewer. Use make(appearance=...) for offscreen rendering."
            )
        # Alternative mounts can use the main camera without reference-only insets.
        if not window:
            view = dataclasses.replace(view, cameras=())
            window = True
    if not window:
        return _run_session_view(task_id, args, controller)

    import mujoco
    import mujoco.viewer

    from deploybench.tasks.common.runner import make_controller

    kwargs = _level(task_id, args) | ({"robot": args.robot} if args.robot else {})
    if custom:
        kwargs["appearance"] = appearance
    env = env_module.make_env(backend=getattr(args, "backend", "mujoco"), **kwargs)
    ctrl = make_controller(controller)
    obs, _ = env.reset(args.seed)
    ctrl.reset(env, obs)
    tally = dict.fromkeys(view.tally, 0)
    pressed: list[int] = []  # key codes from the viewer thread; R restarts the session from reset(seed)
    with mujoco.viewer.launch_passive(
        env.sim.model, env.sim.data, show_left_ui=False, show_right_ui=False, key_callback=pressed.append
    ) as handle:
        with handle.lock():
            handle.cam.lookat[:] = view.lookat
            handle.cam.distance, handle.cam.azimuth, handle.cam.elevation = view.distance, view.azimuth, view.elevation
        print("press R in the window to reset the task", flush=True)
        start = time.perf_counter()
        steps = round(args.seconds / env_module.CONTROL_DT)
        step = -1
        while step + 1 < steps:
            step += 1
            if not handle.is_running():
                break
            if _take_reset(pressed):
                with handle.lock():
                    obs, _ = env.reset(args.seed)
                    ctrl.reset(env, obs)
                tally = dict.fromkeys(view.tally, 0)
                start, step = time.perf_counter(), 0
                print("reset", flush=True)
            action = ctrl.act(obs)
            with handle.lock():
                obs, _, terminated, _, info = env.step(action)
            for event in info["events"]:
                line = view.on_event(event, tally)
                if line:
                    print(line, flush=True)
            handle.set_texts(
                (
                    mujoco.mjtFontScale.mjFONTSCALE_150,
                    mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                    "\n".join(("time", *tally)),
                    "\n".join((f"{obs['time']:.0f} s", *(str(v) for v in tally.values()))),
                )
            )
            viewport = handle.viewport
            if view.cameras and viewport is not None and step % INSET_EVERY == 0:
                handle.set_images(_insets(env, viewport, view))
            handle.sync()
            lag = start + (step + 1) * env_module.CONTROL_DT - time.perf_counter()
            if lag > 0:
                time.sleep(lag)
            if terminated and getattr(env, "stop_on_terminated", False):
                print(f"task complete at {obs['time']:.1f} s (R to reset, close the window to exit)", flush=True)
                while handle.is_running() and KEY_RESET not in pressed:
                    handle.sync()
                    time.sleep(0.05)
                if not handle.is_running():
                    break
    time.sleep(1.0)  # let the viewer thread finish closing its window before Python tears GLFW down
    env.close()
    print("  ".join(f"{k} {v}" for k, v in tally.items()))
    return 0


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--backend", choices=BACKENDS, default="mujoco", help="physics solver")
    parser.add_argument("--seconds", type=float, default=120.0, help="simulated time")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--level", default=None, help="a level of the task's protocol, e.g. L1 (default: the task's)")
    parser.add_argument(
        "--controller",
        help="hold, random, expert_video (BoxFolding with ALOHA only) or module:factory. "
        "Omit to use the task's scripted expert.",
    )
    parser.add_argument("--style", choices=PALETTES, default="original")
    parser.add_argument("--lighting", choices=LIGHTS, default="neutral")
    parser.add_argument("--appearance-seed", type=int, default=0)
    parser.add_argument("--jitter-cameras", action="store_true")
    parser.add_argument("--tint-objects", action="store_true")
    parser.add_argument("--robot", help="compatible robot card id (use --controller hold for a static view)")
    parser.add_argument("--headless", action="store_true", help="no window: record a run as fast as the CPU allows")


def main(argv: list[str] | None = None) -> int:
    from deploybench.core.registry import registered_tasks

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("task_id", choices=registered_tasks())
    add_arguments(parser)
    args = parser.parse_args(argv)
    return watch(args.task_id, args)


if __name__ == "__main__":
    raise SystemExit(main())
