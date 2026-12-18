"""Run a learned policy development session in simulation."""

import os
import signal
import subprocess
import sys
from argparse import Namespace
from contextlib import ExitStack
from pathlib import Path
from tempfile import mkdtemp

from deploybench.core.observations import ALOHA_CAMERAS, YAM_CAMERAS
from deploybench.core.registry import _resolve, spec
from deploybench.embodiments.catalog import ALOHA_BIMANUAL


def configure_graphics(nvidia):
    """Probe PRIME in isolation so a broken GL driver cannot poison the viewer context."""
    if nvidia is False or not sys.platform.startswith("linux"):
        return
    prime = {"__NV_PRIME_RENDER_OFFLOAD": "1", "__GLX_VENDOR_LIBRARY_NAME": "nvidia"}
    probe = """
import mujoco
from OpenGL import GL

context = mujoco.GLContext(16, 16)
context.make_current()
print(GL.glGetString(GL.GL_RENDERER).decode())
context.free()
"""
    try:
        result = subprocess.run(
            [sys.executable, "-c", probe],
            env={**os.environ, **prime},
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
    except (subprocess.SubprocessError, OSError):
        print("NVIDIA OpenGL unavailable. Using the system renderer.")
        return
    if "NVIDIA" in result.stdout.upper():
        os.environ.update(prime)
        print(f"OpenGL: {result.stdout.strip()}")
    else:
        print("Using the system OpenGL renderer.")


def run_session(args, create_controller):
    """Own viewer resources and stop handling for a single simulated session."""
    configure_graphics(args.nvidia)
    run = _resolve(spec(args.task).runner)
    with ExitStack() as stack:
        preview = None
        if args.camera_preview:
            from deploybench.policies.camera_preview import CameraPreview

            preview = CameraPreview(height={"groot": 240, "praxis": 200}.get(args.cmd, 176))
            stack.callback(preview.close)
        controller = create_controller(args, stack, preview)

        def stop(signum, frame):
            controller.stop_requested = True

        previous = signal.signal(signal.SIGINT, stop)
        stack.callback(signal.signal, signal.SIGINT, previous)
        directory = run(
            args.out,
            seconds=args.seconds,
            seed=args.seed,
            robot=args.robot,
            backend=args.backend,
            controller=controller,
            viewer=args.viewer,
            realtime=args.viewer or bool(getattr(args, "live_robot_id", None)),
            video_camera=args.video_camera,
        )
        print(directory, controller.stats, flush=True)
        return controller.stop_requested


def _episodes(args):
    """Create a fresh simulator and unique output directory for each recorded episode."""
    for index in range(args.episodes):
        episode = Namespace(**vars(args))
        episode.seed += index
        if args.save_video or args.episodes > 1:
            args.out.mkdir(parents=True, exist_ok=True)
            prefix = f"{args.task}-seed-{episode.seed}-"
            episode.out = Path(mkdtemp(prefix=prefix, dir=args.out))
        yield episode


def run_episodes(args, create_controller):
    """Keep one model alive while the episode plan selects tasks, seeds and directories."""
    cameras = ALOHA_CAMERAS if args.robot == ALOHA_BIMANUAL.id else YAM_CAMERAS
    plan = getattr(args, "episode_plan", _episodes)
    for episode in plan(args):
        if args.save_video:
            episode.video_camera = tuple(cameras.values()) if args.save_video == "all" else cameras["overhead"]
        if run_session(episode, create_controller):
            if plan is not _episodes:
                raise KeyboardInterrupt
            break
