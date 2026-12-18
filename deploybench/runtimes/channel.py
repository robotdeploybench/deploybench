"""Isolate local GPU policies with incompatible Python dependencies."""

import os
import subprocess
from contextlib import contextmanager
from multiprocessing import Pipe
from pathlib import Path


def worker_script(name: str) -> Path:
    """Resolve a bundled script without importing its model dependencies."""
    script = Path(__file__).parent / "workers" / f"{name}.py"
    if not name.isidentifier() or name.startswith("_") or not script.is_file():
        raise ValueError(f"Unknown worker {name!r}")
    return script


@contextmanager
def worker_channel(python, device, script, *args, name, flag, extra_env=None):
    # Keep CUDA selection local to the worker, including on hosts with PRIME.
    index = int(device.removeprefix("cuda:"))
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and (not visible or index >= len(visible.split(","))):
        raise RuntimeError(f"{device} is unavailable under CUDA_VISIBLE_DEVICES")
    gpu = visible.split(",")[index] if visible is not None else str(index)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu, **(extra_env or {})}
    channel, child = Pipe()
    with child, channel:
        command = [python, script, str(child.fileno()), *args]
        try:
            process = subprocess.Popen(command, pass_fds=(child.fileno(),), env=env)
        except OSError as exc:
            raise RuntimeError(f"Cannot launch {python}. Set {flag} to the {name} Python executable.") from exc
        child.close()
        try:
            yield channel
        except (EOFError, BrokenPipeError, ConnectionResetError) as exc:
            raise RuntimeError(f"{name} worker exited. Check the worker output above.") from exc
        finally:
            channel.close()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
