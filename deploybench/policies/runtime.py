"""Provision isolated policy runtimes on first use."""

import os
import shutil
import subprocess
import sys
from hashlib import sha256

from deploybench.core.paths import cache_dir

SOURCES = {
    "lingbot": ("robbyant/lingbot-vla-v2", "be969b8fd117fb70550c5d4bf4bc328211b5b1b6"),
    "praxis": ("runwayml/praxis-1-oss", "2042edf6f5512294f9242636ee1ce235153b96f0"),
}
FLASH_ATTN = (
    "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/"
    "flash_attn-2.8.3%2Bcu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
)


def offline_requested(offline):
    return offline or os.getenv("HF_HUB_OFFLINE", "").upper() in {"1", "ON", "YES", "TRUE"}


def _install(name, uv, python, source):
    pip = (uv, "pip", "install", "--python", str(python))

    def install(*args, env=None):
        subprocess.run([*pip, *args], check=True, env=env)

    if name == "lingbot":
        install(
            "--index",
            "https://download.pytorch.org/whl/cu128",
            "torch==2.8.0",
            "torchvision==0.23.0",
            "torchaudio==2.8.0",
        )
        install("-r", str(source / "requirements.txt"), "deepdiff", "draccus", "gymnasium")
        # Use upstream's deployment pins without letting LeRobot replace Torch or NumPy.
        install("--no-deps", "lerobot==0.4.2", str(source), FLASH_ATTN)
        subprocess.run(
            [python, "-c", "import flash_attn; from deploy.lingbot_vla_v2_policy import LingbotVLAv2Server"],
            cwd=source,
            check=True,
        )
    else:
        install("--index", "https://download.pytorch.org/whl/cu130", "torch==2.13.0", "torchvision==0.28.0")
        install("packaging", "ninja", "setuptools", "wheel")
        install(
            "--no-build-isolation",
            "causal-conv1d==1.6.1",
            env={**os.environ, "CAUSAL_CONV1D_FORCE_BUILD": "TRUE", "MAX_JOBS": "4"},
        )
        install(f"{source}[kernels,nvfp4,thor]", "flash-attn-4[cu13]==4.0.0b36", "huggingface-hub>=1.3")
        install("--no-deps", "nvidia-cudnn-cu13==9.24.0.43")


def ensure_runtime(name, offline, *, source_override=None, install_python=True):
    import fcntl

    repo, revision = SOURCES[name]
    root = cache_dir("runtimes", name, revision).resolve()
    source = source_override or root / "source"
    # Keep runtimes for explicit upstream checkouts independent of the pinned default.
    if source_override:
        root = root / sha256(os.fsencode(source_override)).hexdigest()[:16]
    python = root / ".venv/bin/python"
    ready = root / ".ready"
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        needs_checkout = not source_override and not (source / ".git").is_dir()
        needs_python = install_python and not (ready.is_file() and os.access(python, os.X_OK))
        if not (needs_checkout or needs_python):
            return python, source
        if offline_requested(offline):
            raise RuntimeError(f"{name} runtime is missing at {root}. Run once online to prepare it.")
        uv = shutil.which("uv")
        if needs_python and not uv:
            raise RuntimeError(f"Install uv to prepare the {name} runtime, or supply an existing interpreter.")
        print(f"Preparing {name} runtime in {root}", file=sys.stderr, flush=True)
        try:
            if needs_checkout:
                staging = root / ".source-install"
                if staging.exists():
                    shutil.rmtree(staging)
                staging.mkdir()
                subprocess.run(["git", "init", "-q", staging], check=True)
                subprocess.run(
                    ["git", "-C", staging, "fetch", "--depth=1", f"https://github.com/{repo}.git", revision],
                    check=True,
                )
                subprocess.run(["git", "-C", staging, "checkout", "-q", "--detach", "FETCH_HEAD"], check=True)
                staging.rename(source)
            if needs_python:
                ready.unlink(missing_ok=True)
                subprocess.run([uv, "venv", "--clear", "--python", "3.12", python.parents[1]], check=True)
                _install(name, uv, python, source)
                ready.touch()
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"Could not prepare the {name} runtime in {root}. See the setup output above.") from exc
    return python, source
