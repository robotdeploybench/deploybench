"""Provision isolated policy runtimes on first use."""

import os
import shutil
import subprocess
import sys
import tomllib
from hashlib import sha256
from pathlib import Path

from deploybench.core.paths import cache_dir

project = Path(__file__).resolve().parents[1] / "pyproject.toml"
if not project.is_file():
    project = project.parent.parent / "pyproject.toml"
DEPENDENCIES = tomllib.loads(project.read_text())["tool"]["deploybench"]
SOURCES = {
    key: url.removeprefix("https://github.com/").split(".git@")
    for key, url in DEPENDENCIES["upstream"].items()
    if ".git@" in url
}


def offline_requested(offline):
    return offline or os.getenv("HF_HUB_OFFLINE", "").upper() in {"1", "ON", "YES", "TRUE"}


def _install(name, uv, python, source):
    pip = (uv, "pip", "install", "--python", str(python))

    def install(*args, env=None):
        subprocess.run([*pip, *args], check=True, env=env)

    if name in {"pi05", "groot"}:
        env = {**os.environ, "UV_PROJECT_ENVIRONMENT": str(python.parents[1]), "GIT_LFS_SKIP_SMUDGE": "1"}
        if name == "pi05":
            subprocess.run(["git", "submodule", "update", "--init", "--recursive"], cwd=source, env=env, check=True)
        subprocess.run(
            [uv, "sync", "--locked", "--python", "3.11" if name == "pi05" else "3.12"], cwd=source, env=env, check=True
        )
    elif name == "lingbot":
        deps = DEPENDENCIES[name]
        install(*deps["torch"])
        install("-r", str(source / deps["requirements"]), *deps["extra"])
        install("--no-deps", *deps["isolated"], str(source))
        subprocess.run(
            [python, "-c", "import flash_attn; from deploy.lingbot_vla_v2_policy import LingbotVLAv2Server"],
            cwd=source,
            check=True,
        )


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
                if name not in {"pi05", "groot"}:
                    subprocess.run([uv, "venv", "--clear", "--python", "3.12", python.parents[1]], check=True)
                _install(name, uv, python, source)
                ready.touch()
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"Could not prepare the {name} runtime in {root}. See the setup output above.") from exc
    return python, source
