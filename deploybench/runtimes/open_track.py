"""Provision private GPU workers without changing the evaluator environment."""

import hashlib
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from .environments import DEPENDENCIES
from .environments import SOURCES as UPSTREAM

ENVIRONMENTS = {"pi05": "lr", "groot": "lr", "lingbot": "ling", "g05": "g05"}
SOURCES = {key: UPSTREAM[key] for key in ("lingbot", "g05")}


def dependencies(key):
    project = {"lr": "lerobot", "ling": "lingbot", "g05": "galaxea"}[ENVIRONMENTS[key]]
    workers = DEPENDENCIES["workers"]
    return sorted(workers["common"] + workers[project])


def worker_spec(key):
    """Include the dependency pins in run identity, independent of machine paths."""
    pins = dependencies(key)
    requirements = "".join(f"{pin}\n" for pin in pins).encode()
    return {
        "requirements_sha256": hashlib.sha256(requirements).hexdigest(),
        "source": "@".join(SOURCES[key]) if key in SOURCES else None,
    }


def check_source(key, root):
    if key not in SOURCES:
        return
    repo, revision = SOURCES[key]
    source = root / repo.split("/")[-1]

    def git(*args):
        return subprocess.check_output(["git", "-C", source, *args], text=True).strip()

    if git("rev-parse", "HEAD") != revision or git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError(f"expected clean {repo} at {revision}")


def install(key, root):
    import fcntl

    root.mkdir(parents=True, exist_ok=True)
    with (root / f".{ENVIRONMENTS[key]}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _install(key, root)


def _install(key, root):
    name = ENVIRONMENTS[key]
    target = root / name
    env = {**os.environ, "GIT_LFS_SKIP_SMUDGE": "1"}

    def run(*args):
        subprocess.run(args, check=True, env=env)

    if key in SOURCES:
        repo, revision = SOURCES[key]
        source = root / repo.split("/")[-1]
        if not source.exists():
            with TemporaryDirectory(dir=root) as tmp:
                staging = Path(tmp) / "source"
                run("git", "init", "-q", staging)
                run("git", "-C", staging, "fetch", "--depth=1", f"https://github.com/{repo}.git", revision)
                run("git", "-C", staging, "checkout", "--detach", revision)
                staging.rename(source)
        check_source(key, root)
    if not target.exists():
        run("uv", "venv", "--python", "3.12", target)
    if not (target / "pyvenv.cfg").is_file():
        raise ValueError(f"expected dedicated virtual environment at {target}")
    run("uv", "pip", "install", "--python", target / "bin/python", "--no-deps", *dependencies(key))


def runtime_root():
    return Path(os.getenv("DEPLOYBENCH_YAM_ENV", "~/.cache/deploybench/yam")).expanduser().resolve()


def interpreter(key):
    folder = runtime_root() / ENVIRONMENTS[key] / "bin"
    return folder / "worker" if (folder / "worker").is_file() else folder / "python"
