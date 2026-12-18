"""Provision private GPU workers without changing the evaluator environment."""

import hashlib
import os
import subprocess
from pathlib import Path

ENVIRONMENTS = {"pi05": "lr", "groot": "lr", "lingbot": "ling", "g05": "g05"}
SOURCES = {
    "lingbot": ("robbyant/lingbot-vla-v2", "be969b8fd117fb70550c5d4bf4bc328211b5b1b6"),
    "g05": ("OpenGalaxea/GalaxeaVLA", "89f2322b4ad016e192437adc1a2c253b05bab246"),
}


def lock_file(key):
    return Path(__file__).with_name("yam_env") / f"{ENVIRONMENTS[key]}.txt"


def worker_spec(key):
    """Include the dependency pins in run identity, independent of machine paths."""
    return {
        "requirements_sha256": hashlib.sha256(lock_file(key).read_bytes()).hexdigest(),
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
    root.mkdir(parents=True, exist_ok=True)
    name = ENVIRONMENTS[key]
    target = root / name
    env = {**os.environ, "GIT_LFS_SKIP_SMUDGE": "1"}

    def run(*args):
        subprocess.run(args, check=True, env=env)

    if key in SOURCES:
        repo, revision = SOURCES[key]
        source = root / repo.split("/")[-1]
        if not source.exists():
            run("git", "init", "-q", source)
            run("git", "-C", source, "fetch", "--depth=1", f"https://github.com/{repo}.git", revision)
            run("git", "-C", source, "checkout", "--detach", revision)
        check_source(key, root)
    if not target.exists():
        run("uv", "venv", "--python", "3.12", target)
    if not (target / "pyvenv.cfg").is_file():
        raise ValueError(f"expected dedicated virtual environment at {target}")
    run("uv", "pip", "install", "--python", target / "bin/python", "--no-deps", "-r", lock_file(key))
