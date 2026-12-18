"""MuJoCo Menagerie at a pinned commit, cached locally (data only: MJCF, meshes, textures, licenses).

Menagerie holds many robots and weighs gigabytes, so only the model folders a robot card uses are
fetched: a shallow, blob-filtered git fetch of ``MENAGERIE_COMMIT`` with a sparse checkout, once
per folder. Nothing from it is executed (symlinks and LFS filters are off). A folder is moved into
the cache only after its checkout completed, so an interrupted download is never used. Set
``DEPLOYBENCH_MENAGERIE`` to use an existing checkout instead (it must be at the pinned commit for
results to be comparable).
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path, PurePosixPath

from deploybench.core.paths import cache_dir
from deploybench.sim.interface import MENAGERIE_COMMIT

REPO_URL = "https://github.com/google-deepmind/mujoco_menagerie.git"


def _git(cwd: Path, *args: str) -> str:
    env = {**os.environ, "GIT_LFS_SKIP_SMUDGE": "1", "GIT_TERMINAL_PROMPT": "0"}
    cmd = ["git", "-c", "core.symlinks=false", *args]
    try:
        return subprocess.run(cmd, cwd=cwd, env=env, check=True, capture_output=True, text=True).stdout.strip()
    except FileNotFoundError as e:
        raise RuntimeError("git is required to download the robot models (or set DEPLOYBENCH_MENAGERIE)") from e
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"git {' '.join(args)} failed: {e.stderr.strip()}") from e


def _fetch_folder(folder: str, commit: str, dest: Path) -> None:
    print(f"downloading robot model '{folder}' from MuJoCo Menagerie (first use only)...", file=sys.stderr, flush=True)
    with tempfile.TemporaryDirectory(prefix=".fetch-", dir=dest.parent) as tmp:
        work = Path(tmp)
        _git(work, "init", "-q")
        _git(work, "remote", "add", "origin", REPO_URL)
        _git(work, "sparse-checkout", "set", "--cone", folder)
        _git(work, "fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", commit)
        _git(work, "checkout", "-q", "FETCH_HEAD")
        if _git(work, "rev-parse", "HEAD") != commit:
            raise RuntimeError(f"fetched a different commit than the pinned {commit}")
        if not (work / folder).is_dir():
            raise FileNotFoundError(f"{folder} not found in Menagerie @ {commit[:7]}")
        dest.mkdir(exist_ok=True)
        try:
            (work / folder).rename(dest / folder)
        except OSError:
            if not (dest / folder).is_dir():  # otherwise another process finished first
                raise


def model_path(relative: str, commit: str = MENAGERIE_COMMIT) -> Path:
    """Local path of a Menagerie file or folder; its top-level model folder is fetched on first use."""
    parts = PurePosixPath(relative).parts
    if not parts or parts[0] in ("..", "/"):
        raise ValueError(f"reference must be relative to Menagerie: {relative!r}")
    override = os.environ.get("DEPLOYBENCH_MENAGERIE")
    if override:
        root = Path(override)
    else:
        root = cache_dir("menagerie") / commit
        if not (root / parts[0]).is_dir():
            _fetch_folder(parts[0], commit, root)
    p = root / relative
    if not p.exists():
        raise FileNotFoundError(f"{relative} not found in Menagerie @ {commit[:7]}")
    return p
