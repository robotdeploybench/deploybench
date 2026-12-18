"""Filesystem locations used by DeployBench.

Default models ship read-only in ``deploybench/tasks/*/assets/data``. Non-default generated variants
and downloaded third-party models are written to a cache directory, never into the installed
package: ``$DEPLOYBENCH_CACHE`` if set, else ``$XDG_CACHE_HOME/deploybench``, else
``~/.cache/deploybench``.
"""

from __future__ import annotations

import os
from pathlib import Path


def cache_dir(*parts: str) -> Path:
    root = os.environ.get("DEPLOYBENCH_CACHE")
    if root:
        base = Path(root)
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "deploybench"
    path = base.joinpath(*parts)
    path.mkdir(parents=True, exist_ok=True)
    return path
