"""Built-in DeployBench tasks.

Each task is a package here (``deploybench/tasks/<name>/``) holding its definition (configuration, evidence card,
frozen protocol, metrics; all simulator-free), its scene geometry and its simulator implementation. A task declares
itself in ``<name>/__init__.py`` (``SPEC = task_spec(...)``, see :mod:`deploybench.tasks.common`); the packages are
discovered here, so adding a task never edits a shared file. Importing this module stays lightweight: the specs
only hold strings.
"""

from __future__ import annotations

import importlib
import pkgutil

from deploybench.core.registry import register


def _discover() -> None:
    for module in pkgutil.iter_modules(__path__):
        if module.ispkg and not module.name.startswith("_"):
            package = importlib.import_module(f"{__name__}.{module.name}")
            if hasattr(package, "SPEC"):
                register(package.SPEC)
                if hasattr(package, "FINGERPRINT"):
                    _fingerprints[package.SPEC.id] = package.FINGERPRINT


_fingerprints: dict[str, str] = {}
_discover()
