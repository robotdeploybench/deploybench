"""Built-in DeployBench tasks.

Each task is a package here (``deploybench/tasks/<name>/``) holding its definition (configuration, evidence card,
frozen protocol, metrics; all simulator-free), its scene geometry and its simulator implementation. A task declares
itself in ``<name>/spec.py`` (``SPEC = task_spec(...)``, see :mod:`deploybench.tasks._spec`); the packages are
discovered here, so adding a task never edits a shared file. Importing this module stays lightweight: the specs
only hold strings.
"""

from __future__ import annotations

import importlib
import importlib.util
import pkgutil

from deploybench.registry import register


def _discover() -> None:
    for module in pkgutil.iter_modules(__path__):
        if module.ispkg and not module.name.startswith("_"):
            name = f"{__name__}.{module.name}.spec"
            if importlib.util.find_spec(name) is not None:
                register(importlib.import_module(name).SPEC)


_discover()
