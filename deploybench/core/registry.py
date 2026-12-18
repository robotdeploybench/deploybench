"""Registry of DeployBench tasks, addressed by versioned IDs (``Name-vN``).

A task ID names one frozen task definition: geometry, process parameters, initial-state
procedure and judging rules. Any change that can alter results gets a new version suffix; old
versions stay available so published numbers remain reproducible.

Entry points are strings (``"module:callable"``) and are imported only in :func:`make`, so the
registry itself has no simulator dependency.
"""

from __future__ import annotations

import importlib
import importlib.util
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from deploybench.sim.registry import BACKENDS

_ID_RE = re.compile(r"^[A-Z][A-Za-z0-9]*-v\d+$")


@dataclass(frozen=True)
class DemoSpec:
    """An expert and optional scenario configuration for a task's collection command."""

    name: str
    prompt: str
    expert: str
    configure: str | None = None  # callable(task_id) returning the scenario configuration
    event: str | None = None  # Indexed production tasks count loaded units at this event.
    robots: tuple[str, ...] = ()  # Optional expert-specific subset of the task mounts.


@dataclass(frozen=True)
class TaskSpec:
    """Static description of one task version."""

    id: str
    entry_point: str  # "package.module:callable" returning the environment
    description: str
    requires: tuple[str, ...] = ()  # importable top-level modules the entry point needs
    extra: str | None = None  # pip extra that provides them, e.g. "mujoco"
    status: str = "available"  # "available" | "in-development" (definition fixed, implementation pending)
    evidence: str | None = None  # module with the task's parameter/evidence table
    config: str | None = None  # "module:callable" returning the default config (fingerprinted)
    runner: str | None = None  # "module:callable" running a scripted-reference session
    summarizer: str | None = None  # "module:callable": event log -> summary (pure; used by verify)
    protocol: str | None = None  # "module:ATTR" frozen evaluation protocol (seeds, session length)
    asset_builder: str | None = None  # "module:callable(root)" writing the task assets
    aggregator: str | None = None  # "module:callable": session summaries -> pooled result (``deploybench aggregate``)
    viewer: str | None = None  # "module:ATTR" ViewSpec of the shared viewer (``sim.watch --task``)
    env_spec: str | None = None  # "module:ATTR" EnvSpec: observation, action, reward, termination (no simulator)
    assets: tuple[str, ...] = ()  # model-library directories the task uses (fingerprinted; empty = whole library)
    kwargs: dict[str, Any] = field(default_factory=dict)  # default keyword arguments
    backends: tuple[str, ...] = BACKENDS
    robots: tuple[str, ...] = ()  # Reference mount first. Generic factories can omit robot support.
    demos: tuple[DemoSpec, ...] = ()

    def check_robot(self, robot: str | None) -> None:
        if robot is not None and robot not in self.robots:
            raise ValueError(f"{self.id} does not support {robot!r}. Choose from {', '.join(self.robots)}.")

    @property
    def name(self) -> str:
        return self.id.rsplit("-v", 1)[0]

    @property
    def version(self) -> int:
        return int(self.id.rsplit("-v", 1)[1])


_REGISTRY: dict[str, TaskSpec] = {}
_BUILTINS_LOADED = False


def register(task: TaskSpec) -> TaskSpec:
    """Add a task version. IDs are unique and immutable."""
    if not _ID_RE.match(task.id):
        raise ValueError(f"task id {task.id!r} must look like 'Name-v0'")
    if task.id in _REGISTRY and _REGISTRY[task.id] != task:
        raise ValueError(f"task id {task.id!r} is already registered with a different definition")
    if len(set(task.robots)) != len(task.robots):
        raise ValueError(f"Duplicate robot in {task.id}")
    for demo in task.demos:
        if not re.fullmatch(r"[a-z][a-z0-9_-]*", demo.name):
            raise ValueError(f"Invalid demonstration name {demo.name!r}")
        if not task.robots or not set(demo.robots).issubset(task.robots):
            raise ValueError(f"Invalid robot selection for {demo.name} in {task.id}")
    _REGISTRY[task.id] = task
    return task


def _load_builtins() -> None:
    global _BUILTINS_LOADED
    if not _BUILTINS_LOADED:
        _BUILTINS_LOADED = True
        importlib.import_module("deploybench.tasks")


def registered_tasks() -> list[str]:
    _load_builtins()
    return sorted(_REGISTRY)


def spec(task_id: str) -> TaskSpec:
    _load_builtins()
    try:
        return _REGISTRY[task_id]
    except KeyError:
        known = ", ".join(sorted(_REGISTRY)) or "none"
        raise KeyError(f"unknown task {task_id!r}; registered: {known}") from None


def missing_requirements(task: TaskSpec) -> list[str]:
    return [m for m in task.requires if importlib.util.find_spec(m) is None]


def _resolve(entry_point: str) -> Callable[..., Any]:
    module, _, attr = entry_point.partition(":")
    return getattr(importlib.import_module(module), attr)


def ensure_available(task: TaskSpec | str, allow_development: bool = False) -> TaskSpec:
    """The one status gate. Published reference results need ``status == "available"``; tasks that are
    ``in-development`` (the environment works, the scripted reference is not reliable yet) are refused unless
    ``allow_development=True`` is passed explicitly. Used by :func:`make`, ``deploybench run`` (``--development``)
    and the Gymnasium adapter (``allow_development=``)."""
    task = spec(task) if isinstance(task, str) else task
    if task.status != "available" and not allow_development:
        raise NotImplementedError(
            f"{task.id} is {task.status}: not a published reference task. Pass allow_development=True "
            "(CLI: --development) to use it for development, tests or RL. These runs are development results."
        )
    return task


def make(task_id: str, *, allow_development: bool = False, **kwargs: Any) -> Any:
    """Create the environment for ``task_id``; keyword arguments override the task defaults.

    ``in-development`` tasks are refused unless ``allow_development=True`` (see :func:`ensure_available`)."""
    ensure_available(task_id, allow_development)
    return build(task_id, **kwargs)


def build(task_id: str, **kwargs: Any) -> Any:
    """The ungated primitive under :func:`make`: no ``status`` check (callers that must gate use :func:`make` or
    :func:`ensure_available`). The per-task ``run_session`` functions are likewise the low-level development
    runners: the status gate sits at the front doors (``make``, ``deploybench run``, the Gymnasium adapter)."""
    task = spec(task_id)
    task.check_robot(kwargs.get("robot", task.kwargs.get("robot")))
    backend = kwargs.get("backend", task.kwargs.get("backend"))
    if backend is not None and backend not in task.backends:
        raise NotImplementedError(f"{task.id} does not support {backend}. Choose from {', '.join(task.backends)}.")
    missing = missing_requirements(task)
    if missing:
        hint = f' (pip install "deploybench[{task.extra}]")' if task.extra else ""
        raise ImportError(f"{task_id} needs {', '.join(missing)}{hint}")
    return _resolve(task.entry_point)(**{**task.kwargs, **kwargs})
