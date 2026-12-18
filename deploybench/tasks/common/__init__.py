"""Declare a task to the registry from its package, by convention.

A task package ``deploybench/tasks/<name>/`` that holds an ``__init__.py`` with ``SPEC = task_spec(...)`` is registered
automatically (``deploybench.tasks`` discovers it); nothing else has to change to add a task. The module paths of
the usual parts follow from the package name:

====================  =========================================
``entry_point``       ``<pkg>.env:make_env``
``config``            ``<pkg>.config:<config class>``
``evidence``          ``<pkg>.params`` (module with ``ROWS``)
``protocol``          ``<pkg>.config:PROTOCOL``
``runner``            ``<pkg>.session:run_session``
``summarizer``        ``<pkg>.metrics:summarize``
``aggregator``        ``<pkg>.metrics:aggregate_sessions``
``viewer``            ``<pkg>.view:VIEW``
``env_spec``          ``<pkg>.envspec:ENV_SPEC``
``asset_builder``     ``<pkg>.assets:<name>`` (a dotted path is taken as is; omit when the task has none)
====================  =========================================
"""

from __future__ import annotations

from deploybench.core.registry import BACKENDS, DemoSpec, TaskSpec


def task_spec(
    package: str,
    *,
    id: str,
    description: str,
    config: str,
    assets: tuple[str, ...],
    robots: tuple[str, ...],
    demos: tuple[DemoSpec, ...] = (),
    requires: tuple[str, ...] = ("mujoco", "mink"),
    asset_builder: str | None = None,
    status: str = "in-development",
    backends: tuple[str, ...] = BACKENDS,
) -> TaskSpec:
    """The :class:`~deploybench.core.registry.TaskSpec` of the task in ``package`` (a dotted package path).

    ``config`` is the default-config class name in ``<package>.config``; ``asset_builder`` is a function name in
    ``<package>.assets`` or a full ``module:callable``; ``assets`` are the model-library directories the task
    uses (fingerprinted)."""
    builder = asset_builder
    if builder is not None and ":" not in builder:
        builder = f"{package}.assets:{builder}"
    return TaskSpec(
        id=id,
        entry_point=f"{package}.env:make_env",
        description=description,
        requires=requires,
        extra="mujoco",
        status=status,
        backends=backends,
        evidence=f"{package}.params",
        config=f"{package}.config:{config}",
        runner=f"{package}.session:run_session",
        summarizer=f"{package}.metrics:summarize",
        protocol=f"{package}.config:PROTOCOL",
        asset_builder=builder,
        aggregator=f"{package}.metrics:aggregate_sessions",
        viewer=f"{package}.view:VIEW",
        env_spec=f"{package}.envspec:ENV_SPEC",
        assets=assets,
        robots=robots,
        demos=demos,
    )
