import pytest

import deploybench
from deploybench.core.registry import TaskSpec, register, spec


@pytest.fixture(autouse=True)
def isolated_registry(monkeypatch):
    from deploybench.core import registry

    registry.registered_tasks()
    monkeypatch.setattr(registry, "_REGISTRY", registry._REGISTRY.copy())


def test_builtin_task_is_registered():
    assert "ArtichokeLoading-v0" in deploybench.registered_tasks()
    s = spec("ArtichokeLoading-v0")
    assert s.name == "ArtichokeLoading" and s.version == 0
    assert s.extra == "mujoco" and s.evidence == "deploybench.tasks.artichoke.params"


def test_unknown_task_lists_known_ones():
    with pytest.raises(KeyError, match="ArtichokeLoading-v0"):
        spec("Nope-v0")


@pytest.mark.parametrize("bad", ["artichoke-v0", "Artichoke", "Artichoke-v", "Artichoke_v0"])
def test_ids_must_be_versioned(bad):
    with pytest.raises(ValueError):
        register(TaskSpec(id=bad, entry_point="x:y", description=""))


def test_ids_are_immutable():
    t = TaskSpec(id="UnitTestTask-v0", entry_point="math:sqrt", description="a")
    register(t)
    register(t)  # identical re-registration is allowed
    with pytest.raises(ValueError):
        register(TaskSpec(id="UnitTestTask-v0", entry_point="math:floor", description="b"))


def test_make_reports_missing_extra(monkeypatch):
    t = TaskSpec(
        id="NeedsMissing-v0",
        entry_point="math:sqrt",
        description="",
        requires=("no_such_module_xyz",),
        extra="something",
    )
    register(t)
    with pytest.raises(ImportError, match=r"deploybench\[something\]"):
        deploybench.make("NeedsMissing-v0")


def test_make_resolves_entry_point_lazily():
    register(TaskSpec(id="Dict-v0", entry_point="builtins:dict", description="", kwargs={"a": 1}))
    assert deploybench.make("Dict-v0", b=2) == {"a": 1, "b": 2}  # task defaults merged with overrides


def test_in_development_task_explains_itself():
    with pytest.raises(NotImplementedError, match="in-development"):
        deploybench.make("ArtichokeLoading-v0")


def test_allow_development_is_the_one_explicit_opt_in():
    from deploybench.core.registry import ensure_available

    with pytest.raises(NotImplementedError, match="allow_development"):
        ensure_available("BoxPacking-v0")
    assert ensure_available("BoxPacking-v0", allow_development=True).id == "BoxPacking-v0"
    register(TaskSpec(id="Published-v0", entry_point="builtins:dict", description="", status="available"))
    assert ensure_available("Published-v0").status == "available"
    assert deploybench.make("Published-v0") == {}
    register(TaskSpec(id="DevOnly-v0", entry_point="builtins:dict", description="", status="in-development"))
    with pytest.raises(NotImplementedError, match="allow_development"):
        deploybench.make("DevOnly-v0")
    assert deploybench.make("DevOnly-v0", allow_development=True, a=1) == {"a": 1}


def test_extra_task_package_preserves_builtin_fingerprints(tmp_path, monkeypatch):
    import deploybench.tasks as tasks
    from deploybench.core.fingerprint import fingerprint, recorded_fingerprints

    expected = recorded_fingerprints()
    package = tmp_path / "sample"
    package.mkdir()
    (package / "__init__.py").write_text(
        "from deploybench import TaskSpec\n"
        "SPEC = TaskSpec(id='Sample-v0', entry_point='builtins:dict', "
        "description='test', backends=('mujoco',))\n"
    )
    monkeypatch.setattr(tasks, "__path__", [*tasks.__path__, str(tmp_path)])
    tasks._discover()
    assert deploybench.make("Sample-v0") == {}
    with pytest.raises(NotImplementedError, match="does not support steel"):
        deploybench.make("Sample-v0", backend="steel")
    assert {name: fingerprint(name) for name in expected} == expected


def test_solver_imports_are_lazy_and_report_the_required_extra(monkeypatch):
    from deploybench.sim import registry

    def missing(name):
        raise ImportError(name)

    monkeypatch.setattr(registry, "import_module", missing)
    for name, solver in registry.SOLVERS.items():
        with pytest.raises(ImportError, match=f"uv sync --extra {solver.extra}"):
            registry.make_backend(name, None)


def test_saved_policy_reference_still_resolves():
    from deploybench.policies.interface import Stay, load_policy

    assert isinstance(load_policy("deploybench.policy:Stay").client, Stay)
