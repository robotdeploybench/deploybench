import pytest

import deploybench
from deploybench.registry import TaskSpec, register, spec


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
    from deploybench.registry import ensure_available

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
