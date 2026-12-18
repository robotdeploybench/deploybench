"""EnvSpec: simulator-free, consistent with the code, shown in each task README."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from deploybench.core.registry import _resolve, registered_tasks, spec
from deploybench.tasks.common.envspec import ROBOT_FIELDS, Field, RewardSpec

TASKS = Path(__file__).resolve().parents[2] / "deploybench" / "tasks"


def test_shape_expressions_resolve_and_reject_code():
    assert Field("a", "(n_arms, 3)", "float", "m", "").resolve({"n_arms": 2}) == (2, 3)
    assert Field("a", "()", "float", "m", "").resolve({}) == ()
    assert Field("a", "(n,)", "int", "", "").resolve({"n": 7}) == (7,)
    assert Field("a", "(2 * n,)", "int", "", "").resolve({"n": 3}) == (6,)
    with pytest.raises(ValueError):
        Field("a", "(__import__('os'),)", "int", "", "").resolve({})
    with pytest.raises(KeyError):
        Field("a", "(missing,)", "int", "", "").resolve({})


def test_reward_counts_plain_and_qualified_events():
    r = RewardSpec("x", plus=("packed", "hole:loaded"), minus=("unpacked",))
    events = [
        {"type": "packed"}, {"type": "packed"}, {"type": "unpacked"},
        {"type": "hole", "result": "loaded"}, {"type": "hole", "result": "missed"}, {"type": "other"},
    ]  # fmt: skip
    assert r.of(events) == 2.0


@pytest.mark.parametrize("task_id", registered_tasks())
def test_every_task_declares_a_complete_spec(task_id):
    env_spec = _resolve(spec(task_id).env_spec)
    assert env_spec.task_id == task_id
    names = [f.name for f in env_spec.observation]
    assert len(names) == len(set(names))
    assert [f.name for f in ROBOT_FIELDS] == names[: len(ROBOT_FIELDS)]  # the common proprioception comes first
    assert any(f.privileged for f in env_spec.observation)
    assert env_spec.reward.plus
    assert env_spec.markdown().count("\n") > len(names)
    # every symbol a shape uses is declared
    used = {s for f in env_spec.observation for s in re.findall(r"[A-Za-z_]+", f.shape)}
    assert used <= {"n_arms", "n_joints", *env_spec.symbols}


@pytest.mark.parametrize("task_id", registered_tasks())
def test_the_task_page_shows_the_spec(task_id):
    """The page embeds exactly what the code declares (regenerate with ``python -m deploybench.tasks.common.envspec``)."""
    package = spec(task_id).entry_point.split(".env:")[0].split(".")[-1]
    page = (TASKS / package / "README.md").read_text()
    assert _resolve(spec(task_id).env_spec).markdown() in page
