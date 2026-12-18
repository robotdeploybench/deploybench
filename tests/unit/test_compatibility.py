import json

import pytest

from deploybench.cli import main
from deploybench.core.registry import build, registered_tasks, spec
from deploybench.embodiments import catalog
from deploybench.policies import POLICIES, PolicySpec


def test_builtin_mounts_and_policies_are_known():
    for task in registered_tasks():
        mounts = catalog.ids_for_task(task)
        assert mounts == spec(task).robots and mounts
        assert all(catalog.get(name).id == name for name in mounts)
    for policy in POLICIES.values():
        assert all(catalog.get(name).id == name for name in policy.robots)


def test_mount_selection_and_early_rejection():
    folding = spec("BoxFolding-v0")
    assert POLICIES["dream1"].select_robot(folding) == "aloha_bimanual"
    assert POLICIES["g05"].select_robot(folding) == "i2rt_yam_bimanual"
    with pytest.raises(ValueError, match="No compatible"):
        PolicySpec("example", robots=("aloha_bimanual",)).select_robot(spec("BoxPacking-v0"))
    with pytest.raises(ValueError, match="does not support"):
        build("BoxPacking-v0", robot="aloha_bimanual")


def test_sweep_selects_tasks_and_rejects_incompatible_policy(capsys):
    args = ["--task", "BoxFolding-v0", "--robot", "aloha_bimanual", "--dry-run"]
    assert main(["eval", "dream1", *args]) == 0
    (plan,) = json.loads(capsys.readouterr().out)
    assert plan["robot"] == "aloha_bimanual" and list(plan["prompts"]) == ["BoxFolding-v0"]
    with pytest.raises(SystemExit):
        main(["eval", "dream1", "pi05", *args])
    assert "Unsupported robot" in capsys.readouterr().err
