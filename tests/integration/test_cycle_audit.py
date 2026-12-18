import json

import pytest

from deploybench.evaluation.audit_cycle import main

pytestmark = pytest.mark.mujoco


@pytest.mark.parametrize(
    "task", ["BoxPacking-v0", "ArtichokeLoading-v0", "BoxFolding-v0", "ScrewSorting-v0", "CamshaftTending-v0"]
)
def test_substeps_and_action_replay(tmp_path, task):
    out = tmp_path / "cycle"
    assert main([task, "--hold", "--seconds", "0.2", "--out", str(out)]) == 0
    data = json.loads((out / "stats.json").read_text())
    assert data["steps"] * data["dt"] == pytest.approx(0.2)
    assert data["replay"]["identical"] and data["replay"]["steps"] == [4, 4]
    assert data["joint_margin_fraction"]
