import json

import pytest

from deploybench.evaluation.experiments import run

pytestmark = pytest.mark.mujoco


def test_resume_reuses_only_verified_sessions(tmp_path):
    cfg = {
        "conditions": {"hold": {"task": "BoxPacking-v0", "seconds": 0.1}},
        "seeds": {"development": [0, 1]},
        "workers": 2,
    }
    assert run(cfg, "development", tmp_path)
    results = json.loads((tmp_path / "index.json").read_text())
    assert len(results) == 2
    with pytest.raises(ValueError, match="resume"):
        run(cfg, "development", tmp_path)
    assert run(cfg, "development", tmp_path, resume=True)
    assert results == json.loads((tmp_path / "index.json").read_text())
    with pytest.raises(ValueError, match="resume"):
        run({**cfg, "workers": 1}, "development", tmp_path, resume=True)
    f = next(tmp_path.glob("*/*/*/summary.json"))
    f.write_text(f.read_text() + " ")
    with pytest.raises(ValueError, match="modified"):
        run(cfg, "development", tmp_path, resume=True)
