import pytest

from deploybench.evaluation import freeze


def test_freeze_detects_changes(tmp_path, monkeypatch):
    path = tmp_path / "freeze.json"
    state = {"git": {"commit": "example", "dirty": False}}
    monkeypatch.setattr(freeze, "software", lambda: state)
    assert freeze.main(["--write", str(path)]) == 0
    assert freeze.main(["--check", str(path)]) == 0
    with pytest.raises(FileExistsError):
        freeze.main(["--write", str(path)])
    state["git"]["commit"] = "other"
    with pytest.raises(SystemExit, match="differs"):
        freeze.main(["--check", str(path)])
    state["git"]["dirty"] = True
    with pytest.raises(ValueError, match="clean"):
        freeze.freeze()


def test_design_digest_is_private_and_partition_sensitive(tmp_path, monkeypatch):
    import json

    monkeypatch.setattr(freeze, "software", lambda: {"git": {"dirty": False}})
    design = tmp_path / "design.json"
    cfg = {"conditions": {"idle": {"task": "BoxPacking-v0"}}, "seeds": {"development": [0], "held_out": [912345678]}}
    design.write_text(json.dumps(cfg))
    before = freeze.freeze(design)
    assert "912345678" not in json.dumps(before)
    cfg["seeds"]["held_out"] = [912345679]
    design.write_text(json.dumps(cfg))
    assert freeze.freeze(design)["digest"] != before["digest"]
    cfg["seeds"]["held_out"] = [0]
    design.write_text(json.dumps(cfg))
    with pytest.raises(ValueError):
        freeze.freeze(design)
