"""Verify all probe evidence against one current design digest."""

import json
from unittest.mock import Mock

import pytest

from deploybench.core.fingerprint import digest
from deploybench.evaluation import batch


def test_controls_hash_each_plan_once_and_recheck_evidence(tmp_path, monkeypatch):
    task = "BoxFolding-v0"
    plan = dict(tasks={task: {"seconds": 180}}, robot="yam", seeds=[8, 9], profile="calibration")
    root = tmp_path / "controls"
    root.mkdir()
    expected = {}
    for seed in plan["seeds"]:
        for probe in ("idle", "random", "thrash", "collide"):
            result = dict(task=task, robot="yam", seed=seed, probe=probe, seconds=60, bad=False, held_fires=0, fires=0)
            file = root / f"{task}-{seed}-{probe}.json"
            expected[file.name] = digest(result)
            file.write_text(json.dumps(dict(design=digest(plan), checksum=expected[file.name], result=result)))

    hashed = Mock(wraps=digest)
    monkeypatch.setattr(batch, "digest", hashed)
    assert batch.controls(plan, tmp_path, verify_only=True) == expected
    assert sum(args[0] is plan for args, _ in hashed.call_args_list) == 1

    with pytest.raises(ValueError, match="review control evidence"):
        batch.controls({**plan, "profile": "preview"}, tmp_path, verify_only=True)
    evidence = json.loads(file.read_text())
    evidence["result"]["unverified"] = True
    file.write_text(json.dumps(evidence))
    with pytest.raises(ValueError, match="review control evidence"):
        batch.controls(plan, tmp_path, verify_only=True)


def test_steel_plan_binds_controls_to_solver(tmp_path):
    from deploybench.evaluation.design import design

    task = "BoxFolding-v0"
    settings = dict(profile="preview", preview_task=task, preview_seed=0, backend="steel")
    plan = design(["dream-1"], settings)
    assert plan["tasks"][task]["backend"] == "steel"
    assert {"newton", "warp-lang"} <= plan["packages"].keys()
    assert "-steel" in plan["group"]
    with pytest.raises(ValueError, match="backend"):
        design(["dream-1"], dict(settings, backend="unknown"))

    folder = tmp_path / "controls"
    folder.mkdir()
    for probe in ("idle", "random", "thrash", "collide"):
        result = dict(task=task, robot=plan["robot"], probe=probe, seed=0, seconds=60, bad=False, held_fires=0, fires=0)
        path = folder / f"{task}-0-{probe}.json"
        path.write_text(json.dumps(dict(design=digest(plan), result=result, checksum=digest(result))))
    with pytest.raises(ValueError, match="review control evidence"):
        batch.controls(plan, tmp_path, verify_only=True)
