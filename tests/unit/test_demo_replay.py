import json

import numpy as np
import pytest

from deploybench.core.registry import _resolve, registered_tasks, spec
from deploybench.core.results import ControllerCard, Protocol, RunManifest, RunWriter
from deploybench.tasks.common.demos import ReplayController, compare_runs, manifest_config
from deploybench.tasks.common.runner import level_config


def _run(path, *, events=(), actions=None, held=None, **arrays):
    """A minimal demo run directory: manifest, event log and demo.npz."""
    manifest = RunManifest(
        task_id="ArtichokeLoading-v0",
        task_fingerprint="0" * 8,
        controller=ControllerCard(name="expert", kind="scripted"),
        protocol=Protocol(seconds=1.0, seed=3),
        config={},
    )
    writer = RunWriter(path, manifest)
    for event in events:
        writer.event(event)
    writer.close({})
    actions = np.arange(12, dtype=np.float64).reshape(4, 3) / 7 if actions is None else actions
    if held is not None:
        arrays["action_held"] = np.asarray(held)
    np.savez_compressed(path / "demo.npz", action=actions, **arrays)
    return path


def test_replay_feeds_back_the_recorded_actions_and_holds(tmp_path):
    source = _run(tmp_path / "a", held=[False, True, False, False], **{"expert/phase": np.array(["a", "b", "c", "d"])})
    ctrl = ReplayController(source)
    ctrl.reset(None, {})
    first = ctrl.act({})
    assert first.dtype == np.float64 and np.array_equal(first, np.arange(3) / 7)
    assert ctrl.act({}) is None  # the controller returned None there: the env must get None again
    assert ctrl.annotate() == {"phase": "b"}
    ctrl.act({}), ctrl.act({})
    assert ctrl.act({}) is None and ctrl.stats() == {"replayed_steps": 4, "overrun_steps": 1}
    assert ctrl.exact and ctrl.card.kind == "replay"
    assert ctrl.card.config["source_controller"]["name"] == "expert"


def test_a_demo_with_rounded_actions_is_not_an_exact_source(tmp_path):
    source = _run(tmp_path / "a", actions=np.ones((2, 3), dtype=np.float32))
    ctrl = ReplayController(source)
    assert not ctrl.exact and not ctrl.held.any()


def test_compare_ignores_wall_clock_and_controller_state_only(tmp_path):
    end = {"type": "session_end", "t": 1.0, "steps": 4, "wall_s": 2.0, "controller_state": "place"}
    judged = {"type": "hole", "t": 0.5, "loaded": True}
    obs = np.linspace(0.0, 1.0, 8).reshape(4, 2)
    a = _run(tmp_path / "a", events=[{"type": "controller", "t": 0.0, "state": "pick"}, judged, end], x=obs)
    b = _run(tmp_path / "b", events=[judged, {**end, "wall_s": 9.0, "controller_state": "replay"}], x=obs)
    report = compare_runs(a, b)
    assert report["identical"] and report["events"] == [2, 2] and report["steps"] == [4, 4]

    moved = obs.copy()
    moved[2, 1] += 1e-9
    c = _run(tmp_path / "c", events=[{**judged, "loaded": False}, end], x=moved)
    report = compare_runs(a, c)
    assert not report["identical"] and not report["events_equal"]
    assert report["first_different_event"] == 0 and report["first_different_step"] == 2
    assert report["max_abs_diff"] == {"x": pytest.approx(1e-9, rel=1e-3)}


def test_compare_reports_a_shorter_replay_and_missing_arrays(tmp_path):
    a = _run(tmp_path / "a", x=np.zeros((4, 2)))
    b = _run(tmp_path / "b", actions=np.arange(9, dtype=np.float64).reshape(3, 3) / 7)
    report = compare_runs(a, b)
    assert report["first_different_step"] == 3 and report["arrays_in_one_only"] == ["x"] and not report["identical"]


@pytest.mark.parametrize("task_id", registered_tasks())
def test_the_config_of_a_manifest_is_restored(task_id):
    default = _resolve(spec(task_id).config)()
    recorded = json.loads(json.dumps(default.to_dict()))  # what manifest.json holds: tuples became lists
    cfg = manifest_config(task_id, recorded)
    assert type(cfg) is type(default) and cfg.to_dict() == default.to_dict()


def test_a_level_config_is_restored_and_an_unknown_one_refused():
    task_id = "ArtichokeLoading-v0"
    levels = _resolve(spec(task_id).protocol)["levels"]
    level = level_config(task_id, sorted(levels)[0])
    recorded = json.loads(json.dumps(level.to_dict()))
    assert manifest_config(task_id, recorded).to_dict() == level.to_dict()
    with pytest.raises(ValueError, match="cannot be restored"):
        manifest_config(task_id, {**recorded, "a_field_of_another_version": 1})
