"""BoxFolding-v0 definition: evidence card, config, protocol, metrics, aggregation, environment spec (no simulator)."""

import json
import subprocess
import sys

import pytest

from deploybench.tasks._envspec import ROBOT_FIELDS
from deploybench.tasks.box_folding import TASK_ID, params
from deploybench.tasks.box_folding.config import BoxFoldingConfig
from deploybench.tasks.box_folding.envspec import ENV_SPEC
from deploybench.tasks.box_folding.metrics import aggregate_sessions, summarize
from deploybench.tasks.box_folding.protocol import PROTOCOL

LABELS = {"medido", "de fuente", "derivado", "supuesto", "decisión"}
SOURCES = {"VID", "MEN", "BOX", "DEC", "-"}


def test_task_id_names_the_package():
    assert TASK_ID == "BoxFolding-v0"


def test_card_matches_code_defaults():
    assert params.check() == 0


def test_every_row_is_labelled_and_sourced():
    for _group, name, _field, _value, _unit, src, label, _note in params.ROWS:
        assert label in LABELS, (name, label)
        for token in (t.strip() for t in src.split(",")):
            assert token in SOURCES, (name, token)
        if label in {"medido", "de fuente", "derivado"}:
            assert src != "-", f"{name}: a {label} value needs a source"


def test_card_renders_markdown():
    md = params.markdown()
    assert md.startswith("| Group | Parameter |") and len(md.splitlines()) == len(params.ROWS) + 2


def test_config_is_json_serialisable_and_floor_is_below_the_bench():
    cfg = BoxFoldingConfig()
    assert json.loads(json.dumps(cfg.to_dict()))["box"]["board_t"] == cfg.box.board_t
    assert cfg.floor_z == -cfg.layout.table_h < 0


def test_protocol_is_frozen_data():
    assert PROTOCOL["session_s"] > 0 and PROTOCOL["latency_mode"] == "paused_world"
    assert PROTOCOL["public_seeds"] == sorted(set(PROTOCOL["public_seeds"]))


def _log(*events, sim_s=60.0):
    return [*events, {"type": "session_end", "t": sim_s, "sim_s": sim_s}]


def test_summarize_needs_session_end_and_handles_empty():
    with pytest.raises(ValueError):
        summarize([{"type": "folded", "t": 1.0}])
    s = summarize(_log())
    assert s["metrics"]["folded_per_min"] == 0.0 and s["metrics"]["fold_rate"]["value"] is None
    assert s["metrics"]["time_to_fold_s"]["median"] is None


def _blank(n, t0, after, result="folded", touches=((0, "left"), (0, "right"))):
    """The events of one blank: put down at ``t0``, touched, folded after ``after`` s (or ended by ``result``)."""
    ev = [{"type": "blank_new", "t": t0, "n": n}]
    ev += [{"type": "touch", "t": t0 + 1 + k, "n": n, "arm": arm} for k, (_, arm) in enumerate(touches)]
    if result == "folded":
        ev.append({"type": "folded", "t": t0 + after, "n": n, "after_s": after})
    else:
        ev.append({"type": result, "t": t0 + after, "n": n, "after_s": after})
    ev.append({"type": "blank_removed", "t": t0 + after + 2, "n": n, "result": result})
    return ev


def test_summarize_reports_the_three_metrics_and_counts_a_timeout_as_a_failure():
    events = _blank(0, 0.0, 20.0) + _blank(1, 30.0, 25.0) + _blank(2, 60.0, 90.0, "timeout")
    s = summarize(_log(*events, sim_s=180.0))
    assert s["counts"]["blanks"] == 3 and s["counts"]["folded"] == 2 and s["counts"]["timeout"] == 1
    m = s["metrics"]
    assert m["folded_per_min"] == pytest.approx(2 / 3)
    assert m["fold_rate"]["value"] == pytest.approx(2 / 3) and m["fold_rate"]["ended"] == 3
    assert m["time_to_fold_s"]["values"] == [20.0, 25.0] and m["time_to_fold_s"]["median"] == pytest.approx(22.5)
    assert set(m) == {"fold_rate", "folded_per_min", "throughput_vs_human", "time_to_fold_s"}


def test_a_blank_still_on_the_bench_at_the_end_is_not_counted_as_ended():
    s = summarize(_log({"type": "blank_new", "t": 0.0, "n": 0}))
    assert s["counts"]["blanks"] == 1 and s["metrics"]["fold_rate"]["ended"] == 0


def test_aggregate_sessions_pools_the_fold_rate_and_bootstraps_rates():
    a = summarize(_log(*_blank(0, 0.0, 20.0), *_blank(1, 30.0, 25.0), sim_s=100.0))
    b = summarize(_log(*_blank(0, 0.0, 90.0, "timeout"), *_blank(1, 100.0, 30.0), sim_s=200.0))
    a["task_id"] = b["task_id"] = TASK_ID
    agg = aggregate_sessions([a, b])
    assert agg["n_sessions"] == 2 and agg["folded"] == 3 and agg["ended"] == 4
    assert agg["fold_rate"]["value"] == pytest.approx(3 / 4)
    assert agg["time_to_fold_median_s"] == pytest.approx(25.0)
    with pytest.raises(ValueError):
        aggregate_sessions([])


def test_env_spec_starts_with_the_robot_proprioception_and_declares_a_reward():
    assert ENV_SPEC.task_id == TASK_ID
    assert [f.name for f in ENV_SPEC.observation][: len(ROBOT_FIELDS)] == [f.name for f in ROBOT_FIELDS]
    assert ENV_SPEC.reward.plus == ("folded",)
    assert ENV_SPEC.reward.of([{"type": "folded"}, {"type": "dropped"}]) == 1.0


def test_definition_imports_pull_no_simulator():
    heavy = ("genesis", "torch", "trimesh", "mujoco", "mink")
    code = (
        "import sys, deploybench.tasks.box_folding.params, deploybench.tasks.box_folding.config, "
        "deploybench.tasks.box_folding.metrics, deploybench.tasks.box_folding.protocol, "
        "deploybench.tasks.box_folding.envspec, deploybench.tasks.box_folding.process, "
        f"deploybench.tasks.box_folding.view; print(','.join(m for m in {heavy!r} if m in sys.modules))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert out == ""
