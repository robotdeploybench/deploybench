"""BoxPacking-v0 definition: evidence card, config, geometry of the slots, protocol, metrics (no simulator)."""

import subprocess
import sys

import pytest

import deploybench
from deploybench.tasks.box_packing import params
from deploybench.tasks.box_packing.config import BoxPackingTaskConfig
from deploybench.tasks.box_packing.metrics import aggregate_sessions, summarize
from deploybench.tasks.box_packing.protocol import PROTOCOL

LABELS = {"medido", "de fuente", "derivado", "supuesto", "decisión"}
SOURCES = {"E164", "E160", "E163", "DS164", "DS", "YAM", "MEN", "-"}


def test_registered_with_assets_and_status():
    s = deploybench.spec("BoxPacking-v0")
    assert s.status == "in-development" and s.assets
    assert "objects/product_box/v0" in s.assets and "fixtures/robot_table/v0" in s.assets


def test_card_matches_code_defaults():
    assert params.check() == 0


def test_every_row_is_labelled_and_sourced():
    for _group, name, _field, _value, _unit, src, label, _note in params.ROWS:
        assert label in LABELS, (name, label)
        for token in (t.strip() for t in src.split(",")):
            assert token in SOURCES, (name, token)
        if label in {"medido", "de fuente", "derivado"}:
            assert src != "-", f"{name}: a {label} value needs a source"
    # no metric reference exists in the footage: nothing may claim to be measured
    assert not [r for r in params.ROWS if r[6] == "medido"]


def test_card_renders_markdown():
    md = params.markdown()
    assert md.startswith("| Group | Parameter |") and len(md.splitlines()) == len(params.ROWS) + 2


def test_config_is_plain_data_and_has_no_worker_or_plant():
    d = BoxPackingTaskConfig().to_dict()
    assert d["box"]["n_pool"] == 50 and d["carton"]["capacity"] == 48
    assert "worker" not in str(d).lower() and "plant" not in d


def test_slots_fit_the_carton_and_do_not_overlap():
    cfg = BoxPackingTaskConfig()
    c, b = cfg.carton, cfg.box
    cx, cy = cfg.layout.carton_x, cfg.layout.carton_y
    seen = []
    for side in (0, 1):
        for layer in range(c.layers):
            for k in range(c.cols):
                x, y, z = cfg.carton_slot(side, k, layer)
                # box footprint (length along x, width along y) inside the inner walls
                assert abs(x - cx) + b.length / 2 <= c.inner_x / 2 - 0.015
                assert abs(y - cy) + b.width / 2 <= c.inner_y / 2 - 0.015
                assert z == pytest.approx(c.floor_t + b.thickness * (layer + 0.5))
                seen.append((round(x, 6), round(y, 6), layer))
    assert len(seen) == len(set(seen)) == c.capacity  # the pattern holds exactly one carton
    assert (0.0 < cfg.carton_slot(0, 0, 0)[1]) and (cfg.carton_slot(1, 0, 0)[1] < 0.0)  # each arm its half
    # the arms start in different rows
    assert cfg.carton_slot(0, 0, 0)[0] != cfg.carton_slot(1, 0, 0)[0]


def test_supply_slots_are_separated_by_the_finger_gap():
    cfg = BoxPackingTaskConfig()
    ys = [cfg.supply_slot(0, col, 0)[1] for col in range(cfg.supply.cols)]
    gaps = [b - a - cfg.box.width for a, b in zip(ys, ys[1:], strict=False)]
    assert all(g == pytest.approx(0.025) for g in gaps)
    assert cfg.supply_per_side * 2 + 2 <= cfg.box.n_pool  # both supplies plus a spare fit in the pool
    assert cfg.carton.capacity == cfg.supply_per_side * 2  # the batch fills exactly one carton


def test_protocol_is_frozen_data():
    assert PROTOCOL["session_s"] == 600.0 and PROTOCOL["public_seeds"] == list(range(10))
    assert PROTOCOL["latency_mode"] == "paused_world"


def _log(*events, sim_s=100.0):
    return [*events, {"type": "session_end", "t": sim_s, "sim_s": sim_s, "wall_s": 1.0, "rtf": 100.0}]


def test_summarize_counts_and_rates():
    ev = [{"type": "packed", "t": float(t)} for t in range(1, 11)]
    ev += [{"type": "unpacked", "t": 11.0}, {"type": "rework", "t": 12.0}, {"type": "spilled", "t": 13.0}]
    ev += [{"type": "carton_complete", "t": 50.0, "n": 16, "duration_s": 49.0}, {"type": "supplied", "t": 5.0, "n": 8}]
    s = summarize(_log(*ev, sim_s=120.0))
    assert s["counts"]["packed"] == 9 and s["counts"]["rework"] == 1 and s["counts"]["supplied"] == 8
    m = s["metrics"]
    assert m["boxes_per_min"] == pytest.approx(9 / 2.0)  # 9 boxes in 2 minutes
    assert m["packing_yield"]["value"] == pytest.approx(0.9)
    assert m["assists_per_hour"] == pytest.approx(3600 * 2 / 120)
    assert m["seconds_per_box"] == pytest.approx(120 / 9)
    assert m["throughput_vs_human"]["reference_range"] == list(params.HUMAN_REFERENCE["range"])


def test_summarize_needs_session_end_and_handles_empty():
    with pytest.raises(ValueError):
        summarize([{"type": "packed", "t": 1.0}])
    s = summarize(_log())
    assert s["metrics"]["boxes_per_min"] == 0.0 and s["metrics"]["packing_yield"]["value"] is None
    assert s["metrics"]["seconds_per_box"] is None


def test_aggregate_sessions_pools_yield_and_bootstraps_rates():
    a = summarize(_log(*[{"type": "packed", "t": float(t)} for t in range(1, 7)], sim_s=60.0))
    b = summarize(
        _log(*[{"type": "packed", "t": float(t)} for t in range(1, 3)], {"type": "rework", "t": 3.0}, sim_s=60.0)
    )
    a["task_id"] = b["task_id"] = "BoxPacking-v0"
    agg = aggregate_sessions([a, b])
    assert agg["n_sessions"] == 2 and agg["packed"] == 8
    assert agg["packing_yield"]["value"] == pytest.approx(8 / 9)
    assert agg["boxes_per_min"]["mean"] == pytest.approx(4.0)
    with pytest.raises(ValueError):
        aggregate_sessions([])


def test_definition_imports_pull_no_simulator():
    heavy = ("genesis", "torch", "trimesh", "mujoco", "mink")
    code = (
        "import sys, deploybench; deploybench.registered_tasks(); "
        "import deploybench.tasks.box_packing.config, deploybench.tasks.box_packing.params, "
        "deploybench.tasks.box_packing.metrics, deploybench.tasks.box_packing.protocol, "
        "deploybench.tasks.box_packing.process, deploybench.models.scenes.box_packing, "
        "deploybench.models.fixtures.packing_bench, deploybench.models.fixtures.shipping_carton, "
        "deploybench.models.objects.product_box; "
        f"print(','.join(m for m in {heavy!r} if m in sys.modules))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert out == "", f"light imports pulled heavy modules: {out}"
