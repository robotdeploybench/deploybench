"""ScrewSorting-v0: configuration, evidence card, protocol, metrics and blueprint (all simulator-free)."""

import dataclasses
import subprocess
import sys

import pytest

import deploybench
from deploybench.fingerprint import fingerprint, recorded_fingerprints
from deploybench.models.scenes.screw_sorting import CAMERAS, LAYOUT, REST_POSES, SCENE
from deploybench.tasks.screw_sorting import TASK_ID, params
from deploybench.tasks.screw_sorting.config import ScrewSortingConfig
from deploybench.tasks.screw_sorting.metrics import summarize
from deploybench.tasks.screw_sorting.protocol import PROTOCOL

LABELS = {"medido", "de fuente", "derivado", "supuesto", "decisión"}


def test_registered_and_fingerprinted():
    s = deploybench.spec(TASK_ID)
    assert s.status == "in-development" and s.extra == "mujoco"
    assert s.evidence == "deploybench.tasks.screw_sorting.params"
    assert fingerprint(TASK_ID) == recorded_fingerprints()[TASK_ID]


def test_evidence_card_agrees_with_code_and_rows_are_labelled():
    assert params.check() == 0
    for group, name, _field, _value, _unit, source, label, _note in params.ROWS:
        assert label in LABELS, (group, name)
        assert source and name
    # a measured or sourced value names its source
    assert all(r[5] != "-" for r in params.ROWS if r[6] in {"medido", "de fuente", "derivado"})
    assert "CC-BY-4.0" in params.DATASET["licence"]
    assert params.DATASET["revision"] == "73574b7088753572a29a7886efd603299daa209a"
    assert params.markdown().count("\n") == len(params.ROWS) + 1


def test_config_is_frozen_serialisable_and_consistent():
    cfg = ScrewSortingConfig()
    d = cfg.to_dict()
    assert d["layout"]["box_x"] == LAYOUT["box_x"] and len(d["screws"]["types"]) == 3
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.layout.box_x = 0.3  # type: ignore[misc]
    assert cfg.bench.height == cfg.layout.table_h  # the bench top is flush with the station
    assert cfg.screws.n_pool == 24  # the cap on free bodies
    assert cfg.screws.n_batch == 15
    assert cfg.bin.pitch == pytest.approx(0.090)  # the measured compartment pitch
    # each type has its own compartment, and the compartments sit across the bin
    ys = {cfg.compartment_centre(k)[1] for k in range(3)}
    assert len(ys) == 3 and max(ys) - min(ys) == pytest.approx(2 * cfg.bin.pitch)
    # the box lies between the robot station and the bin
    assert cfg.layout.bench_front < cfg.layout.box_x < cfg.layout.bin_x


def test_parts_have_plausible_masses():
    cfg = ScrewSortingConfig()
    masses = [t.mass * 1000 for t in cfg.screws.types]  # g
    assert masses == sorted(masses) and 0.8 < masses[0] < masses[-1] < 4.0
    assert [round(t.length * 1000) for t in cfg.screws.types] == [13, 23, 43]  # DIN 912 M3 x 10, 20, 40
    for t in cfg.screws.types:
        assert t.shank_len > 0 and 0 <= t.head_h < t.shank_len
        assert 0 < t.com_from_tip < t.length


def test_blueprint_cameras_and_rest_poses():
    assert {"head", "top", "bench", "overview"} <= set(CAMERAS)
    assert CAMERAS["head"][2] == (960, 720)  # the source's head camera is 960 x 720
    assert set(REST_POSES) == {"i2rt_yam_bimanual"}
    assert SCENE["task_id"] == TASK_ID


def test_protocol_is_frozen_data():
    assert PROTOCOL["public_seeds"] == list(range(10)) and PROTOCOL["session_s"] == 180.0
    assert PROTOCOL["latency_mode"] == "paused_world" and PROTOCOL["unit_of_analysis"] == "session"


def _events(sorted_results, sim_s=60.0, dropped=0, batch=15):
    ev = [{"type": "batch", "t": 0.0, "n": batch, "per_type": batch // 3}]
    for i, (t, kind, ok) in enumerate(sorted_results):
        ev.append({"type": "picked", "t": t - 2, "screw": i, "kind": kind})
        ev.append(
            {"type": "sorted", "t": t, "screw": i, "kind": kind, "compartment": kind,
             "compartment_kind": kind if ok else (kind + 1) % 3, "result": "correct" if ok else "wrong"}
        )  # fmt: skip
    ev += [{"type": "dropped", "t": 5.0 + i, "screw": 90 + i, "kind": 0, "where": "bench"} for i in range(dropped)]
    ev.append({"type": "session_end", "t": sim_s, "sim_s": sim_s, "wall_s": 3.0, "rtf": 20.0})
    return sorted(ev, key=lambda e: e["t"])


def test_summarize_counts_rates_and_assists():
    s = summarize(_events([(10, 0, True), (16, 1, True), (22, 2, False), (30, 2, True)], dropped=2))
    c, m = s["counts"], s["metrics"]
    assert (c["sorted_judged"], c["correct"], c["wrong"], c["picked"], c["dropped"]) == (4, 3, 1, 4, 2)
    assert c["correct_by_type"] == [1, 1, 1] and c["left_over"] == 15 - 4 - 2
    assert m["placed_fraction"] == pytest.approx(3 / 15) and not m["success"] and m["completion_s"] is None
    assert m["sorted_per_min"] == pytest.approx(3.0)
    assert m["accuracy"]["value"] == pytest.approx(0.75) and m["accuracy"]["ci95"][0] < 0.75 < m["accuracy"]["ci95"][1]
    assert m["assists_per_hour"] == pytest.approx(3600 * 3 / 60)  # 2 dropped + 1 wrong
    assert m["median_cycle_s"] == pytest.approx(10.0)  # correct sorts at 10, 16, 30
    ref = m["throughput_vs_human"]
    assert ref["value"] == pytest.approx(3.0 / params.HUMAN_REFERENCE["sorted_per_min"])


def test_final_state_counts_and_the_batch_closes_the_episode():
    ev = _events([(10, 0, True), (20, 1, True), (30, 2, True)], batch=3)
    ev.insert(-1, {"type": "batch_done", "t": 30.0})
    ev.insert(-1, {"type": "removed", "t": 40.0, "screw": 0, "kind": 0})  # after the end: ignored
    m = summarize(ev)["metrics"]
    assert m["success"] and m["completion_s"] == 30.0 and m["sorted_per_min"] == pytest.approx(6.0)
    ev = _events([(10, 0, True)], batch=3)
    ev.insert(-1, {"type": "removed", "t": 40.0, "screw": 0, "kind": 0})  # before the end: withdrawn
    assert summarize(ev)["counts"]["correct"] == 0


def test_completion_time_with_latency_adds_the_controller_compute_time():
    ev = _events([(10, 0, True)], batch=1)
    ev.insert(-1, {"type": "batch_done", "t": 10.0, "controller_s": 4.5})
    ev[-1]["controller_latency_ms_mean"] = 22.5
    m = summarize(ev)["metrics"]
    assert m["completion_s"] == 10.0 and m["completion_with_latency_s"] == pytest.approx(14.5)
    assert m["controller_latency_ms_mean"] == pytest.approx(4500 / 200)  # until the batch was done, 10 s at 20 Hz
    unfinished = summarize(_events([(10, 0, True)]))["metrics"]
    assert unfinished["completion_with_latency_s"] is None


def test_summarize_empty_session_and_missing_end():
    s = summarize(_events([]))
    assert s["metrics"]["accuracy"]["value"] is None and s["metrics"]["median_cycle_s"] is None
    assert s["metrics"]["sorted_per_min"] == 0.0 and s["metrics"]["placed_fraction"] == 0.0
    with pytest.raises(ValueError, match="session_end"):
        summarize([])


def test_definition_modules_import_without_a_simulator():
    code = (
        "import sys, deploybench; deploybench.registered_tasks(); "
        "import deploybench.tasks.screw_sorting.config, deploybench.tasks.screw_sorting.params, "
        "deploybench.tasks.screw_sorting.metrics, deploybench.tasks.screw_sorting.protocol, "
        "deploybench.tasks.screw_sorting.process, deploybench.models.objects.screws, "
        "deploybench.models.fixtures.sorting_bin, deploybench.models.fixtures.carton, "
        "deploybench.models.fixtures.workbench, deploybench.models.scenes.screw_sorting; "
        "print(','.join(m for m in ('genesis','torch','trimesh','mujoco','mink') if m in sys.modules))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert out == "", f"definition imports pulled heavy modules: {out}"


@pytest.mark.parametrize("additional", [0.0, 2.5])
def test_completion_charge_does_not_replace_measured_compute(additional):
    ev = _events([(10, 0, True)], batch=1)
    ev.insert(-1, {"type": "batch_done", "t": 10.0, "controller_s": 4.5, "additional_s": additional})
    metrics = summarize(ev)["metrics"]
    assert metrics["completion_with_latency_s"] == 10.0 + additional
    assert metrics["controller_latency_ms_mean"] == pytest.approx(4500 / 200)
