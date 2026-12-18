import pytest

from deploybench.analysis.timing_table import _task_robots, format_table, summarize_times, throughput


def test_default_timing_rows_match_each_station():
    tasks = ["BoxFolding-v0", "BoxPacking-v0"]
    pairs = _task_robots(tasks, None)
    assert pairs[0] == ("BoxFolding-v0", "aloha_bimanual")
    assert ("BoxPacking-v0", "aloha_bimanual") not in pairs
    assert len(pairs) == 5
    assert _task_robots(tasks, ["i2rt_yam_bimanual"]) == [(t, "i2rt_yam_bimanual") for t in tasks]


def test_summarize_times():
    s = summarize_times([1.0, 2.0, 3.0])
    assert s["mean"] == 2.0 and s["sd"] == 1.0 and s["min"] == 1.0 and s["max"] == 3.0 and s["n"] == 3
    assert summarize_times([0.5])["sd"] == 0.0
    with pytest.raises(ValueError):
        summarize_times([])


def test_throughput():
    t = throughput(control_steps=100, physics_per_control=10, control_dt=0.05, wall_s=2.0)
    assert t["physics_steps_per_s"] == 500.0
    assert t["rtf"] == 2.5
    with pytest.raises(ValueError):
        throughput(0, 10, 0.05, 1.0)


def _run(rtf):
    return {"physics_steps_per_s": 1000.0 * rtf, "rtf": rtf}


def test_format_table():
    ok = {
        "task": "T-v0",
        "robot": "r1",
        "n_cameras": 4,
        "build_s": 1.234,
        "reset_s": summarize_times([0.1, 0.3]),
        "peak_rss_mb": 812.4,
        "hold": {"off": _run(10), "cam1": _run(5), "all": _run(2.5)},
        "expert": {"off": _run(8)},
    }
    refused = {**ok, "robot": "r2", "expert": None, "expert_unavailable": "supports r1 only"}
    failed = {"task": "T-v0", "robot": "r3", "error": "boom"}
    lines = format_table([ok, refused, failed]).splitlines()
    cols = lines[0].count("|")
    assert all(line.count("|") == cols for line in lines[:5])
    assert "10,000 (10.0x)" in lines[2] and "1.23" in lines[2] and "0.200 ± 0.141" in lines[2]
    assert "8,000 (8.0x)" in lines[2] and "812" in lines[2]
    assert lines[3].count(" - ") == 3  # the refused expert's three cells
    assert "error: boom" in lines[4]
    assert "T-v0 / r2: expert not run: supports r1 only" in lines[-1]
