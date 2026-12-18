"""Check evidence from the repository or source distribution without a simulator."""

import json
from pathlib import Path

from deploybench.cli import verify_run
from deploybench.core.results import read_run
from deploybench.registry import registered_tasks

ROOT = Path(__file__).resolve().parents[2] / "docs" / "evidence"
PINS = ROOT / "fingerprints.json"


def test_archive_verification_is_explicit_and_rejects_wrong_pins(tmp_path):
    run = ROOT / "box-packing/mujoco-0"
    assert not verify_run(run)[0]
    wrong = tmp_path / "wrong.json"
    assert not verify_run(run, archive_fingerprints=wrong)[0]
    for value in ("malformed", "[]", "{}", json.dumps({"BoxPacking-v0": "wrong"})):
        wrong.write_text(value)
        assert not verify_run(run, archive_fingerprints=wrong)[0]
    assert verify_run(run, archive_fingerprints=PINS)[0]


def test_development_records_are_clean_verified_and_replayed():
    by_id = {}
    for path in ROOT.glob("*/*/manifest.json"):
        run = path.parent
        valid, issues = verify_run(run, archive_fingerprints=PINS)
        assert valid, (run.name, issues)
        m, events, _ = read_run(run)
        assert m["software"]["git"]["dirty"] is False
        audit = json.loads((run / "stats.json").read_text())
        assert audit["task"] == m["task_id"]
        assert audit["backend"] == m["backend"]
        assert audit["robot"] == m["embodiment"]
        assert audit["seed"] == m["protocol"]["seed"]
        assert abs(audit["steps"] * audit["dt"] - events[-1]["sim_s"]) < 1e-8
        assert audit["replay"]["source_run_id"] == m["run_id"]
        assert audit["replay"]["identical"] and audit["replay"]["exact_actions"]
        assert m["run_id"] not in by_id
        by_id[m["run_id"]] = m
    assert {v["task_id"] for v in by_id.values() if v["backend"] == "mujoco"} == set(registered_tasks())
    matrix = json.loads((ROOT / "compatibility.json").read_text())
    # The archived checks predate the ALOHA-only bench and the independent Panda mounts.
    station_cards = ("i2rt_yam_bimanual", "franka_fr3_duo_robotiq2f85")

    expected = {
        (task, card, engine)
        for task in registered_tasks()
        for card in (station_cards + ("aloha_bimanual",) if task == "BoxFolding-v0" else station_cards)
        for engine in ("mujoco", "steel")
    }
    assert len(matrix) == len(expected)
    for row in matrix:
        expected.remove((row["task"], row["robot"], row["backend"]))
        assert by_id[row["run_id"]]["task_id"] == row["task"]
        assert row["hold_s"] == 5.0 and not row["contacts"]
        assert min(row["camera_std"].values()) > 0
        assert len(row["poses"]) == 10
        assert row["within"] == sum(p["mm"] <= 10 and p["deg"] <= 5 and p["margin"] >= 0 for p in row["poses"])


def test_negative_controls_receive_no_credit():
    data = json.loads((ROOT / "integrity.json").read_text())
    rows = [r for r in data["rows"] if not r.get("skipped")]
    assert len(rows) == 34
    assert {r["task"] for r in rows} == set(registered_tasks())
    assert all(r["fires"] == 0 and not r["bad"] for r in rows)


def test_contact_review_distinguishes_intentional_grasps_from_other_links():
    from deploybench.evaluation.review_contacts import main, reasons, review

    assert list(reasons(["robot/left/right_pad", "robot/right/left_pad"])) == ["inter-arm"]
    assert not list(reasons(["robot/right/left_pad", "robot/right/right_pad"]))
    assert list(reasons(["robot/left_fr3v2_link5", "robot/left_gripper/left_pad"])) == ["non-finger"]
    assert list(reasons(["robot/left_gripper/left_pad", "robot/right_gripper/right_pad"])) == ["inter-arm"]
    assert not list(reasons(["robot/left/gripper/right_pad", "camshaft_001"]))
    assert main(["--strict", "--archive-fingerprints", str(PINS), str(ROOT / "box-packing/mujoco-0")]) == 0
    assert main(["--strict", "--archive-fingerprints", str(PINS), str(ROOT / "folding-jig/mujoco-0")]) == 1
    result = review(ROOT / "box-folding/steel-0", archive_fingerprints=PINS)
    assert result["replayed"] and result["peak_contact_n"] is None
    assert any("bench/bench" in c["pair"] for c in result["review"])
