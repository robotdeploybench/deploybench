"""Verify the recorded run contract without depending on private session logs."""

import json

import pytest

from deploybench.cli import verify_run
from deploybench.core.results import ControllerCard, Protocol, RunManifest, RunWriter
from deploybench.evaluation.review_contacts import main, reasons, review
from deploybench.tasks.box_packing.metrics import summarize


@pytest.fixture
def recorded_run(tmp_path):
    manifest = RunManifest(
        "BoxPacking-v0",
        "historical",
        ControllerCard("hold", "scripted"),
        Protocol(1, 0),
        {},
        embodiment="i2rt_yam_bimanual",
        backend="mujoco",
    )
    folder = tmp_path / "run"
    writer = RunWriter(folder, manifest)
    end = {"type": "session_end", "sim_s": 1.0}
    writer.event(end)
    writer.close(summarize([end]))
    audit = dict(
        task=manifest.task_id,
        robot=manifest.embodiment,
        backend=manifest.backend,
        seed=0,
        dt=0.005,
        steps=200,
        replay=dict(source_run_id=manifest.run_id, identical=True),
        contacts=[dict(pair=["box", "robot/left/right_pad"], peak_contact_n=None)],
        joint_margin_fraction={},
    )
    (folder / "stats.json").write_text(json.dumps(audit))
    pins = tmp_path / "fingerprints.json"
    pins.write_text(json.dumps({manifest.task_id: manifest.task_fingerprint}))
    return folder, pins


def test_archive_verification_is_explicit_and_rejects_wrong_pins(recorded_run, tmp_path):
    run, pins = recorded_run
    assert not verify_run(run)[0]
    wrong = tmp_path / "wrong.json"
    assert not verify_run(run, archive_fingerprints=wrong)[0]
    for value in ("malformed", "[]", "{}", json.dumps({"BoxPacking-v0": "wrong"})):
        wrong.write_text(value)
        assert not verify_run(run, archive_fingerprints=wrong)[0]
    assert verify_run(run, archive_fingerprints=pins)[0]


def test_contact_review_distinguishes_intentional_grasps_from_other_links():
    assert list(reasons(["robot/left/right_pad", "robot/right/left_pad"])) == ["inter-arm"]
    assert not list(reasons(["robot/right/left_pad", "robot/right/right_pad"]))
    assert list(reasons(["robot/left_fr3v2_link5", "robot/left_gripper/left_pad"])) == ["non-finger"]
    assert list(reasons(["robot/left_gripper/left_pad", "robot/right_gripper/left_pad"])) == ["inter-arm"]
    assert not list(reasons(["robot/left/gripper/right_pad", "camshaft_001"]))


def test_strict_review_checks_contacts_replay_and_duration(recorded_run):
    folder, pins = recorded_run
    args = ["--strict", "--archive-fingerprints", str(pins), str(folder)]
    assert main(args) == 0
    assert review(folder, archive_fingerprints=pins)["peak_contact_n"] is None
    stats = folder / "stats.json"
    audit = json.loads(stats.read_text())
    audit["contacts"] = [dict(pair=["bench/bench", "robot/right/wrist"], peak_contact_n=4)]
    stats.write_text(json.dumps(audit))
    assert main(args) == 1
    assert review(folder, archive_fingerprints=pins)["peak_contact_n"] == 4
    audit["contacts"] = []
    audit["replay"]["identical"] = False
    stats.write_text(json.dumps(audit))
    assert main(args) == 1
    audit["steps"] += 1
    stats.write_text(json.dumps(audit))
    with pytest.raises(ValueError, match="duration mismatch"):
        review(folder, archive_fingerprints=pins)
