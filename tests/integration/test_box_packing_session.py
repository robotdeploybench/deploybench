"""BoxPacking-v0 sessions end to end on MuJoCo: run directory, verification, provenance, determinism, controllers."""

from __future__ import annotations

import dataclasses
import json
import os
from collections import Counter

import pytest

os.environ.setdefault("MUJOCO_GL", "egl")  # headless rendering; must precede the first mujoco import
pytest.importorskip("mujoco")
pytest.importorskip("mink")

from deploybench.cli import verify_run  # noqa: E402
from deploybench.core.fingerprint import fingerprint, recorded_fingerprints  # noqa: E402
from deploybench.core.results import SCHEMA, read_run  # noqa: E402
from deploybench.sim.interface import MENAGERIE_COMMIT  # noqa: E402
from deploybench.tasks.box_packing import TASK_ID  # noqa: E402
from deploybench.tasks.box_packing.config import BoxPackingTaskConfig  # noqa: E402
from deploybench.tasks.box_packing.metrics import summarize  # noqa: E402
from deploybench.tasks.box_packing.session import WALL_CLOCK_FIELDS, run_session, summary_line  # noqa: E402

pytestmark = [pytest.mark.mujoco]

SECONDS = 10.0
FR3_DUO = "franka_fr3_duo_robotiq2f85"
RANDOM = "deploybench.tasks.box_packing.controllers:make_random"
EXPERT = "deploybench.tasks.box_packing.expert:make_expert"


@pytest.fixture(scope="module")
def hold_run(tmp_path_factory):
    return run_session(tmp_path_factory.mktemp("hold") / "run", SECONDS, 0, controller="hold")


def _comparable(events: list[dict]) -> list[dict]:
    return [{k: v for k, v in e.items() if k not in WALL_CLOCK_FIELDS} for e in events]


def test_hold_session_writes_a_verifiable_run(hold_run):
    assert {p.name for p in hold_run.iterdir()} == {"manifest.json", "events.jsonl", "summary.json"}
    ok, problems = verify_run(hold_run)
    assert ok, problems
    _, events, summary = read_run(hold_run)
    assert summary["counts"]["packed"] == 0 and summary["counts"]["picked"] == 0  # hold never packs
    assert summary["clocks"]["sim_s"] == pytest.approx(SECONDS)
    assert summary["schema"] == SCHEMA and summary["task_id"] == TASK_ID
    assert summary_line(summary).startswith("packed 0  cartons 0  boxes/min 0.00")
    assert [e["type"] for e in events] == ["controller", "session_end"]


def test_summary_matches_the_events_and_the_process_tally(hold_run):
    _, events, summary = read_run(hold_run)
    recomputed = summarize(events)
    assert recomputed["counts"] == summary["counts"] and recomputed["clocks"] == summary["clocks"]
    end = events[-1]
    assert end["steps"] == round(SECONDS / 0.05) and end["requested_s"] == SECONDS
    assert end["rtf"] == pytest.approx(end["sim_s"] / end["wall_s"])
    assert 0 <= end["controller_latency_ms_mean"] <= end["controller_latency_ms_p95"]
    assert end["process_counts"]["packed"] == summary["counts"]["packed_events"]


def test_manifest_records_provenance(hold_run):
    man, _, _ = read_run(hold_run)
    assert man["schema"] == SCHEMA and man["task_id"] == TASK_ID
    assert man["task_fingerprint"] == fingerprint(TASK_ID) == recorded_fingerprints()[TASK_ID]
    assert man["controller"]["name"] == "hold" and man["controller"]["kind"] == "scripted"
    p = man["protocol"]
    assert (p["seconds"], p["seed"], p["latency_mode"]) == (SECONDS, 0, "paused_world")
    assert "session length 10 s" in p["notes"]  # shorter than the frozen protocol: declared
    assert man["config"] == json.loads(json.dumps(BoxPackingTaskConfig().to_dict()))
    assert man["embodiment"] == "i2rt_yam_bimanual" and man["backend"] == "mujoco"
    assert man["software"]["menagerie_commit"] == MENAGERIE_COMMIT
    assert man["software"]["assets_manifest_sha256"]


@pytest.mark.slow
def test_same_seed_same_event_log_with_a_controller_that_acts(tmp_path):
    a = run_session(tmp_path / "a", 25.0, 3, controller=EXPERT)
    b = run_session(tmp_path / "b", 25.0, 3, controller=EXPERT)
    ea, eb = read_run(a)[1], read_run(b)[1]
    assert any(e["type"] == "packed" for e in ea)
    assert _comparable(ea) == _comparable(eb)
    assert verify_run(a)[0] and verify_run(b)[0]


@pytest.mark.slow
@pytest.mark.parametrize("robot", [None, FR3_DUO])
def test_random_controller_runs_and_verifies_on_every_robot_card(tmp_path, robot):
    run = run_session(tmp_path / "run", 20.0, 5, robot=robot, controller=RANDOM)
    ok, problems = verify_run(run)
    assert ok, problems
    man, events, summary = read_run(run)
    assert man["controller"]["name"] == "random" and man["controller"]["config"]["seed"] == 0
    assert Counter(e["type"] for e in events)["session_end"] == 1
    touched = summary["counts"]["picked"] + summary["counts"]["spilled"] + summary["counts"]["dropped"]
    assert touched > 0


class _Waver:
    """A controller object (no base class): moves the left TCP out and back, changing state on the way."""

    name = "waver"
    version = "test"

    def reset(self, env, obs):
        self._home = env.hold_action()
        self.state = "wait"

    def act(self, obs):
        a = self._home.copy()
        if obs["time"] >= 1.0 - 1e-9:
            self.state = "out"
            a[0] += 0.05
        if obs["time"] >= 2.0 - 1e-9:
            self.state = "back"
            a[0] -= 0.05
        return a


def test_controller_object_state_changes_and_trace(tmp_path, capsys):
    run = run_session(tmp_path / "run", 3.0, 1, controller=_Waver(), trace=True)
    man, events, _ = read_run(run)
    assert [(e["t"], e["state"]) for e in events if e["type"] == "controller"] == [
        (0.0, "wait"),
        (1.0, "out"),
        (2.0, "back"),
    ]
    assert man["controller"]["kind"] == "unspecified"  # not filed as scripted
    assert verify_run(run)[0]
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("t=")]
    assert len(lines) == 3 and "packed=" in lines[0] and "carton=" in lines[0]


def test_unknown_camera_and_controller_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="unknown camera"):
        run_session(tmp_path / "a", 1.0, 0, controller="hold", video_camera="nope")
    with pytest.raises(ValueError, match="unknown controller"):
        run_session(tmp_path / "b", 1.0, 0, controller="nope")
    assert not (tmp_path / "a").exists() and not (tmp_path / "b").exists()


def test_video(tmp_path):
    pytest.importorskip("imageio")
    pytest.importorskip("imageio_ffmpeg")
    run = run_session(tmp_path / "run", 1.0, 0, controller="hold", video_camera="ego")
    assert (run / "video.mp4").stat().st_size > 1000
    assert verify_run(run)[0]


def test_cli_run(tmp_path, monkeypatch, capsys):
    """``deploybench run`` once the task is available (status forced here)."""
    import deploybench.cli as cli

    real_spec = cli.spec
    monkeypatch.setattr(cli, "spec", lambda tid: dataclasses.replace(real_spec(tid), status="available"))
    out = tmp_path / "run"
    rc = cli.main(["run", TASK_ID, "--out", str(out), "--seconds", "2", "--controller", "hold"])
    assert rc == 0
    printed = capsys.readouterr().out
    assert printed.startswith("packed 0  cartons 0") and f"run directory: {out}" in printed
    assert cli.main(["verify", str(out)]) == 0


@pytest.mark.slow
def test_a_session_ends_when_the_expert_has_packed_the_whole_batch(tmp_path):
    run = run_session(tmp_path / "batch", 300.0, 0, controller=EXPERT)
    summary = json.loads((run / "summary.json").read_text())
    assert summary["counts"]["packed"] == BoxPackingTaskConfig().carton.capacity
    assert summary["counts"]["cartons_complete"] == 1
    assert summary["clocks"]["sim_s"] < 200.0  # stopped at the end of the task, not at the 300 s limit
