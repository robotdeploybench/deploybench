"""ArtichokeLoading-v0 sessions end to end on MuJoCo: run directory, verification, provenance, determinism,
controllers and the CLI."""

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
from deploybench.tasks.artichoke import TASK_ID  # noqa: E402
from deploybench.tasks.artichoke.config import ArtichokeTaskConfig  # noqa: E402
from deploybench.tasks.artichoke.metrics import summarize  # noqa: E402
from deploybench.tasks.artichoke.session import WALL_CLOCK_FIELDS, run_session, summary_line  # noqa: E402

pytestmark = [pytest.mark.mujoco]

SECONDS = 10.0
REFERENCE = "i2rt_yam_bimanual"  # the task's default robot card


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
    c = summary["counts"]
    assert c["holes_judged"] == ArtichokeTaskConfig().machine.index_count_at(SECONDS) == 5
    assert c["missed"] == 5 and c["loaded"] == 0 and c["batch"] == 10  # the hold controller never loads
    assert summary["clocks"]["sim_s"] == pytest.approx(SECONDS)
    assert summary["schema"] == SCHEMA and summary["task_id"] == TASK_ID
    assert summary_line(summary).startswith("holes 5  loaded 0 of 10  fill 0.000")


def test_summary_matches_the_events(hold_run):
    _, events, summary = read_run(hold_run)
    recomputed = summarize(events)
    assert recomputed["counts"] == summary["counts"] and recomputed["clocks"] == summary["clocks"]
    kinds = Counter(e["type"] for e in events)
    assert kinds["hole"] == summary["counts"]["holes_judged"] and kinds["session_end"] == 1
    assert events[-1]["type"] == "session_end"
    times = [e["t"] for e in events]
    assert times == sorted(times)  # one log, in time order
    end = events[-1]
    for key in ("loaded", "missed", "spilled", "dropped", "supplied"):
        assert end["process_counts"][key] == summary["counts"][key], key  # no event lost
    assert end["steps"] == round(SECONDS / 0.05) and end["requested_s"] == SECONDS
    assert end["rtf"] == pytest.approx(end["sim_s"] / end["wall_s"])
    assert 0 <= end["controller_latency_ms_mean"] <= end["controller_latency_ms_p95"]
    assert [e for e in events if e["type"] == "controller"] == [{"type": "controller", "t": 0.0, "state": "hold"}]


def test_manifest_records_provenance(hold_run):
    man, _, _ = read_run(hold_run)
    assert man["schema"] == SCHEMA and man["task_id"] == TASK_ID
    assert man["task_fingerprint"] == fingerprint(TASK_ID) == recorded_fingerprints()[TASK_ID]
    assert man["controller"]["name"] == "hold" and man["controller"]["kind"] == "scripted"
    p = man["protocol"]
    assert (p["seconds"], p["seed"], p["latency_mode"]) == (SECONDS, 0, "paused_world")
    assert "session length 10 s" in p["notes"]  # shorter than the frozen protocol: declared
    assert man["config"] == json.loads(json.dumps(ArtichokeTaskConfig().to_dict()))
    assert man["embodiment"] == REFERENCE and man["backend"] == "mujoco"  # default robot
    assert man["software"]["menagerie_commit"] == MENAGERIE_COMMIT
    assert man["software"]["packages"]["mujoco"] and man["software"]["packages"]["mink"]


@pytest.mark.slow
def test_same_seed_same_event_log(hold_run, tmp_path):
    again = run_session(tmp_path / "run", SECONDS, 0, controller="hold")
    assert _comparable(read_run(again)[1]) == _comparable(read_run(hold_run)[1])
    assert read_run(again)[0]["run_id"] != read_run(hold_run)[0]["run_id"]


class _Waver:
    """A controller object (no base class): moves the TCP out and back, changing state on the way."""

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
    # a controller from outside the package that does not declare its kind is not filed as scripted
    assert man["controller"] == {
        "name": "waver",
        "kind": "unspecified",
        "version": "test",
        "config": {},
        "weights": None,
    }
    assert verify_run(run)[0]
    assert len([ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("t=")]) == 3


def test_unknown_camera_and_controller_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="unknown camera"):
        run_session(tmp_path / "a", 1.0, 0, controller="hold", video_camera="nope")
    with pytest.raises(ValueError, match="unknown controller"):
        run_session(tmp_path / "b", 1.0, 0, controller="nope")
    assert not (tmp_path / "a").exists() and not (tmp_path / "b").exists()


def test_video(tmp_path):
    pytest.importorskip("imageio")
    pytest.importorskip("imageio_ffmpeg")
    run = run_session(tmp_path / "run", 1.0, 0, controller="hold", video_camera="video1")
    assert (run / "video.mp4").stat().st_size > 1000
    assert verify_run(run)[0]


def test_cli_run(tmp_path, monkeypatch, capsys):
    """``deploybench run`` with --robot/--controller, once the task is available (status forced here)."""
    import deploybench.cli as cli

    real_spec = cli.spec
    monkeypatch.setattr(cli, "spec", lambda tid: dataclasses.replace(real_spec(tid), status="available"))
    out = tmp_path / "run"
    rc = cli.main(["run", TASK_ID, "--out", str(out), "--seconds", "2", "--robot", REFERENCE, "--controller", "hold"])
    assert rc == 0
    printed = capsys.readouterr().out
    assert printed.startswith("holes 1  loaded 0 of 10") and f"run directory: {out}" in printed
    man, _, _ = read_run(out)
    assert man["controller"]["name"] == "hold" and man["embodiment"] == REFERENCE
