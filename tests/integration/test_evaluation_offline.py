"""Short simulation fixtures, real SDK serialization paths with offline endpoints."""

from unittest.mock import Mock

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("mink")
pytest.importorskip("dream")
pytest.importorskip("inspect_robots_yam")
pytest.importorskip("inspect_robots_agent")
pytest.importorskip("imageio_ffmpeg")
from deploybench.evaluation.batch import scan
from deploybench.evaluation.design import TASKS, design, registry
from deploybench.evaluation.session import episode
from deploybench.integrations.inspect_robots.__main__ import HoldClient
from deploybench.tasks.common.demos import replay_demo

pytestmark = [pytest.mark.mujoco, pytest.mark.slow]


def offline_client(row):
    if row["adapter"] == "dream":
        client = Mock()
        client.get_action.return_value = {"q_l_chunk": [[0] * 6 + [1]] * 3, "q_r_chunk": [[0] * 6 + [0]] * 3}
        return client
    if row["adapter"] == "yam-act":

        def post(url, payload, timeout):
            assert url == "http://localhost:8202/act"
            assert set(payload) == {"state", "instruction", "num_steps", "top_cam", "left_cam", "right_cam"}
            assert payload["state"].shape == (14,)
            assert payload["top_cam"].shape == (224, 224, 3)
            assert 0 <= payload["state"][6] <= 1
            return {"actions": [payload["state"]] * 30, "dt_ms": 1000 / 30}

        return post

    class Client(HoldClient):
        def complete(self, messages, **kwargs):
            assert kwargs["model"] == row["checkpoint"]
            assert sum(p["type"] == "image_url" for p in messages[-1]["content"]) == 3
            return super().complete(messages, **kwargs)

    return Client()


@pytest.mark.parametrize("name", [*registry(), "expert"])
@pytest.mark.parametrize("task", list(TASKS))
def test_native_recording(name, task, tmp_path, monkeypatch):
    monkeypatch.setenv("MUJOCO_GL", "egl")
    plan = design([name if name != "expert" else "dream-1"], {})
    plan["settings"].update(max_calls=10, max_usd=20)
    plan["tasks"][task]["seconds"] = 0.15
    client = None
    if name != "expert":
        row = plan["models"][name]
        row["options"] = dict(
            server="http://localhost:8202",
            hz=30,
            max_calls=10,
            max_usd=10,
            reserve_usd=1,
            usd_per_call=0.01,
            gpu_usd_hour=1,
        )
        if row["adapter"] == "praxis":
            from deploybench.evaluation.preflight import OfflineClient

            client = OfflineClient(row, plan["agent"]["goals"][task])
        else:
            client = offline_client(row)
    job = dict(model=name, task=task, seed=0)
    plan["jobs"] = [job]
    budget, pending, rows = scan(plan, tmp_path)
    assert not rows
    parent = pending[0][1]
    (parent / "attempt-0000").mkdir(parents=True)
    folder = parent / "attempt-0001"
    folder.mkdir()
    episode(plan, job, folder, budget, client)
    _, pending, rows = scan(plan, tmp_path, recover=True)
    assert not pending and rows[0]["attempts"] == 2
    assert not scan(plan, tmp_path, recover=True)[1]
    assert replay_demo(folder, tmp_path / "replay")["identical"]
    with np.load(folder / "actions.npz") as trace:
        assert len(trace["action"]) == 3
    (folder / "video.mp4").write_bytes(b"edited")
    with pytest.raises(ValueError, match="modified"):
        scan(plan, tmp_path)


def test_resume_export_cli(tmp_path, monkeypatch):
    """Crash a mock provider, restart the batch, verify the native log and export the partial cohort."""
    import json

    from deploybench.cli import main
    from deploybench.evaluation import audit_integrity, batch, export

    monkeypatch.setenv("MUJOCO_GL", "egl")
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-only")
    name = "gpt-6.3-astra"
    task = "BoxPacking-v0"
    settings = {
        "max_calls": 10,
        "max_usd": 5,
        "models": {
            name: dict(revision="mock", validated=True, license="fixture", reserve_usd=0.1, max_usd=1, max_calls=5)
        },
    }
    p = design([name], settings)
    p["tasks"] = {task: p["tasks"][task]}
    p["tasks"][task]["seconds"] = 0.15
    p["jobs"] = [dict(model=name, task=task, seed=0)]
    p["seeds"] = [0]
    root = tmp_path / "cohort"

    def probe(spec, probe, seed, seconds, *, robot):
        return dict(task=task, robot=robot, probe=probe, seed=seed, seconds=seconds, bad=False, held_fires=0, fires=0)

    monkeypatch.setattr(audit_integrity, "run_probe", probe)
    # Isolate the short fixture from eligibility for a real score.
    monkeypatch.setattr(export, "design", lambda *args: p)
    monkeypatch.setattr(batch, "defaultdict", lambda _: {task: 1})
    failure = Mock()
    failure.complete.side_effect = TimeoutError()
    clients = iter([failure, offline_client(p["models"][name])])
    monkeypatch.setattr(batch, "episode", lambda *args: episode(*args, client=next(clients)))
    with pytest.warns(RuntimeWarning, match="projected call limit"), pytest.raises(TimeoutError):
        batch.run(p, root)
    batch.run(p, root, resume=True)
    batch.run(p, root, resume=True)
    budget, pending, rows = scan(p, root)
    assert not pending and budget.calls[name] == 2 and rows[0]["attempt_errors"] == ["TimeoutError"]
    out = tmp_path / "results"
    assert main(["evaluate", "--out", str(root), "--export", str(out)]) == 0
    assert json.loads((out / "leaderboard.json").read_text())["rows"][0]["rank"] is None
    assert "TimeoutError" in (out / "failures.csv").read_text()
    assert json.loads((out / "costs.json").read_text())[name]["budget_debit_usd"] == pytest.approx(0.2)
    folder = next(root.rglob("attempt-0001"))
    replay = tmp_path / "regen"
    assert replay_demo(folder, replay, video_camera="top")["identical"]
    assert (replay / "video.mp4").stat().st_size > 0
    receipt = folder.parent / "result.json"
    original = receipt.read_bytes()
    receipt.write_text("{}")
    with pytest.raises(ValueError, match="modified"):
        scan(p, root)
    receipt.write_bytes(original)
    events = folder / "events.jsonl"
    body = events.read_text()
    events.write_text(body.replace('"operational_s": 0.15', '"operational_s": 999'))
    with pytest.raises(ValueError):
        scan(p, root)
    events.write_text(body)
    (folder.parent / "attempt-0002").mkdir()
    with pytest.raises(ValueError, match="ambiguous"):
        scan(p, root)


def test_short_calibration_with_native_simulator(tmp_path, monkeypatch):
    from deploybench.evaluation import pilot
    from deploybench.evaluation.cli import DEFAULT_SETTINGS, read_settings
    from deploybench.evaluation.experiments import load

    monkeypatch.setenv("MUJOCO_GL", "egl")
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-only")
    name = "gpt-6.3-astra"
    settings = read_settings(DEFAULT_SETTINGS)
    settings["models"][name].pop("min_interval_s")

    def offline(sample, job, folder, budget):
        client = offline_client(sample["models"][name])
        episode(sample, job, folder, budget, client)

    monkeypatch.setattr(pilot, "episode", offline)
    root = tmp_path / "calibration"
    pilot.pilot(root, name, settings)
    report = load(root / "pilot.json")
    assert len(report["rows"]) == 10
    assert sum(r["calls"] for r in report["rows"]) == 30
    assert all(r["fallbacks"] == 0 for r in report["rows"])
    assert report["budget_debit_usd"] == pytest.approx(3.0)
    for row in report["rows"]:
        folder = root / row["task"] / str(row["steps"])
        with np.load(folder / "actions.npz") as trace:
            assert len(trace["action"]) == 80


def test_calibration_matrix_offline(tmp_path, monkeypatch):
    """Rehearse all 30 dispatches and exports with short fixtures and no network."""
    import csv

    from deploybench.evaluation.cli import DEFAULT_SETTINGS, read_settings
    from deploybench.evaluation.design import CALIBRATION_MODELS
    from deploybench.evaluation.export import write
    from deploybench.evaluation.preflight import OfflineClient

    monkeypatch.setenv("MUJOCO_GL", "egl")
    settings = read_settings(DEFAULT_SETTINGS)
    settings.update(profile="calibration")
    opts = settings["models"]
    opts["gpt-6.3-astra"].pop("min_interval_s")
    opts["dream-1"].update(usd_per_call=0)
    opts["molmoact2"].update(gpu_usd_hour=0, server="http://offline.invalid")
    for name in CALIBRATION_MODELS[1:]:
        opts[name].update(max_usd=1, max_calls=10, reserve_usd=0.01)
    plan = design(list(CALIBRATION_MODELS), settings)
    for task in plan["tasks"].values():
        task["seconds"] = 0.15
    root = tmp_path / "synthetic"
    budget, pending, rows = scan(plan, root)
    assert not rows and len(pending) == 30
    for job, parent, _ in pending:
        folder = parent / "attempt-0000"
        folder.mkdir(parents=True)
        row = plan["models"][job["model"]]
        client = OfflineClient(row, plan["agent"]["goals"][job["task"]])
        episode(plan, job, folder, budget, client)
        assert client.calls == 1
    restored, pending, rows = scan(plan, root, recover=True)
    assert restored.calls == budget.calls and budget.calls.total() == 30
    assert not pending and len(rows) == 30
    assert all(r["stop_reason"] == "deadline" and r["charged_s"] == 0.15 and r["useful"] == 0 for r in rows)
    for task in plan["tasks"]:
        # scan rejects different resets within a seed. Also check that the
        # two calibration seeds actually give different starting conditions.
        assert len({r["scene_hash"] for r in rows if r["task"] == task}) == 2
    out = tmp_path / "diagnostics"
    write(plan, rows, out, origin="synthetic")
    assert not list(out.glob("leaderboard*"))
    exported = list(csv.DictReader((out / "per_seed.csv").read_text().splitlines()))
    assert len(exported) == 30
    assert {(r["model"], r["task"], int(r["seed"]), r["scene_hash"]) for r in exported} == {
        (r["model"], r["task"], r["seed"], r["scene_hash"]) for r in rows
    }
    next(root.rglob("recording.json")).write_text("{}")
    with pytest.raises(ValueError, match="recording"):
        scan(plan, root)


def test_astra_box_packing_decisions(tmp_path, monkeypatch):
    """Run two decisions through Inspect and Responses with the SDK replaced at construction."""
    import base64
    import json
    from pathlib import Path

    openai = pytest.importorskip("openai")
    from deploybench.evaluation.cli import read_settings
    from deploybench.evaluation.experiments import load
    from deploybench.evaluation.export import write

    monkeypatch.setenv("MUJOCO_GL", "egl")
    monkeypatch.setenv("OPENAI_API_KEY", "offline-only")
    sdk = Mock()
    monkeypatch.setattr(openai, "OpenAI", Mock(return_value=sdk))
    sdk.responses.create.return_value.model_dump.return_value = {
        "status": "completed",
        "model": "astra-test-revision",
        "output": [
            {"type": "reasoning", "encrypted_content": "private-sentinel"},
            {"type": "function_call", "call_id": "first", "name": "hold", "arguments": "{}"},
        ],
        "usage": {"input_tokens": 2500, "output_tokens": 100, "total_tokens": 2600},
    }
    settings = read_settings(Path("examples/astra-box-packing.yaml"))
    name = "gpt-6.3-astra"
    settings["models"][name].pop("min_interval_s")
    plan = design([name], settings)
    (job,) = plan["jobs"]
    plan["tasks"][job["task"]]["seconds"] = 2.05
    root = tmp_path / "offline"
    budget, pending, _ = scan(plan, root)
    folder = pending[0][1] / "attempt-0000"
    folder.mkdir(parents=True)
    episode(plan, job, folder, budget)
    restored, pending, rows = scan(plan, root, recover=True)
    assert not pending and len(rows) == 1 and rows[0]["telemetry"]["fallback_holds"] == 0
    assert restored.calls[name] == sdk.responses.create.call_count == 2
    assert restored.usd[name] == pytest.approx(0.048)
    assert load(folder / "recording.json") == {"frames": 21, "replay_identical": True}
    with np.load(folder / "actions.npz") as trace:
        assert trace["action"].shape == (41, 16) and trace["action_held"].all()
    for tick, call in zip((0, 40), sdk.responses.create.call_args_list, strict=True):
        request = call.kwargs
        assert request["model"] == name and request["store"] is False
        assert request["reasoning"] == {"effort": "low"} and request["max_output_tokens"] == 512
        assert request["input"][1]["content"][0]["text"] == plan["agent"]["goals"][job["task"]]
        parts = request["input"][-1]["content"]
        path = folder / "decisions" / f"{tick:06d}"
        turn = load(path / "turn.json")
        assert turn["response_model"] == "astra-test-revision"
        assert turn["step"] == json.loads(parts[0]["text"])["step"] == tick
        assert turn["messages"][0]["content"] == parts[0]["text"]
        assert turn["messages"][1]["tool_calls"][0]["function"]["name"] == "hold"
        assert "private-sentinel" not in str(turn) and "offline-only" not in str(turn)
        images = [p["image_url"] for p in parts if p["type"] == "input_image"]
        for camera, url in zip(plan["cameras"], images, strict=True):
            assert (path / f"{camera}.png").read_bytes() == base64.b64decode(url.split(",")[1])
    assert sdk.responses.create.call_args.kwargs["input"][-2]["type"] == "function_call_output"
    report = tmp_path / "report"
    write(plan, rows, report, origin="synthetic")
    assert not list(report.glob("leaderboard*"))
    assert load(report / "costs.json")[name]["usd"] == pytest.approx(0.048)
    image = folder / "decisions/000040/wrist_l.png"
    image.write_bytes(b"changed")
    with pytest.raises(ValueError, match="modified session receipt"):
        scan(plan, root)


def test_preview_astra_seed_three_no_progress_replay(tmp_path, monkeypatch):
    """An arm moving in empty space cannot renew the progress window."""
    import json

    from deploybench.evaluation.experiments import load

    monkeypatch.setenv("MUJOCO_GL", "egl")
    name = "gpt-6.3-astra"
    task = "BoxPacking-v0"
    limits = dict(max_calls=100, max_usd=10)
    plan = design([name], dict(profile="preview", models={name: dict(**limits, reserve_usd=0.1)}, **limits))

    class EmptyMotion:
        def complete(self, messages, **kwargs):
            step = json.loads(messages[-1]["content"][0]["text"])["step"]
            args = dict(x=0.38 if step % 80 else 0.48, y=0.34, z=0.3, qw=0, qx=1, qy=0, qz=0, gripper=-1)
            call = dict(id=f"mock-{step}", type="function", function=dict(name="set_pose", arguments=json.dumps(args)))
            return dict(choices=[dict(message=dict(tool_calls=[call]))], usage=dict(cost=0))

    budget, pending, _ = scan(plan, tmp_path)
    job, parent, _ = next(p for p in pending if p[0] == dict(task=task, model=name, seed=3))
    folder = parent / "attempt-0000"
    folder.mkdir(parents=True)
    episode(plan, job, folder, budget, client=EmptyMotion())
    restored, pending, rows = scan(plan, tmp_path, recover=True)
    assert len(pending) == 29 and restored.calls[name] == 70
    assert rows[0]["stop_reason"] == "no_progress" and rows[0]["actual_s"] == 138.9
    assert rows[0]["charged_s"] == 463 and rows[0]["useful"] == 0
    assert load(folder / "recording.json") == dict(frames=1389, replay_identical=True)
    assert len(list((folder / "decisions").glob("*/turn.json"))) == 70
