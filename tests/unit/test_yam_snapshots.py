"""YAM Open Track weight integrity and in-process Inspect transport without CUDA."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from deploybench.evaluation.cli import read_settings
from deploybench.evaluation.design import design
from deploybench.policies import InvalidCommand
from deploybench.policies.molmoact2.local import CAMERAS, SPEC, LocalMolmo, check_normalization
from deploybench.policies.open_track.snapshots import SNAPSHOTS, snapshot, verify


def test_pinned_files(tmp_path, monkeypatch):
    assert set(SNAPSHOTS) == {"molmoact2", "pi05", "groot", "lingbot", "g05"}
    for spec in SNAPSHOTS.values():
        assert len(bytes.fromhex(spec["revision"])) == 20
        assert any(size > 10**9 for size, _ in spec["files"].values())
        assert all(len(bytes.fromhex(checksum)) in (20, 32) for _, checksum in spec["files"].values())
    monkeypatch.setenv("DEPLOYBENCH_CHECKPOINTS", str(tmp_path))
    with pytest.raises(ValueError, match="missing"):
        snapshot("molmoact2")
    files = {"a.py": [3, hashlib.sha1(b"blob 3\0abc").hexdigest()], "model": [3, hashlib.sha256(b"xyz").hexdigest()]}
    (tmp_path / "a.py").write_bytes(b"abc")
    (tmp_path / "model").write_bytes(b"xyz")
    verify(tmp_path, files)
    (tmp_path / "model").write_bytes(b"zyx")
    with pytest.raises(ValueError, match="checksum"):
        verify(tmp_path, files)
    (tmp_path / "extra.py").touch()
    with pytest.raises(ValueError, match="unexpected"):
        verify(tmp_path, files)


def test_open_track_profile():
    cfg = read_settings(Path("calibration/molmoact2"))
    p = design(["molmoact2"], cfg)
    row = p["models"]["molmoact2"]
    assert row["checkpoint"] == SPEC["checkpoint"]
    assert row["options"]["revision"] == SPEC["revision"]
    assert row["norm_tag"] == "yam_dual_molmoact2"
    assert "server" not in row["blockers"] and "license" in row["blockers"]
    assert p["seeds"] == [0, 1, 3] and not p["budget_warnings"]
    opt = cfg["models"]["molmoact2"]
    for k, v in (("server", "http://localhost"), ("revision", "main"), ("hz", 20), ("chunk_ticks", 30)):
        with pytest.raises(ValueError):
            design(["molmoact2"], dict(cfg, models={"molmoact2": {**opt, k: v}}))


def test_local_inputs_and_actions(tmp_path):
    def predict(images, state, goal, *, num_steps):
        assert list(images) == ["video.overhead", "video.wrist_l", "video.wrist_r"]
        assert [x[0, 0, 0] for x in images.values()] == [0, 1, 2]
        assert state.dtype == np.float32 and goal == "sort" and num_steps == 10
        a = np.tile(state, (30, 1))
        a[:, 6::7] = [-0.05, 1.05]
        return a

    client = LocalMolmo.__new__(LocalMolmo)
    client.model = SimpleNamespace(predict=predict)
    payload = {k: np.full((224, 224, 3), i, dtype=np.uint8) for i, k in enumerate(CAMERAS)}
    payload.update(state=np.linspace(0, 1, 14), instruction="sort", num_steps=10)
    reply = client("local://molmoact2/act", payload, 120)
    assert reply["control_hz"] == 30 and reply["revision"] == SPEC["revision"]
    np.testing.assert_allclose(reply["actions"][0, 6::7], [0, 1])
    np.testing.assert_allclose(reply["actions"][0, 7:13], payload["state"][7:13])
    with pytest.raises(ValueError):
        client("", dict(payload, state=np.ones(14) * 2), 120)
    with pytest.raises(ValueError):
        client("", dict(payload, top_cam=np.zeros((224, 224))), 120)
    client.model.predict = lambda *a, **kw: np.zeros((29, 14))
    with pytest.raises(InvalidCommand):
        client("", payload, 120)
    (tmp_path / "norm_stats.json").write_text(
        json.dumps({"metadata_by_tag": {"yam_dual_molmoact2": {}}, "norm_mode": "q01_q99"})
    )
    with pytest.raises(ValueError):
        check_normalization(tmp_path)


def test_yam_cli_offline_and_download(tmp_path, monkeypatch, capsys):
    import sys
    from unittest.mock import Mock

    from deploybench.cli import main
    from deploybench.policies.open_track.snapshots import location

    monkeypatch.setenv("DEPLOYBENCH_CHECKPOINTS", str(tmp_path))
    spec = dict(SPEC, files={"weights": [3, hashlib.sha256(b"xyz").hexdigest()]})
    monkeypatch.setitem(SNAPSHOTS, "molmoact2", spec)
    directory = location("molmoact2")
    directory.mkdir(parents=True)
    (directory / "weights").write_bytes(b"xyz")
    hub = Mock()
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    assert main(["yam", "verify", "molmoact2"]) == 0
    assert json.loads(capsys.readouterr().out)["bytes"] == 3
    hub.snapshot_download.assert_not_called()
    assert main(["yam", "download", "molmoact2"]) == 0
    hub.snapshot_download.assert_called_once_with(
        SPEC["checkpoint"], revision=SPEC["revision"], cache_dir=tmp_path / "molmoact2", max_workers=5
    )


def test_local_batch_loads_once_and_resets_per_episode(tmp_path, monkeypatch):
    from unittest.mock import Mock, call

    from deploybench.evaluation import batch
    from deploybench.policies.molmoact2 import local

    cfg = read_settings(Path("calibration/molmoact2"))
    plan = design(["molmoact2"], cfg)
    plan["models"]["molmoact2"]["blockers"] = []
    plan["software"]["git"]["dirty"] = False
    jobs = [(job, None, []) for job in plan["jobs"] if job["model"] == "molmoact2"]
    rows = [dict(model="expert", task=t, session_units_per_min=1) for t in plan["tasks"]]
    monkeypatch.setattr(batch, "scan", lambda *a, **kw: (None, jobs, rows))
    monkeypatch.setattr(batch, "controls", lambda *a, **kw: {})
    attempt = Mock(return_value={})
    monkeypatch.setattr(batch, "_attempt", attempt)
    factory = Mock()
    monkeypatch.setattr(local, "LocalMolmo", factory)
    batch.run(plan, tmp_path)
    factory.assert_called_once_with()
    assert attempt.call_count == len(jobs) == 15
    assert all(c.args[-1] is factory.return_value for c in attempt.call_args_list)
    assert factory.return_value.reset.call_args_list == [call(job["seed"]) for job, _, _ in jobs]


@pytest.mark.parametrize(
    ("name", "key", "steps", "ticks"),
    [
        ("pi0.5", "pi05", 30, 20),
        ("gr00t-n1.7", "groot", 16, 11),
        ("lingbot-vla-v2-6b", "lingbot", 30, 20),
        ("g0.5", "g05", 32, 21),
    ],
)
def test_local_yam_profiles(name, key, steps, ticks, monkeypatch, tmp_path):
    from unittest.mock import Mock

    from deploybench.embodiments.yam import at_20hz
    from deploybench.policies.open_track.local import Client

    monkeypatch.setenv("DEPLOYBENCH_CHECKPOINTS", str(tmp_path))
    monkeypatch.setenv("DEPLOYBENCH_YAM_ENV", str(tmp_path))
    cfg = read_settings(Path(f"calibration/{key}"))
    p = design([name], cfg)
    row = p["models"][name]
    assert not p["budget_warnings"]
    assert row["native_steps"] == steps and row["chunk_ticks"] == ticks
    assert row["checkpoint"] == SNAPSHOTS[key]["checkpoint"]
    assert row["options"]["revision"] == SNAPSHOTS[key]["revision"]
    assert set(row["auxiliary"]) == ({key, "base"} if key == "groot" else {key})
    assert {
        "license",
        f"install {key} worker",
        f"run deploybench yam assets {key}",
        f"run deploybench yam download {key}",
    } <= set(row["blockers"])
    for k, v in (("revision", "main"), ("server", "https://example.org"), ("hz", 20), ("chunk_ticks", ticks + 1)):
        with pytest.raises(ValueError):
            design([name], dict(cfg, models={name: {**cfg["models"][name], k: v}}))
    pipe = Mock()
    raw = np.zeros((steps, 14), dtype=np.float32)
    raw[:, 6], raw[:, 13] = -0.1, 1.3
    raw[:, 0] = np.arange(steps)
    pipe.recv.side_effect = ["reset", raw, raw[:-1], np.full_like(raw, np.nan)]
    client = Client(name, pipe)
    client.reset(8)
    pipe.send.assert_called_once_with(("reset", 8))
    reply = client("local", {}, 20)
    assert reply["model"] == row["checkpoint"] and reply["revision"] == row["options"]["revision"]
    commands = at_20hz(reply["actions"], reply["control_hz"])
    assert commands.shape == (ticks, 14)
    assert commands[-1, 0] == steps - 1
    assert commands[-1, 6::7].tolist() == [1, -1]
    for _ in range(2):
        with pytest.raises(InvalidCommand):
            client("local", {}, 20)
    pipe.poll.return_value = False
    with pytest.raises(TimeoutError):
        client("local", {}, 20)


def test_worker_runtime_routes(tmp_path, monkeypatch):
    import sys
    from unittest.mock import Mock

    from deploybench.runtimes.workers import open_track as yam_worker

    for key, cls in [("pi05", "Pi05"), ("groot", "Groot"), ("lingbot", "LingBot"), ("g05", "G05")]:
        factory = Mock()
        monkeypatch.setitem(
            sys.modules, f"colosseum_policy_server.yam_{key}", SimpleNamespace(**{cls + "YAMRuntime": factory})
        )
        with monkeypatch.context() as patch:
            patch.setattr(sys, "path", list(sys.path))
            extra = [tmp_path / "base"] if key == "groot" else []
            assert (
                yam_worker.load(key, tmp_path, tmp_path / key, tmp_path / "processor", *extra) is factory.return_value
            )
        args, kwargs = factory.call_args
        assert args[0] == (
            tmp_path / key / "checkpoints/global_step_40000/hf_ckpt" if key == "lingbot" else tmp_path / key
        )
        if key == "pi05":
            assert args[1] == tmp_path / "processor" and kwargs["num_steps"] == 10
        else:
            assert kwargs["processor"] == tmp_path / "processor"
        if key == "groot":
            assert kwargs["base_model"] == tmp_path / "base"


def test_local_worker_setup_pins_and_reports(tmp_path, monkeypatch):
    from deploybench.evaluation.report import _validate
    from deploybench.runtimes import open_track as yam_setup

    calls = []

    def run(args, **kwargs):
        calls.append(args)
        assert kwargs["check"] and kwargs["env"]["GIT_LFS_SKIP_SMUDGE"] == "1"
        if args[1] == "venv":
            args[-1].mkdir()
            (args[-1] / "pyvenv.cfg").touch()

    monkeypatch.setattr(yam_setup, "subprocess", SimpleNamespace(run=run))
    yam_setup.install("pi05", tmp_path)
    yam_setup.install("groot", tmp_path)
    assert [a[1] for a in calls] == ["venv", "pip", "pip"]
    assert calls[-1][-1] == calls[1][-1]
    assert any(str(arg).startswith("lerobot @ git+") for arg in calls[1])
    cfg = read_settings(Path("calibration/g05"))
    plan = design(["g0.5"], cfg)
    assert plan["models"]["g0.5"]["worker"] == yam_setup.worker_spec("g05")
    plan["ready_models"] = ["g0.5"]  # Simulate a reviewed cohort for the offline report.
    _validate(plan, design(["molmoact2"], dict(profile="preview")), False)


@pytest.mark.parametrize("model", ["molmoact2", "pi05", "g05"])
def test_infer_prepares_selected_profile(model, monkeypatch):
    from unittest.mock import Mock

    from deploybench.evaluation import preflight
    from deploybench.policies.open_track import local, snapshots
    from deploybench.runtimes import open_track as setup

    install, auxiliary, snapshot, check = (Mock() for _ in range(4))
    monkeypatch.setattr(setup, "install", install)
    monkeypatch.setattr(local, "auxiliary", auxiliary)
    monkeypatch.setattr(snapshots, "snapshot", snapshot)
    monkeypatch.setattr(preflight, "run_local_checks", check)
    snapshots.run(SimpleNamespace(action="infer", model=model))
    snapshot.assert_called_once_with(model, download=True)
    check.assert_called_once_with(Path(f"calibration/{model}"))
    if model == "molmoact2":
        install.assert_not_called()
        auxiliary.assert_not_called()
    else:
        install.assert_called_once_with(model, setup.runtime_root())
        auxiliary.assert_called_once_with(model, download=True)


def test_published_preview_profile():
    cfg = read_settings(Path(__file__).resolve().parents[2] / "configs/yam5.yaml")
    plan = design(list(cfg["models"]), cfg)
    assert plan["version"] == "deploybench.yam/9"
    assert len(plan["jobs"]) == 180 and not plan["ready_models"]
    local = {m["checkpoint"] for m in plan["models"].values() if m["options"].get("transport") == "local"}
    assert local == {spec["checkpoint"] for spec in SNAPSHOTS.values()}
    for name in ("gemini-4-neon", "grok-4.7", "claude-fable-5.2"):
        assert plan["models"][name]["options"]["max_tokens"] == 8192


def test_check_selects_one_local_model(monkeypatch):
    from deploybench.cli import main
    from deploybench.evaluation import preflight

    calls = []
    monkeypatch.setattr(preflight, "run_local_checks", lambda settings, model: calls.append((settings, model)))
    assert main(["yam", "check"]) == 0
    assert main(["yam", "check", "--model", "g0.5"]) == 0
    assert main(["yam", "check", "--settings", "private.yaml"]) == 0
    assert calls == [
        (Path("configs/yam5.yaml"), "molmoact2"),
        (Path("configs/yam5.yaml"), "g0.5"),
        (Path("private.yaml"), None),
    ]
