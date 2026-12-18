"""Native policy sweeps without weights or a simulator."""

import json
from contextlib import nullcontext
from unittest.mock import Mock

import pytest

from deploybench.cli import main
from deploybench.core.fingerprint import fingerprint
from deploybench.core.registry import _resolve, registered_tasks, spec
from deploybench.evaluation.cli import DEFAULT_SETTINGS
from deploybench.evaluation.experiments import load
from deploybench.policies import session
from deploybench.policies.pi05 import runner

pytest.importorskip("yaml")


def test_default_sweep(capsys):
    names = ["molmoact2", "pi05", "groot", "dream1"]
    assert main(["eval", *names, "--dry-run"]) == 0
    plans = json.loads(capsys.readouterr().out)
    assert [p["cmd"] for p in plans] == names
    for plan in plans:
        assert plan["seeds"] == list(range(20))
        assert list(plan["prompts"]) == registered_tasks()
        assert plan["seconds"] == 180
        assert plan["out"] == "runs"
    assert plans[0]["horizon"] == 10
    assert "horizon" not in plans[-1]


@pytest.mark.parametrize(
    "change",
    [{"seeds": []}, {"seeds": [0, 0]}, {"seconds": 0}, {"prompts": {}}, {"policies": {"pi05": {"horizon": 21}}}],
)
def test_invalid_plan_before_loading(change, tmp_path):
    settings = load(DEFAULT_SETTINGS)
    settings["inference"].update(change)
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(settings))
    with pytest.raises(SystemExit) as exc:
        main(["eval", "pi05", "--settings", str(path), "--dry-run"])
    assert exc.value.code == 2


@pytest.mark.parametrize("stop", [False, True])
def test_verified_scores_and_model_reuse(monkeypatch, tmp_path, stop):
    cfg = load(DEFAULT_SETTINGS)["inference"]
    cfg.update(out=str(tmp_path), seconds=1, seeds=[3, 0], save_video="top")
    cfg["policies"]["pi05"]["horizon"] = 4
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"inference": cfg}))
    model = Mock()
    loader = Mock(return_value=nullcontext(model))
    monkeypatch.setattr(runner, "load_model", loader)
    monkeypatch.setenv("MUJOCO_GL", "egl")

    def simulate(a, create_controller):
        if stop and a.seed == 0:
            return True
        ctrl = create_controller(a, None, None)
        assert ctrl.prompt == cfg["prompts"][a.task]
        assert ctrl.horizon == 4 and a.video_camera
        events = [{"type": "batch", "n": 10, "t": 0}, {"type": "session_end", "sim_s": 1}]
        ids = dict(task_id=a.task, run_id=str(a.seed))
        manifest = dict(**ids, task_fingerprint=fingerprint(a.task), protocol={"seed": a.seed})
        summary = dict(**ids, **_resolve(spec(a.task).summarizer)(events))
        a.out.mkdir()
        (a.out / "events.jsonl").write_text("\n".join(map(json.dumps, events)))
        (a.out / "manifest.json").write_text(json.dumps(manifest))
        (a.out / "summary.json").write_text(json.dumps(summary))

    monkeypatch.setattr(session, "run_session", simulate)
    assert main(["eval", "pi05", "--settings", str(path)]) == (130 if stop else 0)
    loader.assert_called_once()
    (root,) = tmp_path.glob("pi05-*")
    assert json.loads((root / "config.json").read_text())["horizon"] == 4
    scores = json.loads((root / "scores.json").read_text())
    if stop:
        assert list(scores) == registered_tasks()[:1]
        assert scores[registered_tasks()[0]]["n_sessions"] == 1
        return
    assert [call.args[0] for call in model.reset.call_args_list] == [3, 0] * len(registered_tasks())
    assert list(scores) == registered_tasks()
    for task, result in scores.items():
        assert result["n_sessions"] == 2
        assert result == json.loads((root / task / "scores.json").read_text())
        assert (root / task / "seed-3" / "summary.json").exists()
    assert scores["CamshaftTending-v0"]["loaded_per_min"]["mean"] is None


def test_failed_model_start_does_not_create_run(monkeypatch, tmp_path):
    cfg = load(DEFAULT_SETTINGS)["inference"]
    out = tmp_path / "runs"
    cfg["out"] = str(out)
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"inference": cfg}))
    monkeypatch.setattr(runner, "load_model", Mock(side_effect=RuntimeError("model startup failed")))
    with pytest.raises(SystemExit) as exc:
        main(["eval", "pi05", "--settings", str(path)])
    assert exc.value.code == 2
    assert not out.exists()


def test_custom_g05_plan(tmp_path, monkeypatch, capsys):
    from deploybench.policies import CHECKPOINTS, load_policy

    path = tmp_path / "g05.yaml"
    path.write_text("checkpoint: example/compatible-g05\nnum_steps: 7\nhorizon: 4\n")
    monkeypatch.setitem(CHECKPOINTS, "g05", load_policy(path))
    assert main(["eval", "g05", "--dry-run"]) == 0
    (plan,) = json.loads(capsys.readouterr().out)
    assert plan["checkpoint"] == "example/compatible-g05"
    assert plan["revision"] == "main"
    assert (plan["num_steps"], plan["horizon"]) == (7, 4)
