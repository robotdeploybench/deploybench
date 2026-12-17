import json
from types import SimpleNamespace

import pytest

from deploybench.demonstrations import cli
from deploybench.demonstrations.checkpoint import workspace


def test_resume_after_interrupted_episode(tmp_path, monkeypatch):
    env = SimpleNamespace(sim=SimpleNamespace(dt=0.005), close=lambda: None)
    monkeypatch.setattr(cli, "station", lambda *a, **kw: (env, object))
    calls = []

    def rollout(task, env, expert, seed, *args, **kwargs):
        calls.append(seed)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return dict(seed=seed, frames=3, successes=1, attempts=1, end="terminal")

    monkeypatch.setattr(cli, "rollout", rollout)
    args = SimpleNamespace(
        task="box_folding",
        command="validate",
        seeds=range(100, 103),
        fps=30,
        hours=10,
        timeout=600,
        out=tmp_path,
        motion="raw",
        backend="mujoco",
        mistake_probability=0.1,
        pause_probability=0.4,
    )
    with pytest.raises(KeyboardInterrupt):
        cli.run(args)
    work = tmp_path / ".box_folding.inprogress"
    assert (work / "000000/record.json").is_file()
    (work / ".partial/unfinished.mp4").write_bytes(b"bad")
    with pytest.raises(ValueError, match="different settings"):
        cli.run(SimpleNamespace(**(vars(args) | {"fps": 20})))
    cli.run(args)
    cli.run(args)
    assert calls == [100, 101, 101, 102]
    root = tmp_path / args.task
    assert not work.exists()
    assert [json.loads(line)["seed"] for line in (root / "episodes.jsonl").read_text().splitlines()] == [100, 101, 102]
    assert json.loads((root / "summary.json").read_text())["frames"] == 9


def test_exclusive_lock_and_protect_existing(tmp_path):
    root = tmp_path / "camshaft"
    with pytest.raises(BlockingIOError), workspace(root, {}), workspace(root, {}):
        pytest.fail("second writer should never enter")
    root.mkdir()
    with pytest.raises(FileExistsError), workspace(root, {}):
        pytest.fail("unmanaged directory should never be modified")
