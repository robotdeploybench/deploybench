"""A recorded demo replayed from its actions reproduces the session (``deploybench.tasks._replay``)."""

import json
import shutil

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("mink")

pytestmark = [pytest.mark.mujoco, pytest.mark.slow]
TASK = "ArtichokeLoading-v0"


def test_replay_reproduces_the_demo_and_renders_other_cameras(tmp_path):
    from PIL import Image

    from deploybench.cli import verify_run
    from deploybench.scripts import record_demos, replay_demos

    assert record_demos.main([TASK, "--out", str(tmp_path / "demo"), "--seconds", "6", "--no-images"]) == 0
    source = tmp_path / "demo" / "seed00000"
    args = [str(source), "--out", str(tmp_path / "replay"), "--cameras", "top,robot/left/wrist_cam", "--size", "96x72"]
    assert replay_demos.main(args) == 0  # 0: every replay is identical to its source
    replay = tmp_path / "replay" / "seed00000"
    report = json.loads((replay / "replay.json").read_text())
    assert report["identical"] and report["exact_actions"] and report["steps"] == [120, 120]
    assert report["events"][0] > 1, "the source session must contain events, or the comparison checks little"
    frames = sorted((replay / "frames" / "top").glob("*.jpg"))
    assert len(frames) == 120 and (replay / "frames" / "robot_left_wrist_cam").is_dir()
    with Image.open(frames[-1]) as image:
        assert image.size == (96, 72)
    assert verify_run(replay)[0]  # a replay is a normal run
    manifest = json.loads((replay / "manifest.json").read_text())
    assert manifest["controller"]["kind"] == "replay"
    assert manifest["controller"]["config"]["source_run_id"] == report["source_run_id"]
    with np.load(source / "demo.npz") as a, np.load(replay / "demo.npz") as b:
        assert set(a.files) == set(b.files)  # the expert's labels travel with the replay


class _HoldsEveryThirdStep:
    """The expert, except that every third step it returns None (hold the joint targets)."""

    kind = "scripted"

    def __init__(self):
        from deploybench.tasks.artichoke.expert import make_expert

        self.inner, self.step = make_expert(), 0

    @property
    def state(self):
        return self.inner.state

    def reset(self, env, obs):
        self.step = 0
        self.inner.reset(env, obs)

    def act(self, obs):
        action = self.inner.act(obs)
        self.step += 1
        return None if self.step % 3 == 0 else action


def test_replay_holds_where_the_controller_held_and_flags_rounded_actions(tmp_path):
    from deploybench.tasks._demos import DemoRecorder
    from deploybench.tasks._replay import replay_demo
    from deploybench.tasks.artichoke.session import run_session

    source = tmp_path / "demo"
    recorder = DemoRecorder(_HoldsEveryThirdStep(), source)
    run_session(source, seconds=4.0, seed=1, controller=recorder)
    recorder.save()
    with np.load(source / "demo.npz") as data:
        arrays = {k: data[k] for k in data.files}
    assert arrays["action_held"].sum() == 26
    assert replay_demo(source, tmp_path / "replay", cameras=())["identical"]

    # a demo as recorded before actions were kept exactly: single precision, no hold mask
    rounded = tmp_path / "rounded"
    rounded.mkdir()
    for name in ("manifest.json", "events.jsonl", "summary.json"):
        shutil.copy(source / name, rounded / name)
    del arrays["action_held"]
    np.savez_compressed(rounded / "demo.npz", **{**arrays, "action": arrays["action"].astype(np.float32)})
    report = replay_demo(rounded, tmp_path / "replay_rounded", cameras=())
    assert not report["exact_actions"] and not report["identical"] and report["first_different_step"] == 1
