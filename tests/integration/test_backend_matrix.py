"""Exercise the public recorder, solver, cameras and replay on each supported mount."""

import json
import os

import numpy as np
import pytest

from deploybench.cli import verify_run
from deploybench.core.registry import _resolve, registered_tasks, spec
from deploybench.core.results import read_run
from deploybench.demonstrations import record_demos, replay_demos
from deploybench.embodiments.catalog import ids_for_task
from deploybench.evaluation.audit_cycle import Audit
from deploybench.tasks.common.runner import HoldController

pytest.importorskip("mujoco")
pytest.importorskip("mink")
pytestmark = [pytest.mark.mujoco, pytest.mark.slow]
PAIRS = [(task, robot) for task in registered_tasks() for robot in ids_for_task(task)]


@pytest.fixture(params=["mujoco", "steel"])
def backend(request):
    if request.param == "steel" and os.environ.get("DEPLOYBENCH_TEST_STEEL") != "1":
        pytest.skip("set DEPLOYBENCH_TEST_STEEL=1 on a CUDA host with the steel extra")
    return request.param


def _verify(path, task, robot, backend):
    assert verify_run(path)[0]
    manifest, _, _ = read_run(path)
    assert (manifest["task_id"], manifest["embodiment"], manifest["backend"]) == (task, robot, backend)
    if backend == "steel":
        assert manifest["hardware"]["sim_device"].startswith("cuda")
    return manifest


@pytest.mark.parametrize("task,robot", PAIRS)
def test_record_expert_and_replay(tmp_path, task, robot, backend):
    args = [task, "--robot", robot, "--backend", backend, "--seconds", "1", "--out", str(tmp_path)]
    assert record_demos.main(args) == 0
    source = tmp_path / "seed00000"
    manifest = _verify(source, task, robot, backend)
    assert manifest["controller"]["name"] != "hold"
    if task == "BoxPacking-v0" and robot != ids_for_task(task)[0]:
        # Defaults are for YAM. Each alternative controller switches to vertical grasps at reset.
        assert manifest["controller"]["config"]["tilt_deg"] == 0
    with np.load(source / "demo.npz") as data:
        assert data["action"].shape == (20, 16)
        assert np.isfinite(data["action"]).all()
        assert not data["action_held"].all()
        assert np.max(np.abs(data["proprio/tcp_pos"] - data["proprio/tcp_pos"][0])) > 1e-4
    cameras = list((source / "frames").iterdir())
    assert len(cameras) == 3  # overhead and both wrists, including the virtual 2F-85 cameras
    for camera in cameras:
        assert len(list(camera.glob("*.jpg"))) == 20
    replay = tmp_path / "replay"
    assert replay_demos.main([str(source), "--out", str(replay), "--no-images"]) == 0
    _verify(replay / source.name, task, robot, backend)


class _CameraAudit(Audit):
    def reset(self, env, obs):
        super().reset(env, obs)
        assert env.scene.cameras
        self.result["camera_std"] = {}
        for camera in env.scene.cameras:
            frame = env.render(camera, 160, 120)
            assert frame.shape == (120, 160, 3) and frame.dtype == np.uint8
            assert frame.std() > 0
            self.result["camera_std"][camera] = round(float(frame.std()), 3)


@pytest.mark.parametrize("task,robot", PAIRS)
def test_hold_cameras_and_contacts(tmp_path, task, robot, backend):
    source = tmp_path / "hold"
    audit = _CameraAudit(HoldController(), source, False)
    _resolve(spec(task).runner)(source, 5, 0, controller=audit, robot=robot, backend=backend)
    audit.finish()
    _verify(source, task, robot, backend)
    stats = audit.result
    assert stats["dt"] * stats["steps"] == pytest.approx(5)
    assert not stats["contacts"]
    (source / "stats.json").write_text(json.dumps(stats, allow_nan=False))
    assert replay_demos.main([str(source), "--out", str(tmp_path / "replay")]) == 0
    _verify(tmp_path / "replay" / source.name, task, robot, backend)


@pytest.mark.parametrize("task,robot", PAIRS)
def test_gym_reset_and_step(task, robot, backend):
    pytest.importorskip("gymnasium")
    from deploybench.integrations.gymnasium import make

    env = make(task, robot=robot, backend=backend, render_mode="rgb_array", episode_s=0.05, allow_development=True)
    try:
        assert env.env.backend_name == backend
        assert env.env.embodiment.id == robot
        obs, _ = env.reset(seed=0)
        assert env.observation_space.contains(obs)
        action = env.hold_action()
        assert env.action_space.contains(action)
        next_obs, reward, terminated, truncated, info = env.step(action)
        assert env.observation_space.contains(next_obs)
        assert np.isfinite(reward) and not terminated and truncated and "events" in info
        frame = env.render()
        assert frame.ndim == 3 and frame.shape[-1] == 3 and frame.std() > 0
        again, _ = env.reset(seed=0)
        for key in obs:
            np.testing.assert_array_equal(again[key], obs[key], err_msg=key)
    finally:
        env.close()


def test_record_rejects_incompatible_robot_before_creating_output(tmp_path):
    with pytest.raises(SystemExit, match="does not support"):
        record_demos.main(["BoxFolding-v0", "--robot", "ur5e_pair_robotiq2f85", "--out", str(tmp_path)])
    assert not list(tmp_path.iterdir())


def test_record_jig_level_selects_its_expert(tmp_path, backend):
    args = ["BoxFolding-v0", "--level", "jig", "--backend", backend, "--seconds", "0.2", "--no-images"]
    assert record_demos.main([*args, "--out", str(tmp_path)]) == 0
    source = tmp_path / "seed00000"
    manifest = _verify(source, "BoxFolding-v0", "aloha_bimanual", backend)
    assert manifest["config"]["jig"]["enabled"]
    assert manifest["controller"]["name"] == "box_folding-jig-expert"
    assert not (source / "frames").exists()
    assert replay_demos.main([str(source), "--out", str(tmp_path / "replay")]) == 0
