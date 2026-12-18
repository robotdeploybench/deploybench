"""ArtichokeLoading-v0 env on MuJoCo: reset, action contract, robot control, machine schedule, cameras and
determinism."""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("MUJOCO_GL", "egl")  # headless rendering; must precede the first mujoco import
pytest.importorskip("mujoco")
pytest.importorskip("mink")

import numpy as np  # noqa: E402

from deploybench.tasks.artichoke.env import CONTROL_DT, ArtichokeLoadingEnv, make_env  # noqa: E402

pytestmark = [pytest.mark.mujoco]


@pytest.fixture(scope="module")
def env():
    e = make_env()
    yield e
    e.close()


def _steps(seconds: float) -> int:
    return round(seconds / CONTROL_DT)


def test_reset_puts_the_robot_at_rest_without_contacts(env):
    obs, info = env.reset(seed=0)
    assert info["robot_contacts"] == [] and info["seed"] == 0
    assert obs["time"] == 0.0 and obs["plate_moving"] and obs["loading_hole"] == 0
    assert obs["tcp_pos"].shape == (len(env.arm_names), 3) and np.all(obs["gripper_cmd"] == -1.0)
    assert obs["artichoke_active"].sum() >= 0.85 * env.cfg.artichoke.pile_init


def test_action_shape_is_validated(env):
    env.reset(seed=0)
    hold = env.hold_action()
    assert hold.shape == (env.action_dim,) == (8 * len(env.arm_names),)
    for bad in (hold[:-1], np.append(hold, -1.0), np.tile(hold, 2)):
        with pytest.raises(ValueError, match="action must have shape"):
            env.step(bad)
    assert env.process.time == 0.0  # a rejected action does not advance the machine


def test_none_action_holds_the_joint_targets(env):
    obs, _ = env.reset(seed=0)
    p0 = obs["tcp_pos"].copy()
    for _ in range(_steps(2.0)):
        obs, *_ = env.step(None)
    np.testing.assert_allclose(obs["tcp_pos"], p0, atol=1e-6)


def test_hold_action_keeps_the_tcp_still(env):
    obs, _ = env.reset(seed=0)
    p0 = obs["tcp_pos"].copy()
    for _ in range(_steps(2.0)):
        obs, *_ = env.step(env.hold_action())
    assert np.abs(obs["tcp_pos"] - p0).max() < 2e-3


def test_tcp_target_moves_the_tool(env):
    obs, _ = env.reset(seed=0)
    p0 = obs["tcp_pos"][0].copy()
    action = env.hold_action()
    action[:3] += (0.05, 0.04, -0.05)  # towards the slot, sideways and down: clear of the machine
    for _ in range(_steps(1.0)):
        obs, *_ = env.step(action)
    tcp = obs["tcp_pos"][0]
    assert np.linalg.norm(tcp - action[:3]) < 0.01, f"TCP {tcp} vs target {action[:3]}"
    assert np.linalg.norm(tcp - p0) > 0.06


@pytest.mark.parametrize("seed", range(10))  # the public seeds
def test_the_whole_batch_starts_within_reach(env, seed):
    env.reset(seed=seed)
    snap, active = env.process.snapshot(), env.process.active
    assert active.sum() == snap.in_pile.sum() == env.cfg.artichoke.pile_init
    assert (snap.local[active, 0] >= env.cfg.artichoke.pile_min_front_x).all()


def test_continuous_machine_judges_on_schedule_and_never_waits(env):
    """First hole leaves its sector at 1.10 s, then one every 2.20 s, whatever the robot does."""
    obs, _ = env.reset(seed=0)
    holes, rewards = [], 0.0
    for _ in range(_steps(4.5)):
        obs, reward, terminated, truncated, info = env.step(None)
        holes += [e for e in info["events"] if e["type"] == "hole"]
        rewards += reward
        assert not terminated and not truncated  # no horizon, no implicit reset
    assert obs["time"] == pytest.approx(4.5)
    np.testing.assert_allclose([e["t"] for e in holes], [1.10, 3.30], atol=1e-9)
    assert [e["result"] for e in holes] == ["missed"] * 2 and rewards == 0.0  # nobody loads
    assert [e["hole"] for e in holes] == [0, 15]  # the plate turns one pitch per index


@pytest.mark.slow  # the first offscreen context costs ~3 s
def test_every_camera_renders(env):
    env.reset(seed=0)
    assert env.scene.cameras
    for cam in env.scene.cameras:
        img = env.render(cam, 160, 120)
        assert img.shape == (120, 160, 3) and img.dtype == np.uint8
        assert img.std() > 10, f"camera {cam} renders a flat image"
    w, h = env.render_size
    assert env.render().shape == (h, w, 3)


def test_wrist_cameras_are_listed_and_move_with_their_own_arm(env):
    env.reset(seed=0)
    left, right = "robot/left/wrist_cam", "robot/right/wrist_cam"
    assert {left, right} <= set(env.scene.cameras)
    assert env.scene.camera_res[left] == env.scene.camera_res[right] == (1280, 720)
    model, data = env.sim.model, env.sim.data
    ids = [model.camera(name).id for name in (left, right)]
    assert all(model.cam_bodyid[index] != 0 for index in ids)
    before = data.cam_xpos[ids].copy()
    joint = "robot/left/joint1"
    try:
        env.sim.set_joint_state(joint, env.sim.joint_position(joint) + 0.05)
        env.render(left, 160, 90)  # forward kinematics updates the body-mounted sensor
        assert np.linalg.norm(data.cam_xpos[ids[0]] - before[0]) > 1e-5
        np.testing.assert_allclose(data.cam_xpos[ids[1]], before[1], atol=1e-12)
    finally:
        env.reset(seed=0)


def _scripted_run(e: ArtichokeLoadingEnv, seed: int) -> tuple[list[dict], np.ndarray, np.ndarray, np.ndarray]:
    """3 s of a fixed action sequence: the arm circles in front of the slot and toggles the gripper."""
    e.reset(seed=seed)
    base = e.hold_action()
    events = []
    for i in range(_steps(3.0)):
        a = base.copy()
        a[:3] += 0.04 * np.array([np.sin(0.3 * i), np.cos(0.3 * i) - 1.0, -0.5])
        a[7] = 1.0 if (i // 15) % 2 else -1.0
        obs, _, _, _, info = e.step(a)
        events += info["events"]
    return events, obs["artichoke_pos"], obs["artichoke_quat"], obs["robot_qpos"]


def _assert_same(a, b) -> None:
    assert a[0] == b[0]
    for x, y in zip(a[1:], b[1:], strict=True):
        np.testing.assert_array_equal(x, y)


@pytest.mark.slow
def test_same_seed_same_actions_same_session():
    """Two envs, same seed and actions: identical events and artichoke poses, bit for bit (CPU)."""
    runs = []
    for _ in range(2):
        e = make_env()
        runs.append(_scripted_run(e, seed=7))
        e.close()
    assert any(ev["type"] == "hole" for ev in runs[0][0])
    _assert_same(runs[0], runs[1])


@pytest.mark.slow
def test_reset_twice_same_seed_same_session():
    e = make_env()
    try:
        first = _scripted_run(e, seed=7)
        second = _scripted_run(e, seed=7)
    finally:
        e.close()
    _assert_same(first, second)


def test_different_seeds_give_different_heaps(env):
    heaps = []
    for seed in (0, 1):
        obs, _ = env.reset(seed=seed)
        snap = env.process.snapshot()
        assert np.all(snap.in_pile[obs["artichoke_active"]])  # both heaps rest in the tray
        heaps.append(obs["artichoke_pos"])
    assert np.abs(heaps[0] - heaps[1]).max() > 0.05


def test_taper_centres_inclined_heads_and_recesses_the_lower_half(env):
    """Drop every batch shape from the same tilt. No robot, guide or weld holds it down."""
    from deploybench.tasks.artichoke.dynamics import HEAD_CENTRE_FRAC, _quat_z_axis

    env.reset(seed=0)
    p = env.process
    n = env.cfg.artichoke.pile_init
    holes = p.hole_positions()
    half = np.deg2rad(15) / 2
    quat = np.array([np.cos(half), np.sin(half), 0.0, 0.0])
    for i in range(n):
        centre = holes[i] + [0.0, 0.0, 0.055]
        p._place(i, centre - p.bindings.head_offset[i] * _quat_z_axis(quat), quat)
    env.sim.step(round(1 / env.sim.dt))
    snap = p.snapshot()
    np.testing.assert_array_equal(snap.hole_of[:n], np.arange(n))
    vertical = _quat_z_axis(snap.quat[:n])[:, 2]
    assert np.all(vertical > np.cos(np.deg2rad(10)))
    # Measure the part of the head axis below the plate, excluding the stem.
    height = (np.array(p.bindings.length[:n]) - p.bindings.head_offset[:n]) / (1 - HEAD_CENTRE_FRAC)
    inserted = HEAD_CENTRE_FRAC + (holes[:n, 2] - snap.head[:n, 2]) / (height * vertical)
    assert np.all((inserted > 0.40) & (inserted < 0.85)), inserted


def test_initial_heap_and_redrops_enter_simulation_clear_of_obstacles(env, monkeypatch):
    import mujoco

    p, backend = env.process, env.sim
    place, step = p._place, backend.step
    pending = set()
    scratch = mujoco.MjData(backend.model)
    n_released = 0

    def mark(i, pos, quat):
        nonlocal n_released
        place(i, pos, quat)
        pending.add(p.bindings.bodies[i])
        n_released += 1

    def check(n=1):
        if pending:
            # Forward only the scratch data so this diagnostic cannot affect settling.
            m = backend.model
            scratch.qpos[:] = backend.data.qpos
            mujoco.mj_forward(m, scratch)
            for c in scratch.contact:
                names = {m.body(m.geom_bodyid[g]).name for g in c.geom}
                assert not (names & pending) or c.dist >= 0, (names, c.dist)
            pending.clear()
        step(n)

    monkeypatch.setattr(p, "_place", mark)
    monkeypatch.setattr(backend, "step", check)
    for seed in range(10):
        env.reset(seed=seed)
    assert n_released > 10 * env.cfg.artichoke.pile_init and not pending


def test_private_planner_tick_matches_public_step(env):
    from deploybench.tasks.artichoke.planner import make_expert

    obs, _ = env.reset(seed=0)
    expert = make_expert()
    expert.reset(env, obs)
    preview = expert._begin(env)
    # Cross the first judging deadline, with a moving TCP on both paths.
    action = env.hold_action()
    action[0] += 0.03
    events = []
    for _ in range(_steps(1.2)):
        obs, _, _, _, info = env.step(action)
        assert preview._advance(action) == info["events"]
        events.extend(info["events"])
        private = preview._robot_obs()
        assert "hole_occupancy" in obs and "hole_occupancy" not in private
        for name, value in private.items():
            np.testing.assert_array_equal(value, obs[name])
        np.testing.assert_array_equal(preview.sim.data.qpos, env.sim.data.qpos)
    assert any(e["type"] == "hole" for e in events)
