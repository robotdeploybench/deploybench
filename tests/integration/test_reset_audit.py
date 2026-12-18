"""Reset audit of the four tasks on the reference robot.

What ``env.reset(seed)`` does (identical in every task env):

1. ``events`` of the previous session are dropped;
2. ``MujocoBackend.reset``: every body the backend hid is shown again (model fields restored, ``xfrc_applied``
   zeroed), then ``mj_resetData`` (time, qpos, qvel, warm start, ctrl, applied forces) and ``mj_forward``;
3. the robot joints are teleported to the scene's rest pose, the IK targets and gripper commands restart from it
   (open);
4. ``process.reset(default_rng(seed))``: process counters and timers restart, the RNG is re-seeded, every pool body is
   parked (hidden, neutralised in a parking spot), the initial scene (heap, racks, box, carton) is resampled from the
   seed and settled with the machine held still, bodies that settled outside the intended place are parked again.

What it hides (and the tests below pin): hidden bodies stay in the model but leave rendering and collision, with their
weight cancelled by ``xfrc_applied``; spills, drops and residual bodies are cleared simply because every body goes back
to the pool before the new scene is placed; ``info["events"]`` carries only events of the reset itself.

The reset is a canonical reset: a teleport with a modelled cost, not physical recovery.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

os.environ.setdefault("MUJOCO_GL", "egl")  # headless rendering; must precede the first mujoco import
mujoco = pytest.importorskip("mujoco")
pytest.importorskip("mink")

from _state_probe import TASKS, env_state, make_env, obs_digest, pool_bodies  # noqa: E402

from deploybench.tasks.common.runner import make_controller  # noqa: E402

pytestmark = [pytest.mark.mujoco]
STEPS = 160  # 8 s of simulated time


# These tests spill three loose pool bodies. The folding task has one articulated blank.
@pytest.fixture(params=sorted(TASKS.keys() - {"BoxFolding-v0"}), ids=lambda t: t.split("-")[0])
def env(request):
    e = make_env(request.param)
    yield e
    e.close()


def _drive(env, steps: int, controller: str = "random") -> None:
    """Dirty the session: random TCP walks and gripper flips, parts get pushed around."""
    ctrl = make_controller(controller)
    obs, _ = env.reset(seed=3)
    ctrl.reset(env, obs)
    for _ in range(steps):
        obs, *_ = env.step(ctrl.act(obs))


def _spill_on_the_floor(env) -> None:
    """Put two active pool bodies on the floor and one far outside, as a bad grasp would."""
    bodies = pool_bodies(env)
    active = np.flatnonzero(env.process.active)
    assert len(active) >= 3
    for k, (x, y, z) in zip(active[:3], [(0.3, 0.9, 0.05), (-0.6, 0.4, 0.02), (4.0, 4.0, 0.5)], strict=True):
        env.sim.set_body_pose(bodies[k], np.array([x, y, z]), np.array([1.0, 0.0, 0.0, 0.0]))


def _chain(env, steps: int = 20) -> list[str]:
    """Hold the rest pose with a gripper flip for a few steps and digest every observation."""
    base = env.hold_action()
    out = []
    for i in range(steps):
        a = base.copy().reshape(-1, 8)
        a[:, 7] = 1.0 if (i // 5) % 2 else -1.0
        obs, *_ = env.step(a.reshape(-1))
        out.append(obs_digest(obs))
    return out


def _visible_free_speed(env) -> float:
    m, d = env.sim.model, env.sim.data
    return max(
        [0.0]
        + [
            float(np.abs(d.qvel[m.jnt_dofadr[j] : m.jnt_dofadr[j] + 6]).max())
            for j in range(m.njnt)
            if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE and m.jnt_bodyid[j] not in env.sim._hidden
        ]
    )


def test_reset_puts_the_robot_at_rest_with_a_clean_clock(env, monkeypatch):
    _drive(env, 40)
    # Settling can require more than one pass when the peeler redrops unreachable heads.
    # The physics clock must account for exactly these steps, with no prior session time.
    steps = 0
    original = env.sim.step

    def count_steps(n=1):
        nonlocal steps
        steps += n
        original(n)

    monkeypatch.setattr(env.sim, "step", count_steps)
    obs, info = env.reset(seed=5)
    assert obs["time"] == 0.0 and env.process.time == 0.0  # session clock; sim.time() also holds the settle time
    assert steps > 0 and env.sim.time() == pytest.approx(steps * env.sim.dt)
    assert info["seed"] == 5
    assert env._events == []
    if env.task_id == "ArtichokeLoading-v0":
        assert info["events"] == [{"type": "batch", "t": 0.0, "n": env.cfg.artichoke.pile_init}]
    else:
        assert info["events"] == []
    assert info["robot_contacts"] == []
    # joints at the rest pose (held by the servos while the scene settles) and at standstill
    for joint, q in env.scene.robot_rest.items():
        assert env.sim.joint_position(joint) == pytest.approx(q, abs=1e-8)
        assert abs(env.sim.joint_velocity(joint)) < 1e-8
    # commands restart from the pose, grippers open
    np.testing.assert_array_equal(env._gripper_cmd, -1.0)
    np.testing.assert_allclose(env._q_cmd, env.sim.robot_joint_positions(env.robot_joints), atol=1e-8)


@pytest.mark.parametrize("seed", [0, 1, 5])
def test_reset_settles_visible_bodies_to_a_standstill(env, seed):
    """Measured: the residual speed of the settled scene (m/s, rad/s) is far below 0.01."""
    env.reset(seed=seed)
    assert _visible_free_speed(env) < 0.1


@pytest.mark.parametrize("seed", [4, 5, 102, 104, 108, 300, 307])
def test_artichoke_reset_leaves_the_heap_asleep(seed):
    """RTB-2.5.1 finding, fixed: the 0.75 s settle left parts of the heap rolling (up to ~10 rad/s, seed 5); the
    reset now keeps stepping, with a higher sleep tolerance, until the heap is quiet (seeds above needed up to 1700
    steps of the old physics or never settled)."""
    e = make_env("ArtichokeLoading-v0")
    try:
        e.reset(seed=seed)
        assert _visible_free_speed(e) < 1e-3
    finally:
        e.close()


@pytest.mark.slow
def test_reset_after_a_dirty_session_equals_a_fresh_env(env):
    """No state leaks through a reset: MjData, edited model fields, backend, process and RNG equal a new env's."""
    fresh = make_env(env.task_id)
    try:
        fresh.reset(seed=5)
        want = env_state(fresh)
        want_chain = _chain(fresh)
        _drive(env, STEPS)
        _spill_on_the_floor(env)
        env.step(None)
        assert env_state(env) != want  # the session really did change things
        env.reset(seed=5)
        assert env_state(env) == want
        assert _chain(env) == want_chain  # and so does the dynamics that follow (warm start, contacts, solver)
    finally:
        fresh.close()


@pytest.mark.slow
def test_reset_clears_spills_drops_and_residual_bodies(env):
    _drive(env, STEPS)
    _spill_on_the_floor(env)
    for _ in range(40):  # let the process see them (recycle delays are seconds; a reset must not wait for them)
        env.step(None)
    env.reset(seed=5)
    p, sim = env.process, env.sim
    bodies = pool_bodies(env)
    pos, _ = sim.body_poses(bodies)
    parked = ~p.active
    assert all(not sim.body_visible(b) for b, k in zip(bodies, parked, strict=True) if k)  # pool bodies are hidden
    assert all(sim.body_visible(b) for b, k in zip(bodies, parked, strict=True) if not k)
    # nothing of the spill is left: no body in play near the places it was put, none far outside the cell
    for spot in ((0.3, 0.9, 0.05), (-0.6, 0.4, 0.02), (4.0, 4.0, 0.5)):
        assert np.linalg.norm(pos[p.active] - np.array(spot), axis=1).min() > 0.05
    assert np.all(np.abs(pos[p.active][:, :2]) < 2.0)
    # a hidden body neither collides nor falls: weight cancelled
    for b, k in zip(bodies, parked, strict=True):
        if k:
            bid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_BODY, b)
            assert sim.model.geom_contype[sim.model.body_geomadr[bid]] == 0
            assert abs(sim.data.xfrc_applied[bid, 2]) > 0
    ids = {mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_BODY, b) for b, k in zip(bodies, parked, strict=True) if k}
    assert ids <= set(sim._hidden)  # (BoxPacking also hides its carton body while it is away)


def test_consecutive_resets_leave_nothing_behind(env):
    """reset(1), reset(2), reset(1), reset(None) in one process: the state is a function of the seed alone."""
    states = {}
    for seed in (1, 2, 1, None, 0, 2):
        obs, info = env.reset(seed=seed)
        s = env_state(env)
        key = 0 if seed is None else seed
        assert info["seed"] == key
        if key in states:
            assert s == states[key]["state"]
            assert obs_digest(obs) == states[key]["obs"]
        states[key] = {"state": s, "obs": obs_digest(obs)}
    assert states[1]["state"]["data"]["qpos"] != states[2]["state"]["data"]["qpos"]  # the seed does matter


def test_reset_after_steps_does_not_inherit_events_or_time(env):
    env.reset(seed=1)
    _chain(env, 10)
    assert env.process.time > 0.0
    _, info = env.reset(seed=1)
    assert env.process.time == 0.0  # the settle time is not session time
    assert all(e.get("t", 0.0) == 0.0 for e in info["events"])
    assert env._events == []


def test_re_dropped_head_wakes_and_falls_before_the_session():
    """Seed 1 formerly started with a sleeping head suspended above the pile."""
    e = make_env("ArtichokeLoading-v0")
    try:
        e.reset(seed=1)
        sim = e.sim
        snap = e.process.snapshot()
        assert snap.in_pile.sum() == 10
        assert snap.head[snap.in_pile, 2].max() < 0.20
        # Lift a resting, sleeping head into free space, as the reset re-drop does.
        names = e.process.bindings.bodies[:10]
        name = next(n for n in names if sim.data.body_awake[sim.model.body(n).id] == 0)
        pos, quat = sim.body_poses([name])
        lifted = pos[0] + np.array([0.0, 0.0, 1.0])
        sim.set_body_pose(name, lifted, quat[0])
        sim.step(10)
        assert sim.body_poses([name])[0][0, 2] < lifted[2] - 0.01
    finally:
        e.close()
