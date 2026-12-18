"""Check Newton contact observables against analytic depth and static load."""

import os

import pytest

pytestmark = [
    pytest.mark.mujoco,
    pytest.mark.skipif(os.getenv("DEPLOYBENCH_TEST_STEEL") != "1", reason="requires Steel and CUDA"),
]


def test_solved_contact_metrics():
    import mujoco as mj

    from deploybench.sim.steel_backend import SteelBackend

    model = mj.MjModel.from_xml_string("""
    <mujoco>
      <worldbody>
        <body name="floor"><geom type="plane" size="1 1 .1"/></body>
        <body name="robot/ball" pos="0 0 .098">
          <freejoint/><geom type="sphere" size=".1" mass="2"/>
        </body>
      </worldbody>
    </mujoco>""")
    sim = SteelBackend(model)
    try:
        with pytest.raises(RuntimeError):
            list(sim.contact_metrics())
        sim.step()
        ((pair, depth, force),) = sim.contact_metrics()
        assert pair == ("floor", "robot/ball")
        assert depth == pytest.approx(0.002, abs=1e-6)
        assert force > 0
        sim.step(500)
        ((_, depth, force),) = sim.contact_metrics()
        assert depth < 1e-4
        assert force == pytest.approx(2 * 9.81, rel=0.01)
        sim.reset()
        sim.contacts()
        with pytest.raises(RuntimeError):
            list(sim.contact_metrics())
    finally:
        sim.close()


def test_integrity_probe_measures_steel_collisions():
    from deploybench.evaluation.audit_integrity import SPECS, run_probe

    row = run_probe(SPECS["BoxPacking-v0"], "collide", seed=100, seconds=8, backend="steel")
    assert row["backend"] == "steel"
    assert row["robot_robot_mm"] > 0
    assert row["max_robot_speed"] > 0
    assert not row["bad"] and row["fires"] == 0


@pytest.mark.parametrize(
    "task", ["ArtichokeLoading-v0", "BoxFolding-v0", "BoxPacking-v0", "CamshaftTending-v0", "ScrewSorting-v0"]
)
def test_steel_order_session_and_replay(tmp_path, task):
    from deploybench.core.results import read_run
    from deploybench.evaluation.design import design
    from deploybench.evaluation.session import episode

    plan = design(["dream-1"], dict(profile="preview", backend="steel", preview_task=task, preview_seed=0))
    plan["tasks"][task]["seconds"] = 0.2
    episode(plan, plan["jobs"][0], tmp_path, None)
    manifest, events, _ = read_run(tmp_path)
    assert manifest["backend"] == "steel"
    assert events[-1]["controller_stats"]["scene_hash"]
    assert (tmp_path / "recording.json").is_file()


def test_only_the_loaded_funnel_can_support_a_head(monkeypatch):
    import numpy as np

    from deploybench.evaluation.orders import preview_config
    from deploybench.tasks.artichoke.env import make_env

    env = make_env(backend="steel", task_cfg=preview_config("ArtichokeLoading-v0"))
    try:
        env.reset(seed=0)
        p = env.process
        hole = p.loading_hole
        position = p.hole_positions()[hole] + [0, 0, 0.055 - p.bindings.head_offset[0]]
        p._place(0, position, np.array([1.0, 0.0, 0.0, 0.0]))
        env.sim.step(round(1 / env.sim.dt))
        snap = p.snapshot()
        assert snap.hole_of[0] == hole and env._seat_contact(0, hole)
        assert not env._seat_contact(0, (hole + 1) % env.cfg.geom.n_holes)
        measured = list(env.sim.geom_contact_metrics())
        with monkeypatch.context() as patch:
            patch.setattr(env.sim, "geom_contact_metrics", lambda: ((a, b, d, 0) for a, b, d, _ in measured))
            p._judge(snap, p.time)
            assert p.counts["loaded"] == 0
        p._judge(snap, p.time)
        p._judge(snap, p.time)
        assert p.counts["loaded"] == 1
    finally:
        env.close()


def test_two_handed_lift_keeps_the_board_between_the_jaws():
    from deploybench.core.registry import make
    from deploybench.evaluation.design import ROBOT
    from deploybench.evaluation.orders import preview_config, preview_expert

    task = "BoxFolding-v0"
    env = make(task, robot=ROBOT, backend="steel", task_cfg=preview_config(task), allow_development=True)
    try:
        obs, _ = env.reset(seed=0)
        ctrl = preview_expert(task)
        ctrl.reset(env, obs)
        start = env.process.snapshot().pos.copy()
        for _ in range(160):
            obs, _, _, _, info = env.step(ctrl.act(obs))
            assert not any(e["type"] == "board_penetration" for e in info["events"])
            if ctrl.state == "release":
                break
        snap = env.process.snapshot()
        assert ctrl.state == "release"
        assert start[1] - snap.pos[1] > 0.35
        assert abs(snap.pos[0] - env.cfg.layout.jig_x) < 0.003
        assert abs(snap.pos[1] - env.cfg.layout.jig_y) < 0.003
    finally:
        env.close()


def test_peeler_private_steel_plan_matches_live_transfer():
    import numpy as np

    from deploybench.evaluation.orders import preview_config, preview_expert
    from deploybench.tasks.artichoke.env import make_env

    task = "ArtichokeLoading-v0"
    env = make_env(backend="steel", task_cfg=preview_config(task))
    try:
        obs, _ = env.reset(seed=0)
        expert = preview_expert(task)
        expert.reset(env, obs)
        start = env.sim.integration_state()
        first = expert.act(obs)
        assert expert.stats()["predictor"] == "steel" and first is not None
        assert env.process.time == 0 and env.process.counts["loaded"] == 0
        for name, value in env.sim.integration_state().items():
            np.testing.assert_array_equal(value, start[name])
        private = expert.preview
        assert private.process._seat_contact.__self__ is private
        assert private.process.counts["loaded_upright"] == 1
        obs, *_ = env.step(first)
        while expert.queue:
            obs, *_ = env.step(expert.act(obs))
        assert env.process.time == private.process.time
        assert env.process.counts == private.process.counts
        for name, value in env.sim.integration_state().items():
            np.testing.assert_array_equal(value, private.sim.integration_state()[name])
    finally:
        env.close()


def test_screw_substeps_keep_the_order_clock():
    from deploybench.evaluation.orders import preview_config
    from deploybench.tasks.screw_sorting.env import CONTROL_DT, make_env

    env = make_env(backend="steel", task_cfg=preview_config("ScrewSorting-v0"))
    try:
        env.reset(seed=0)
        assert env.sim.dt == pytest.approx(0.0025)
        assert env.sim.solver.iterations == 24
        assert env.process.time == 0
        assert env.process.active.sum() == 9
        start = env.sim.data.time
        for _ in range(5):
            env.step(None)
        assert env.sim.data.time - start == pytest.approx(5 * CONTROL_DT)
        assert env.process.time == pytest.approx(5 * CONTROL_DT)
    finally:
        env.close()


def test_integrity_cli_uses_steel_for_probes_and_thin_surfaces(tmp_path):
    import json

    from deploybench.evaluation.audit_integrity import main

    path = tmp_path / "integrity.json"
    options = ["--tasks", "ScrewSorting-v0", "--backend", "steel", "--probes", "idle", "tunnel"]
    assert main([*options, "--seconds", "0.2", "--json", str(path)]) == 0
    result = json.loads(path.read_text())
    (idle,) = result["rows"]
    (tunnel,) = result["tunnel"]
    assert result["backend"] == idle["backend"] == tunnel["backend"] == "steel"
    assert not idle["bad"] and not idle["fires"]
    assert tunnel["dt"] == pytest.approx(0.0025)
    assert tunnel["fixtures"] and not any(f["ambiguous"] for f in tunnel["fixtures"])
    assert any(f["crosses_from_m_s"] for f in tunnel["fixtures"])
