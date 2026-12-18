"""Sensitivity probes keep task/control clocks unchanged and use private MuJoCo models."""

from contextlib import closing
from types import SimpleNamespace

import numpy as np
import pytest

from deploybench.analysis.sensitivity import HORIZONS, _configure, _Telemetry
from deploybench.core.fingerprint import fingerprint
from deploybench.core.registry import make

mj = pytest.importorskip("mujoco")
pytest.importorskip("mink")
pytestmark = pytest.mark.mujoco


@pytest.mark.parametrize("task", HORIZONS)
def test_half_step_updates_process_and_backend_before_reset(task):
    original = fingerprint(task)
    with closing(make(task, allow_development=True)) as env:
        model = env.sim.model
        friction = model.geom_friction.copy()
        original_process = env.process
        dt = env.sim.dt
        _configure(env, "half_dt")
        assert env.process is not original_process
        assert model.opt.timestep == env.sim.dt == env.process.dt == dt / 2
        assert env._steps_per_control == env.process._check_every == 20
        np.testing.assert_array_equal(model.geom_friction, friction)
        if task == "ArtichokeLoading-v0":
            assert env.process.release_gate == original_process.release_gate
            assert env.process._settle_check == 2 * original_process._settle_check
            assert env.process._settle_max == 2 * original_process._settle_max
        if task != "BoxFolding-v0":
            assert env.process._settle_steps == 2 * original_process._settle_steps
        obs, _ = env.reset(seed=0)
        telemetry = _Telemetry(env)
        if task == "BoxFolding-v0":
            assert telemetry.reset_s == pytest.approx(0.5)
        telemetry.check(env, obs, 0)
        for tick in range(1, 4):
            obs, *_ = env.step(None)
            telemetry.check(env, obs, tick)
        assert telemetry.steps == 60
        assert env.process.time == pytest.approx(0.15)
        assert env.sim.time() - telemetry.reset_s == pytest.approx(0.15)
        with pytest.raises(RuntimeError, match="clock mismatch"):
            telemetry.check(env, obs, 4)
    assert fingerprint(task) == original


@pytest.mark.parametrize(("variant", "scale"), [("friction_low", 0.8), ("friction_high", 1.2), ("reference", 1)])
def test_friction_changes_only_sliding_terms_and_reaches_contacts(variant, scale):
    model = mj.MjModel.from_xml_string("""
    <mujoco>
      <option timestep=".005"/>
      <worldbody>
        <geom name="floor" type="plane" size="1 1 .1" friction=".8 .1 .01"/>
        <body pos="0 0 .049">
          <freejoint/>
          <geom name="ball" type="sphere" size=".05" friction="1.1 .2 .02"/>
        </body>
      </worldbody>
      <contact>
        <pair geom1="ball" geom2="floor" condim="6" friction=".9 1.3 .2 .02 .03"/>
      </contact>
    </mujoco>
    """)
    env = SimpleNamespace(
        sim=SimpleNamespace(model=model, dt=0.005),
        process=SimpleNamespace(dt=0.005, _check_every=10),
        _steps_per_control=10,
        metadata={"control_hz": 20},
    )
    friction = model.geom_friction.copy()
    friction[:, 0] *= scale
    before = model.dof_frictionloss.copy()
    _configure(env, variant)
    np.testing.assert_allclose(model.geom_friction, friction)
    np.testing.assert_array_equal(model.dof_frictionloss, before)
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    assert data.ncon == 1
    np.testing.assert_allclose(data.contact[0].friction, [0.9 * scale, 1.3 * scale, 0.2, 0.02, 0.03])
    assert model.opt.timestep == 0.005
