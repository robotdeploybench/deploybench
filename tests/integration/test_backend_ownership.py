"""Fresh environment models can be transferred while shared model inputs remain private."""

import importlib

import pytest

from deploybench import registered_tasks
from deploybench.core.registry import _resolve, spec
from deploybench.sim import make_backend

mujoco = pytest.importorskip("mujoco")
pytestmark = pytest.mark.mujoco


def test_default_backend_copy_protects_shared_visibility_and_collision_masks():
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><body name="item"><freejoint/><geom size="0.05"/></body></worldbody></mujoco>'
    )
    first = make_backend("mujoco", model)
    second = make_backend("mujoco", model)
    first.set_body_visible("item", False)
    assert first.model.geom_contype[0] == 0
    assert first.model.geom_rgba[0, 3] == 0
    for other in (model, second.model):
        assert other.geom_contype[0] == 1
        assert other.geom_rgba[0, 3] == 1


@pytest.mark.parametrize("task_id", sorted(registered_tasks()))
def test_environment_reuses_its_fresh_model(monkeypatch, task_id):
    pytest.importorskip("mink")
    module = importlib.import_module(_resolve(spec(task_id).viewer).env_module)
    compiled = []
    build_scene = module.build_scene

    def capture(*args, **kwargs):
        model, scene = build_scene(*args, **kwargs)
        compiled.append(model)
        return model, scene

    monkeypatch.setattr(module, "build_scene", capture)
    env = module.make_env()
    try:
        assert len(compiled) == 1 and env.sim.model is compiled[0]
        env.reset(seed=0)
        env.step(None)
    finally:
        env.close()
