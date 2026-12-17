"""Steel demonstration settings must not reach MuJoCo demos or the evaluation experts."""

import pytest

pytest.importorskip("mujoco")
pytest.importorskip("mink")

from deploybench.demonstrations import TASKS, station  # noqa: E402
from deploybench.demonstrations.episode import DemoEpisode  # noqa: E402

pytestmark = pytest.mark.mujoco


def _settings(task, expert):
    if task == "box_packing":
        return [arm.rise_first for arm in expert.arms]
    if task == "box_folding":
        return round(expert._pinch_s, 4)
    return expert.config.squeeze, expert.config.joint_speed_loaded, expert.config.lower_timeout_s


@pytest.mark.parametrize(
    ("task", "default", "steel"),
    [
        ("box_packing", [False, False], [True, True]),
        ("box_folding", 0.085, 0.070),
        ("camshaft", (0.010, 1.35, 6.0), (0.014, 1.2, 2.5)),
    ],
)
def test_tuning_applies_only_to_steel_demonstrations(task, default, steel):
    env, factory = station(task)
    try:
        obs, _ = env.reset(100)
        for backend, demo, expected in (
            ("mujoco", True, default),
            ("steel", False, default),
            ("steel", True, steel),
            ("mujoco", True, default),
        ):
            env.backend_name = backend
            expert = factory()
            expert.demo = DemoEpisode(100, 30) if demo else None
            expert.reset(env, obs)
            assert _settings(task, expert) == expected, (backend, demo)
    finally:
        env.backend_name = "mujoco"
        env.close()


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("backend", ["mujoco", "steel"])
def test_every_demo_expert_resets_on_both_solvers(task, backend):
    if (task, backend) == ("artichoke", "steel"):
        pytest.skip("its planner compiles a Steel world, covered by the CUDA tests")
    env, factory = station(task)
    try:
        obs, _ = env.reset(100)
        env.backend_name = backend
        expert = factory()
        expert.demo = DemoEpisode(100, 30)
        expert.reset(env, obs)
    finally:
        env.backend_name = "mujoco"
        env.close()
