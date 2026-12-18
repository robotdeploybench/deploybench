import numpy as np
import pytest

from deploybench.core.timing import Schedule, Timing
from deploybench.policies.interface import Policy, Stay


class Counter:
    def act(self, obs):
        return obs


def test_delay_quantization_and_no_double_charge():
    clock = Schedule(Counter(), 0.05, Timing("latency_coupled", 100))
    assert [clock.step(i, i) for i in range(7)] == [None, None, 0, None, None, 3, None]
    assert clock.stats(0.35)["operational_s"] == 0.35
    assert clock.stats(0.35)["unapplied"] == 1
    charged = Schedule(Counter(), 0.05, Timing("latency_charged", 100, 2))
    assert [charged.step(i, i) for i in range(4)] == [0, None, 2, None]
    assert charged.stats(0.2)["operational_s"] == pytest.approx(0.4)


def test_stale_commands_dropped():
    clock = Schedule(Counter(), 0.05, Timing("latency_coupled", 51, max_age_ticks=1))
    assert [clock.step(i, i) for i in range(3)] == [None] * 3
    assert clock.stats(0.15)["stale_actions"] == 1


@pytest.mark.parametrize(
    "args",
    [
        ("paused_world", 10),
        ("oops", None),
        ("latency_charged", -1),
        ("latency_coupled", float("inf")),
        ("paused_world", None, 0),
        ("latency_coupled", 0, 1, 0, True),
    ],
)
def test_bad_config(args):
    with pytest.raises(ValueError):
        Timing(*args)


def test_detached_worker_and_chunks():
    with pytest.raises(ValueError):
        Schedule(Counter(), 0.05, Timing("latency_coupled", asynchronous=True))
    from types import SimpleNamespace

    p = Policy(Stay())
    obs = {"time": 0.0, "tcp_pos": np.zeros((1, 3)), "tcp_quat": np.eye(1, 4), "gripper_cmd": np.array([-1])}
    p.reset(SimpleNamespace(arm_names=["a"], action_dim=8), obs)
    schedule = Schedule(p, 0.05, Timing("latency_coupled", asynchronous=True))
    assert schedule.step(0, obs) is None
    schedule.pending.result(timeout=2)
    for i in (1, 2):
        np.testing.assert_array_equal(schedule.step(i, obs), p.client.target)
    schedule.close()
    assert schedule.stats(0.15)["queries"] == 1


def test_charges_follow_declared_schedule_even_if_total_matches():
    from deploybench.core.timing import validate_clock

    schedule = Timing("latency_charged", 100, 2)
    clock = Schedule(Counter(), 0.05, schedule)
    for i in range(4):
        clock.step(i, i)
    end = {"steps": 4, "sim_s": 0.2, "timing": clock.stats(0.2)}
    validate_clock(schedule, end)
    for change in (
        {"charged_s": 0, "operational_s": 0.2},
        {"applied": -1, "waiting_ticks": 5},
        {"queries": 3},
        {"inference_s": float("nan")},
        {"mode": "latency_coupled"},
    ):
        with pytest.raises(ValueError):
            validate_clock(schedule, {**end, "timing": {**end["timing"], **change}})
