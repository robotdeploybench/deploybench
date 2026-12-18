"""Slat targets and wrap order at every physics step on a conveyor with empty racks."""

from types import SimpleNamespace

import numpy as np
import pytest

from deploybench.tasks.camshaft.config import PACE_LEVELS, SIM_DT, CamshaftTaskConfig
from deploybench.tasks.camshaft.dynamics import ProcessBindings, TendingProcess


@pytest.mark.parametrize("period", PACE_LEVELS.values())
def test_every_drive_target_matches_the_original_schedule_through_wrap(period):
    cfg = CamshaftTaskConfig()
    cfg.line.period_s = period
    line = cfg.conveyor
    joints = tuple(f"slat{i}" for i in range(line.n_carriers))
    bindings = ProcessBindings(
        carrier_joints=joints,
        parts=(),
        journal_r=(),
        end_pos=(),
        end_neg=(),
        conveyor_pos=(0.0, 0.0, 0.0),
        conveyor_yaw=0.0,
        rack_pos=(),
        rack_yaw=(),
        park_slots=(),
    )
    calls = []
    backend = SimpleNamespace(
        dt=SIM_DT,
        body_poses=lambda names: (np.empty((0, 3)), np.empty((0, 4))),
        drive_joint=lambda *args: calls.append(("drive", *args)),
        set_joint_state=lambda *args: calls.append(("wrap", *args)),
        step=lambda n: calls.append(("step", n)),
    )
    events = []
    process = TendingProcess(cfg, backend, bindings, events.append)
    wrap_step = round(period / SIM_DT)
    for step in range(wrap_step + 2):
        t = round(step * SIM_DT, 9)
        travel = np.arange(len(joints)) * line.pitch + cfg.speed * t + 1e-9
        targets = travel % line.loop
        expected = [("drive", name, float(q), cfg.speed) for name, q in zip(joints, targets, strict=True)]
        if step == wrap_step:
            expected.insert(0, ("wrap", joints[-1], float(targets[-1]), cfg.speed))
        calls.clear()
        process.physics_step()
        assert calls == [*expected, ("step", 1)]
    assert [event["result"] for event in events] == ["missed"]
