"""Check the order of physics and judging without a robot or a simulator."""

from types import SimpleNamespace

import numpy as np
import pytest

from deploybench.tasks.common.process import BatchProcess


class RecordingBatch(BatchProcess):
    def _checks(self):
        self.emit(self.time)


@pytest.mark.parametrize("order_mode", [False, True])
def test_batch_checks_each_boundary_once(order_mode):
    events = []
    backend = SimpleNamespace(dt=0.025, step=lambda n: events.append("step"))
    bindings = SimpleNamespace(bodies=(), park_slots=())
    process = RecordingBatch(SimpleNamespace(order_mode=order_mode), backend, bindings, events.append)
    process._init_state(np.random.default_rng(0))
    for _ in range(4):
        process.physics_step()
    expected = [0.0, "step", "step", 0.05, "step", "step"]
    if order_mode:
        expected.append(0.1)
    assert events == expected
    assert process.time == 0.1
