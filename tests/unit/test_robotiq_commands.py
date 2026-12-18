"""Calibration bounds for privileged controllers, independent of the simulator."""

import numpy as np
import pytest

from deploybench.tasks.common import robotiq


def test_linkage_is_monotone_and_saturates_at_the_actuator_limits():
    commands = [robotiq.command(float(gap)) for gap in np.linspace(0, 0.085, 101)]
    assert np.all(np.diff(commands) < 0)
    assert robotiq.command(-0.012) == 1
    assert robotiq.command(0.095) == -1
    assert robotiq.command(0.04439) == pytest.approx(0.0)
    assert robotiq.command(0.01679) == pytest.approx(0.6)
