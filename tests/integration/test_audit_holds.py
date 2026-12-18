"""Physical hold probes. The closed batch rotates continuously at 2.20 s per hole.

The tilted control isolates one right-hand grasp. Compare its payment with and without
the release gate over the same 30 seconds. A released expert placement is a positive control.
"""

import pytest

pytest.importorskip("mujoco")
pytest.importorskip("mink")

pytestmark = [pytest.mark.mujoco, pytest.mark.slow]

from deploybench.evaluation import audit_integrity as audit  # noqa: E402

ART = audit.SPECS["ArtichokeLoading-v0"]


def test_without_the_gate_a_held_head_is_paid_once_despite_repeated_presentations():
    row = audit.run_probe(ART, "hold_tilt", seed=100, seconds=30.0, release_gate_s=0)
    assert row["extra"]["hold_steps"] > 100
    assert row["fires"] == 1, row["events"]
    assert row["held_fires"] == row["fires"]  # the robot touches the head at every payment
    assert row["extra"].get("upright_of_fires", 0) == 0  # none is upright: orientation is not required
    assert row["extra"]["picks"] <= 2 and not row["bad"]


@pytest.mark.parametrize("probe", ["hold", "hold_tilt", "hold_edge"])
def test_the_default_judge_refuses_every_held_payment(probe):
    row = audit.run_probe(ART, probe, seed=100, seconds=30.0)  # no override: the task's own 0.25 s gate
    assert row["fires"] == 0 and row["held_fires"] == 0
    assert row["release_gate_s"] is None


def test_the_default_judge_counts_the_refused_holes():
    row = audit.run_probe(ART, "hold_tilt", seed=100, seconds=30.0)
    assert row["extra"]["gate_refused"] >= 10


def test_a_head_held_well_above_the_plate_is_not_paid():
    """Negative control: the judge only accepts a head centre within 5 cm above the plate."""
    row = audit.run_probe(ART, "hold_high", seed=100, seconds=30.0)
    assert row["extra"]["hold_steps"] > 100
    # nothing is paid while the head is held. With the 5 ms physics the grip sometimes loses the head and a head that
    # drops into a hole is a legitimate load (seed 100: 2 fires, none touched, main: 0), so a few fires are allowed
    assert row["held_fires"] == 0 and row["fires"] <= 3


def test_the_gate_keeps_the_expert_paid_for_released_heads():
    plain = audit.run_probe(ART, "expert", seed=100, seconds=30.0, release_gate_s=0)
    gated = audit.run_probe(ART, "expert", seed=100, seconds=30.0)  # the default judge
    assert plain["fires"] >= 1 and gated["fires"] >= 1
    assert gated["held_fires"] == 0
    # the expert does not react to the judge, so the same session is judged twice: the gate only moves events
    assert gated["fires"] + gated["extra"].get("gate_refused", 0) == plain["fires"]
    assert plain["held_fires"] <= plain["fires"] - gated["fires"]


def test_a_box_held_in_the_carton_is_not_packed():
    row = audit.run_probe(audit.SPECS["BoxPacking-v0"], "hold", seed=100, seconds=12.0)
    assert row["extra"]["frozen"] >= 1
    assert row["fires"] == row["held_fires"] == 0


@pytest.mark.parametrize("task_id", ["ScrewSorting-v0"])
def test_a_screw_that_is_held_is_not_sorted(task_id):
    row = audit.run_probe(audit.SPECS[task_id], "hold", seed=100, seconds=14.0)
    assert row["extra"]["frozen"] >= 1
    assert row["fires"] == 0


def test_the_hold_probe_exists_only_where_it_is_defined():
    assert audit.make_probe(audit.SPECS["BoxPacking-v0"], "hold_tilt", 0) is None
