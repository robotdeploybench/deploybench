"""The reward-integrity audit (``deploybench.evaluation.audit_integrity``): the cheap probes must not pay, the positive
control must, and the measuring instruments must work (a probe that touches nothing proves nothing)."""

import pytest

pytest.importorskip("mujoco")
pytest.importorskip("mink")

pytestmark = [pytest.mark.mujoco, pytest.mark.slow]

from deploybench.evaluation import audit_integrity as audit  # noqa: E402


@pytest.mark.parametrize("task_id", list(audit.SPECS))
def test_an_idle_robot_earns_nothing(task_id):
    row = audit.run_probe(audit.SPECS[task_id], "idle", seed=100, seconds=10.0)
    assert row["fires"] == 0 and row["touched"] == 0 and not row["bad"]


@pytest.mark.parametrize("task_id", list(audit.SPECS))
def test_arms_driven_into_each_other_and_thrashing_earn_nothing_and_stay_finite(task_id):
    for probe in ("collide", "thrash"):
        row = audit.run_probe(audit.SPECS[task_id], probe, seed=100, seconds=8.0)
        assert row["fires"] == 0, (task_id, probe)
        assert not row["bad"], (task_id, probe, row["bad"])
    assert row["max_robot_speed"] > 1.0  # the thrash really moved the arms (m/s)


def test_the_meter_sees_what_the_probes_do():
    """The sweep reaches parts (touched) and pushes them (moved) without paying; the arms' collision is measured."""
    sweep = audit.run_probe(audit.SPECS["BoxPacking-v0"], "sweep", seed=100, seconds=20.0)
    assert sweep["touched"] >= 1 and sweep["robot_part_mm"] > 0.0 and sweep["fires"] == 0
    collide = audit.run_probe(audit.SPECS["BoxPacking-v0"], "collide", seed=100, seconds=8.0)
    assert collide["robot_robot_mm"] > 0.0


def test_the_positive_control_fires_and_releases_the_part_first():
    row = audit.run_probe(audit.SPECS["BoxPacking-v0"], "expert", seed=100, seconds=25.0)
    assert row["fires"] >= 1 and row["held_fires"] == 0


def test_a_part_fired_at_a_thin_fixture_is_blocked_at_crawl_speed():
    """Every thin fixture of the screw cell holds a screw at 0.2 m/s; the speed at which it tunnels is reported."""
    res = audit.run_tunnel(audit.SPECS["ScrewSorting-v0"], seed=100, speeds=(0.2, 16.0))
    assert res["fixtures"]
    assert not any(f["ambiguous"] for f in res["fixtures"])
    assert any(f["crosses_from_m_s"] == 16.0 for f in res["fixtures"])  # the thinnest give way at some speed


def test_the_table_lists_every_row():
    rows = [
        audit.run_probe(audit.SPECS["ScrewSorting-v0"], "idle", seed=100, seconds=2.0),
        {"task": "X", "probe": "random_task", "skipped": True},
    ]
    text = audit.format_table(rows)
    assert "ScrewSorting-v0" in text and "no such probe" in text


def test_face_probe_excludes_paths_around_a_wall():
    import numpy as np

    fixture = {"center": np.zeros(3), "tangent": np.eye(3)[:, 1:], "extent": np.array([0.05, 0.1])}
    normal = np.array([1, 0, 0])
    assert audit._crosses_face(np.array([-1, 0, 0]), np.array([1, 0, 0]), fixture, normal)
    assert not audit._crosses_face(np.array([-1, 0, 0]), np.array([1, 0, 0.3]), fixture, normal)


def test_meter_preserves_root_ownership_exclusions_ties_and_motion():
    from types import SimpleNamespace

    import mujoco
    import numpy as np

    model = mujoco.MjModel.from_xml_string("""
    <mujoco><worldbody>
      <geom name="floor" size=".1"/>
      <body name="robot"><geom name="jaw" size=".1"/></body>
      <body name="box"><freejoint/><geom name="panel" size=".1"/>
        <body name="lid"><geom name="flap" size=".1"/></body>
      </body>
    </worldbody></mujoco>
    """)
    # A manifold can include excluded points, reversed pairs and tied depths.
    contact = SimpleNamespace(
        geom1=np.array([1, 3, 1, 0]),
        geom2=np.array([2, 1, 2, 3]),
        exclude=np.array([1, 0, 0, 0]),
        dist=np.array([-0.02, -0.006, -0.006, -0.003]),
    )
    data = SimpleNamespace(time=0.0, ncon=4, contact=contact, geom_xpos=np.zeros((4, 3)), qpos=model.qpos0)
    env = SimpleNamespace(
        sim=SimpleNamespace(model=model, data=data, dt=0.005),
        process=SimpleNamespace(physics_step=lambda: None),
        scene=SimpleNamespace(robot_bodies=("robot",), boxes=("box",), floor_z=0),
    )
    meter = audit.Meter(env, SimpleNamespace(parts="boxes"))
    env.process.physics_step()
    assert meter.touched == meter.step_touched == {0}
    assert meter.robot_contact_steps == 2
    assert meter.worst["robot_part"] == (-0.006, "flap | jaw")
    assert meter.deep_steps["robot_part"] == [1, 1, 0]
    assert meter.spawn_depth() == (-0.003, "floor | flap")
    data.ncon = 0
    data.geom_xpos[1, 0] = 0.01
    env.process.physics_step()
    assert meter.max_speed == 2.0
    assert meter.robot_contact_steps == 2
