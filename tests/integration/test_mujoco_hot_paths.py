"""Cached addresses, native substeps and vector contact fields must preserve observable state."""

import numpy as np
import pytest

mj = pytest.importorskip("mujoco")
from deploybench.sim.mujoco_backend import MujocoBackend  # noqa: E402

pytestmark = pytest.mark.mujoco


@pytest.fixture
def sim():
    model = mj.MjModel.from_xml_string("""
    <mujoco>
      <worldbody>
        <camera name="cam" pos="0 0 3"/>
        <geom type="plane" size="2 2 .1"/>
        <body name="cube" pos="0 0 .08">
          <freejoint/><geom type="box" size=".1 .1 .1"/>
        </body>
        <body name="arm" pos="1 0 1">
          <joint name="a"/><joint name="b" axis="1 0 0"/><geom size=".1"/>
        </body>
      </worldbody>
      <actuator>
        <position joint="a" kp="4" kv="2"/>
        <velocity joint="a" kv="2"/>
        <motor joint="a"/>
      </actuator>
    </mujoco>""")
    backend = MujocoBackend(model)
    try:
        yield backend
    finally:
        backend.close()


def test_selection_order_and_isolation(sim):
    bodies = ["cube", "arm", "cube"]
    p, q = sim.body_poses(bodies)
    np.testing.assert_array_equal(p[:, 0], [0, 1, 0])
    p.fill(5)
    q.fill(5)
    assert sim.body_poses(bodies)[0][0, 0] == 0
    assert sim.body_poses(bodies)[1][0, 0] == 1
    bodies[0] = "arm"
    assert sim.body_poses(bodies)[0][0, 0] == 1
    assert sim.body_poses([])[0].shape == (0, 3)
    joints = ["a", "b", "a"]
    sim.set_joint_state("a", 0.25)
    sim.robot_joint_positions(joints).fill(1.0)
    np.testing.assert_array_equal(sim.robot_joint_positions(joints), [0.25, 0, 0.25])
    joints.pop()
    sim.set_joint_state("b", -0.5)
    np.testing.assert_array_equal(sim.robot_joint_positions(joints[::-1]), [-0.5, 0.25])
    assert sim.robot_joint_positions([]).shape == (0,)
    for _ in range(2):
        with pytest.raises(KeyError):
            sim.body_poses(["absent"])
        with pytest.raises(KeyError):
            sim.robot_joint_positions(["absent"])


def test_servo_selection_and_live_gains(sim):
    sim.data.ctrl[:] = 7
    sim.drive_joint("a", 0.5, 0.25)
    np.testing.assert_array_equal(sim.data.ctrl, [0.625, 0.25, 7])
    sim.model.actuator_gainprm[0, 0] = 8
    sim.set_robot_joint_targets(["a"], np.array([0.25]))
    np.testing.assert_array_equal(sim.data.ctrl, [0.125, 0.25, 7])
    with pytest.raises(KeyError):
        sim.drive_joint("b", 0.1)


def test_native_substeps_and_contacts(sim):
    assert sim.data.ncon >= 2
    assert sim.contacts() == [("cube", "world")]
    sim.data.contact[0].exclude = 1
    assert sim.contacts() == [("cube", "world")]
    sim.data.contact.exclude[:] = 1
    assert sim.contacts() == []
    sim.reset()
    sim.step(0)
    sim.step(-1)
    assert sim.time() == 0.0
    ref = MujocoBackend(sim.model)
    for n in (1, 7, 11):
        sim.step(n)
        for _ in range(n):
            ref.step()
        assert sim.time() == ref.time()
        np.testing.assert_array_equal(sim.data.qpos, ref.data.qpos)
        np.testing.assert_array_equal(sim.data.qvel, ref.data.qvel)
        np.testing.assert_array_equal(sim.body_poses(["cube"])[0], ref.body_poses(["cube"])[0])
        assert sim.contacts() == ref.contacts()
    sim.set_body_pose("cube", np.array([0, 0, 1]), np.array([1, 0, 0, 0]))
    assert not sim.contacts()


def test_rgb_frames_do_not_alias(sim):
    first = sim.render("cam", 96, 64)
    saved = first.copy()
    sim.step(10)
    second = sim.render("cam", 96, 64)
    assert first.flags.c_contiguous and first.dtype == np.uint8
    assert not np.shares_memory(first, second)
    second.fill(123)
    np.testing.assert_array_equal(first, saved)
