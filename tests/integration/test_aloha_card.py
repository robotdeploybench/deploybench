"""The ``aloha_bimanual`` card (two ViperX 300 6DOF arms, Menagerie ``aloha/``): build, tool frame, grippers, IK, TCP-pose actions.

The card is catalogued apart from ``embodiments.ids()`` (it brings its own table, so it cannot stand on the generic
robot station every station task's tests iterate over); these tests are the ones ``test_embodiments`` runs on the others.
"""

from __future__ import annotations

import math
import os
import warnings

import numpy as np
import pytest

os.environ.setdefault("MUJOCO_GL", "egl")
mujoco = pytest.importorskip("mujoco")
pytest.importorskip("mink")

from deploybench.embodiments import build, catalog  # noqa: E402
from deploybench.embodiments.menagerie import model_path  # noqa: E402
from deploybench.sim.ik import ArmIK  # noqa: E402
from deploybench.tasks.common.control import heading_frame, quat_conj, quat_mul  # noqa: E402

pytestmark = pytest.mark.mujoco

ID = "aloha_bimanual"
OPEN, CLOSED = 0.037, 0.002


@pytest.fixture(scope="module")
def emb():
    return catalog.get(ID)


@pytest.fixture(scope="module")
def robot(emb):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return build.robot_spec(emb).compile()


def test_the_card_is_reachable_by_get_but_not_listed_for_the_station_tasks():
    assert ID not in catalog.ids() and ID in catalog.workcell_ids()
    with pytest.raises(KeyError, match="aloha_bimanual"):
        catalog.get("no_such_card")


def test_card_compiles_alone_with_both_arms_facing_each_other(emb, robot):
    m = robot
    assert m.nkey == 0 and m.nlight == 0 and m.nu == 14
    d = mujoco.MjData(m)
    for j, v in build.home_qpos(emb).items():
        d.qpos[m.jnt_qposadr[m.joint(j).id]] = v
    mujoco.mj_forward(m, d)
    left, right = d.body("left/base_link").xpos, d.body("right/base_link").xpos
    assert right[0] - left[0] == pytest.approx(0.938) and left[2] == pytest.approx(0.02)
    for arm in emb.arms:
        assert set(arm.joints) <= {m.joint(m.actuator_trnid[i, 0]).name for i in range(m.nu)}
        assert len(arm.joints) == 6 and m.actuator(arm.gripper_actuator).id >= 0 and m.site(arm.tcp_site).id >= 0
    assert d.site("left/tcp").xpos[0] < 0 < d.site("right/tcp").xpos[0], "the tools point towards each other"


def test_licence_is_the_one_in_the_menagerie_folder(emb):
    text = model_path("aloha/LICENSE", emb.menagerie_commit).read_text()
    assert emb.license == "BSD-3-Clause" and "Redistribution and use" in text and "Neither the name" in text


def _scene(emb):
    spec = mujoco.MjSpec()
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3.0, 3.0, 0.1])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        build.attach_robot(spec, emb)
        return spec.compile()


def test_tool_frame_is_centred_between_the_pads_and_the_fingers_open_and_close(emb):
    m, p = _scene(emb), emb.prefix
    d = mujoco.MjData(m)
    for j, v in build.home_qpos(emb).items():
        d.qpos[m.jnt_qposadr[m.joint(p + j).id]] = v
    for i in range(m.nu):
        name = m.actuator(i).name.removeprefix(p)
        j = name if name in build.home_qpos(emb) else None
        if j is not None and name.endswith("gripper") is False:
            d.ctrl[i] = build.home_qpos(emb)[j]
    for arm in emb.arms:
        d.ctrl[m.actuator(p + arm.gripper_actuator).id] = OPEN
    mujoco.mj_forward(m, d)
    for _ in range(600):
        mujoco.mj_step(m, d)
    gaps = {}
    for arm in emb.arms:
        a, b = ([p + g for g in side] for side in emb.extra["pads"][arm.name])
        sid = m.site(p + arm.tcp_site).id
        R, o = d.site_xmat[sid].reshape(3, 3), d.site_xpos[sid]
        pa = R.T @ (np.mean([d.geom(g).xpos for g in a], axis=0) - o)
        pb = R.T @ (np.mean([d.geom(g).xpos for g in b], axis=0) - o)
        assert np.linalg.norm((pa + pb) / 2) < 1e-3, f"{arm.name}: TCP centred between the pads"
        assert pa[1] < -0.02 < 0.02 < pb[1] and abs(pa[0]) < 0.01 and abs(pb[0]) < 0.01, (
            "y closing axis, left finger on -y"
        )
        palm = R.T @ (d.xpos[m.site_bodyid[sid]] - o)
        assert palm[2] < -0.05 and np.linalg.norm(palm[:2]) < 0.02, "z points out of the palm"
        gaps[arm.name] = pb[1] - pa[1]
        assert gaps[arm.name] == pytest.approx(0.0586, abs=1.5e-3) and gaps[arm.name] > arm.max_gripper_width
    for arm in emb.arms:
        d.ctrl[m.actuator(p + arm.gripper_actuator).id] = CLOSED
    for _ in range(600):
        mujoco.mj_step(m, d)
    for arm in emb.arms:
        a, b = ([p + g for g in side] for side in emb.extra["pads"][arm.name])
        closed = np.mean([d.geom(g).xpos[1] for g in b]) - np.mean([d.geom(g).xpos[1] for g in a])
        # the pad spheres meet: the (rotated) closing axis has no component along world y only at neutral, so use distance
        dist = np.linalg.norm(
            np.mean([d.geom(g).xpos for g in b], axis=0) - np.mean([d.geom(g).xpos for g in a], axis=0)
        )
        assert dist < 0.005 and gaps[arm.name] - dist > 0.05, (arm.name, closed, dist)


def test_ik_reaches_the_bench_within_speed_and_joint_limits(emb):
    ik = ArmIK(emb, dt_control=0.05)
    rng = np.random.default_rng(0)
    reached = 0
    for _ in range(12):
        arm, yaw = (("left", 0.0), ("right", math.pi))[int(rng.integers(2))]
        target = np.array([rng.uniform(-0.15, 0.15), rng.uniform(-0.3, 0.0), rng.uniform(0.03, 0.15)])
        quat = heading_frame(yaw, math.radians(rng.uniform(50, 70)))[0]
        q = np.array(ik.home)
        for _ in range(120):
            q_new = ik.solve(q, {arm: (target, quat)})
            assert np.all(np.abs(q_new - q) <= ik.max_step + 1e-9)
            q = q_new
        assert np.all(q >= ik.lower - 1e-9) and np.all(q <= ik.upper + 1e-9)
        pos, rot = ik.tcp_poses(q)[arm]
        dq = quat_mul(quat_conj(rot), quat)
        reached += np.linalg.norm(pos - target) < 0.005 and 2 * math.acos(min(1.0, abs(dq[0]))) < 0.05
    assert reached >= 11  # a 6-DOF arm reaches the bench with the tool 50-70 degrees below horizontal


def test_tcp_pose_actions_drive_both_arms_to_targets_within_a_centimetre_and_the_gripper_follows():
    from deploybench.tasks.box_folding.env import make_env

    env = make_env()
    obs, _ = env.reset(seed=0)
    assert env.embodiment.id == ID and env.action_dim == 16 and env.arm_names == ("left", "right")
    quats = [heading_frame(0.0, math.radians(60))[0], heading_frame(math.pi, math.radians(60))[0]]

    def action(pl, pr, grip):
        return np.array([*pl, *quats[0], grip, *pr, *quats[1], grip])

    for target in ((-0.22, 0.05, 0.12), (-0.22, 0.05, 0.04), (-0.20, 0.15, 0.06)):  # beside the blank
        pl = np.array(target)
        pr = np.array([-target[0], target[1], target[2]])
        for _ in range(80):
            obs, *_ = env.step(action(pl, pr, -1.0))
        assert np.linalg.norm(obs["tcp_pos"][0] - pl) < 0.01 and np.linalg.norm(obs["tcp_pos"][1] - pr) < 0.01, target
        for k in range(2):
            dq = quat_mul(quat_conj(obs["tcp_quat"][k]), quats[k])
            assert 2 * math.acos(min(1.0, abs(dq[0]))) < 0.05, "tool orientation within 3 degrees"
    for _ in range(40):
        obs, *_ = env.step(action(pl, pr, 1.0))
    closed = [env.sim.joint_position(f"robot/{s}/left_finger") for s in ("left", "right")]
    assert max(closed) < 0.012, "closing on nothing: the fingers meet"
    for _ in range(40):
        obs, *_ = env.step(action(pl, pr, -1.0))
    assert env.sim.joint_position("robot/left/left_finger") == pytest.approx(OPEN, abs=1e-3)
    env.close()
