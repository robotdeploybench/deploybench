"""Embodiment cards build, mount on the robot station, actuate their grippers and track TCP targets with mink IK."""

import dataclasses
import warnings

import numpy as np
import pytest

pytestmark = pytest.mark.mujoco

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("mink")

from deploybench.embodiments import build, catalog  # noqa: E402
from deploybench.embodiments.menagerie import model_path  # noqa: E402
from deploybench.sim.ik import ArmIK  # noqa: E402

IDS = (*catalog.ids(), catalog.PANDA_PAIR.id, catalog.UR5E_PAIR.id, catalog.KUKA_PAIR.id)
TRN_JOINT = int(mujoco.mjtTrn.mjTRN_JOINT)
# The station at a non-trivial world pose, so the station and mount transforms cannot cancel out.
STATION_POS = (0.3, -0.2, 0.75)
STATION_QUAT = (np.cos(0.35), 0.0, 0.0, np.sin(0.35))  # 40 deg yaw
# Robot station table top, station frame: x from -0.06 to 0.30 m (towards the machine), 0.92 m along y.
TABLE_BACK_X, TABLE_FRONT_X, TABLE_HALF_Y = -0.06, 0.30, 0.46
EDGE_MARGIN = 0.05
# Opening between the finger contact geoms at full open, measured on the Menagerie models (m).
OPENING = {
    "franka_fr3_duo_robotiq2f85": 0.085,
    catalog.PANDA_PAIR.id: 0.085,
    catalog.KUKA_PAIR.id: 0.085,
    catalog.UR5E_PAIR.id: 0.085,
    "i2rt_yam_bimanual": 0.095,
}


def _quat_angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.degrees(2 * np.arccos(min(1.0, abs(float(np.dot(a, b)))))))


def _mat(quat) -> np.ndarray:
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(quat, dtype=float) / np.linalg.norm(quat))
    return m.reshape(3, 3)


def _compose(pose_a, pose_b) -> tuple[np.ndarray, np.ndarray]:
    """``pose_a ⊕ pose_b`` with rotation matrices (independent of ``build``'s quaternion code)."""
    (pa, qa), (pb, qb) = pose_a, pose_b
    return np.asarray(pa, float) + _mat(qa) @ np.asarray(pb, float), _mat(qa) @ _mat(qb)


def _finger_gap(m, d, geoms_a, geoms_b) -> float:
    """Smallest surface distance between the two fingers' contact geoms (m)."""
    return min(mujoco.mj_geomDistance(m, d, m.geom(a).id, m.geom(b).id, 0.5, None) for a in geoms_a for b in geoms_b)


def _root_body(m) -> int:
    roots = [b for b in range(1, m.nbody) if m.body_parentid[b] == 0]
    assert len(roots) == 1, "one root body"
    return roots[0]


def _attach(emb, pos=STATION_POS, quat=STATION_QUAT):
    """A floor, a light and the robot on a station at ``pos``/``quat``, compiled with warnings as errors."""
    spec = mujoco.MjSpec()
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3.0, 3.0, 0.1])
    spec.worldbody.add_light(pos=[0.0, 0.0, 3.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # attach conflicts or path problems surface here
        build.attach_robot(spec, emb, pos=pos, quat=quat)
        return spec.compile()


@pytest.fixture(scope="module", params=IDS)
def emb(request):
    return catalog.get(request.param)


@pytest.fixture(scope="module")
def robot(emb):
    """The robot alone (world frame == card-root frame), compiled with warnings as errors."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return build.robot_spec(emb).compile()


@pytest.fixture(scope="module")
def scene(emb):
    return _attach(emb)


@pytest.fixture(scope="module")
def ik(emb):
    return ArmIK(emb, dt_control=0.05)


def _hold_home(emb, m, d) -> None:
    """Put the robot at home and point its joint actuators there (grippers open)."""
    p = emb.prefix
    home = build.home_qpos(emb)
    for joint, value in home.items():
        d.qpos[m.jnt_qposadr[m.joint(p + joint).id]] = value
    for i in range(m.nu):
        if int(m.actuator_trntype[i]) == TRN_JOINT:
            joint = m.joint(m.actuator_trnid[i, 0]).name.removeprefix(p)
            if joint in home:
                d.ctrl[i] = home[joint]
    for arm in emb.arms:
        d.ctrl[m.actuator(p + arm.gripper_actuator).id] = arm.gripper_range[0]
    mujoco.mj_forward(m, d)


def test_card_compiles_alone(emb, robot):
    m = robot
    assert m.body_jntnum[_root_body(m)] == 0, "the root body is the robot base"
    assert m.nkey == 0 and m.nlight == 0
    actuated = {m.joint(m.actuator_trnid[i, 0]).name for i in range(m.nu) if int(m.actuator_trntype[i]) == TRN_JOINT}
    for arm in emb.arms:
        assert set(arm.joints) <= actuated, f"{arm.name}: every arm joint keeps its Menagerie actuator"
        assert m.actuator(arm.gripper_actuator).id >= 0
        assert m.site(arm.tcp_site).id >= 0


def test_card_root_pose_is_station_plus_mount(emb):
    pos, quat = build.card_root_pose(emb)
    np.testing.assert_allclose(pos, emb.mount[0], atol=1e-12)
    assert _quat_angle_deg(quat, np.asarray(emb.mount[1]) / np.linalg.norm(emb.mount[1])) < 1e-6
    pos, quat = build.card_root_pose(emb, STATION_POS, STATION_QUAT)
    exp_pos, exp_rot = _compose((STATION_POS, STATION_QUAT), emb.mount)
    np.testing.assert_allclose(pos, exp_pos, atol=1e-12)
    np.testing.assert_allclose(_mat(quat), exp_rot, atol=1e-12)
    assert np.linalg.norm(quat) == pytest.approx(1.0)


def test_card_mounts_on_station_with_prefix(emb, robot, scene):
    m, p = scene, emb.prefix
    root_pose = build.card_root_pose(emb, STATION_POS, STATION_QUAT)
    d = mujoco.MjData(m)
    _hold_home(emb, m, d)
    rd = mujoco.MjData(robot)
    for joint, value in build.home_qpos(emb).items():
        rd.qpos[robot.jnt_qposadr[robot.joint(joint).id]] = value
    mujoco.mj_forward(robot, rd)
    # The card-root frame is the robot-only world frame (a root body may sit off it, like the FR3
    # Duo's ``base``): in the scene, that body is where card_root_pose puts the robot-only model.
    rb = _root_body(robot)
    exp_pos, exp_rot = _compose(root_pose, (rd.xpos[rb], rd.xquat[rb]))
    root = m.body(p + robot.body(rb).name).id
    np.testing.assert_allclose(d.xpos[root], exp_pos, atol=1e-9)
    np.testing.assert_allclose(d.xmat[root].reshape(3, 3), exp_rot, atol=1e-9)
    # TCP poses agree after the same transform, which is how a controller maps world targets into
    # ArmIK's frame.
    for arm in emb.arms:
        sid = m.site(p + arm.tcp_site).id
        exp_pos, exp_rot = _compose(root_pose, (rd.site(arm.tcp_site).xpos, (1.0, 0.0, 0.0, 0.0)))
        exp_rot = exp_rot @ rd.site(arm.tcp_site).xmat.reshape(3, 3)
        np.testing.assert_allclose(d.site_xpos[sid], exp_pos, atol=1e-6)
        np.testing.assert_allclose(d.site_xmat[sid].reshape(3, 3), exp_rot, atol=1e-6)
    assert all(m.joint(j).name.startswith(p) for j in range(m.njnt))
    assert all(m.actuator(i).name.startswith(p) for i in range(m.nu))


def test_instances_sit_at_their_poses(emb, robot, scene):
    if not emb.instances:
        pytest.skip("single-copy card")
    one = dataclasses.replace(emb, instances=(), arms=())  # one copy, as the card's MJCF builds it
    single = build.robot_spec(one).compile()
    single_data = mujoco.MjData(single)
    mujoco.mj_kinematics(single, single_data)
    copy_rb = _root_body(single)
    copy_root, copy_offset = single.body(copy_rb).name, (single_data.xpos[copy_rb], single_data.xquat[copy_rb])
    root = _root_body(robot)
    assert robot.body(root).name == build.ROOT_BODY
    d, sd = mujoco.MjData(robot), mujoco.MjData(scene)
    mujoco.mj_kinematics(robot, d)
    mujoco.mj_kinematics(scene, sd)
    root_pose = build.card_root_pose(emb, STATION_POS, STATION_QUAT)
    children = {robot.body(b).name for b in range(1, robot.nbody) if robot.body_parentid[b] == root}
    assert children == {prefix + copy_root for prefix, _, _ in emb.instances}
    single_home = build.home_qpos(one)
    home = build.home_qpos(emb)
    assert len(home) == len(emb.instances) * len(single_home), "home covers every copy"
    for prefix, pos, quat in emb.instances:
        # the copy's model frame is at (pos, quat) in the card root; its root body keeps its offset
        b = robot.body(prefix + copy_root).id
        exp_pos, exp_rot = _compose((pos, quat), copy_offset)
        np.testing.assert_allclose(d.xpos[b], exp_pos, atol=1e-9)
        np.testing.assert_allclose(d.xmat[b].reshape(3, 3), exp_rot, atol=1e-9)
        exp_pos, exp_rot = _compose(root_pose, (exp_pos, d.xquat[b]))
        sb = scene.body(emb.prefix + prefix + copy_root).id
        np.testing.assert_allclose(sd.xpos[sb], exp_pos, atol=1e-9)
        np.testing.assert_allclose(sd.xmat[sb].reshape(3, 3), exp_rot, atol=1e-9)
        for joint, value in single_home.items():
            assert home[prefix + joint] == value
        # every copy brings its own attachments and actuators
        for _, _, att_prefix in emb.attachments:
            assert any(robot.body(i).name.startswith(prefix + att_prefix) for i in range(robot.nbody))
    for arm in emb.arms:
        owner = [prefix for prefix, _, _ in emb.instances if arm.tcp_site.startswith(prefix)]
        assert len(owner) == 1 and all(j.startswith(owner[0]) for j in arm.joints), (
            f"{arm.name}: names carry its prefix"
        )


@pytest.mark.parametrize("card", catalog.ids())
def test_mount_puts_the_base_on_its_support(card):
    """Single-station mounts. The opposed Panda tables are checked in the camshaft cell."""
    emb = catalog.get(card)
    m = _attach(emb, pos=(0.0, 0.0, 0.0), quat=(1.0, 0.0, 0.0, 0.0))  # world frame == station frame
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    pts = []
    for g in range(m.ngeom):
        b = int(m.geom_bodyid[g])
        if b == 0 or m.body_weldid[b] != 0 or m.geom_group[g] != 2:  # visual geoms of the fixed base
            continue
        if int(m.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_MESH):
            mid = m.geom_dataid[g]
            local = m.mesh_vert[m.mesh_vertadr[mid] : m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        else:
            c, h = m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
            local = c + h * np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
        pts.append(d.geom_xpos[g] + local @ d.geom_xmat[g].reshape(3, 3).T)
    pts = np.concatenate(pts)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    assert -1e-3 <= lo[2] <= 0.025, f"base bottom at z = {lo[2]:.4f} m: on the table top"
    if emb.extra.get("floor_mounted"):
        assert abs(lo[2]) < 1e-4
        np.testing.assert_allclose(d.body(emb.prefix + "base").xpos, [0.12, 0, 0.913887], atol=1e-6)
        return
    assert TABLE_FRONT_X - EDGE_MARGIN - 0.05 <= hi[0] <= TABLE_FRONT_X - EDGE_MARGIN + 1e-9, "near the machine edge"
    assert lo[0] >= TABLE_BACK_X + EDGE_MARGIN
    y_limit = TABLE_HALF_Y - EDGE_MARGIN
    assert -y_limit <= lo[1] and hi[1] <= y_limit
    # every arm's own base (the body of its first joint) stands on the table with the margin
    for arm in emb.arms:
        x, y, _ = d.xpos[m.jnt_bodyid[m.joint(emb.prefix + arm.joints[0]).id]]
        assert (
            TABLE_BACK_X + EDGE_MARGIN <= x <= TABLE_FRONT_X - EDGE_MARGIN and abs(y) <= TABLE_HALF_Y - EDGE_MARGIN
        ), arm.name


@pytest.mark.parametrize("side", ["left", "right"])
def test_yam_mount_fasteners_seat_on_the_plate(side):
    from deploybench.tasks.common.assets.workcell import mount_robot

    spec = mujoco.MjSpec()
    mount_robot(spec, catalog.I2RT_YAM_BIMANUAL, np.asarray(STATION_POS), np.asarray(STATION_QUAT))
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    base = m.body(f"robot/{side}/arm")
    parts = [m.geom(i) for i in range(m.ngeom) if m.geom(i).name.startswith(f"{base.name}_mount_bolt_")]
    assert all(g.bodyid[0] == base.id and not g.contype[0] and not g.conaffinity[0] for g in parts)
    washers = [g for g in parts if g.name.endswith("_washer")]
    assert len(washers) == len({tuple(g.pos[:2]) for g in washers}) == 8

    # Check each washer against the actual 6 mm bore in the plate, including station yaw.
    mesh = m.mesh(f"robot/{side}/model2")
    g = np.flatnonzero((m.geom_bodyid == base.id) & (m.geom_dataid == mesh.id))[0]
    start = m.mesh_vertadr[mesh.id]
    local = m.mesh_vert[start : start + m.mesh_vertnum[mesh.id]]
    vertices = d.geom_xpos[g] + local @ d.geom_xmat[g].reshape(3, 3).T
    for washer in washers:
        seat = d.geom_xpos[washer.id] - [0, 0, washer.size[1]]
        rim = vertices[np.abs(vertices[:, 2] - seat[2]) < 1e-5]
        radius = np.linalg.norm(rim[:, :2] - seat[:2], axis=1)
        assert np.count_nonzero(np.abs(radius - 0.003) < 1e-5) >= 12
        head = m.geom(washer.name.removesuffix("_washer"))
        assert head.pos[2] - head.size[1] == pytest.approx(washer.pos[2] + washer.size[1])


def test_tcp_centred_and_gripper_opens_and_closes(emb, scene):
    m, p = scene, emb.prefix
    d = mujoco.MjData(m)
    _hold_home(emb, m, d)
    for _ in range(1000):  # 2 s
        mujoco.mj_step(m, d)
    pads = {arm.name: tuple([p + g for g in side] for side in emb.extra["pads"][arm.name]) for arm in emb.arms}
    open_gap = {}
    for arm in emb.arms:
        a, b = pads[arm.name]
        sid = m.site(p + arm.tcp_site).id
        R, o = d.site_xmat[sid].reshape(3, 3), d.site_xpos[sid]
        pad_a = R.T @ (np.mean([d.geom(g).xpos for g in a], axis=0) - o)  # in the TCP frame
        pad_b = R.T @ (np.mean([d.geom(g).xpos for g in b], axis=0) - o)
        assert np.linalg.norm((pad_a + pad_b) / 2) < 1e-3, f"{arm.name}: TCP centred between pads"
        # shared tool frame: y is the closing axis (first finger on -y), z points to the fingertips
        assert pad_a[1] < -0.02 < 0.02 < pad_b[1] and abs(pad_a[0]) < 0.01 and abs(pad_b[0]) < 0.01, arm.name
        palm = R.T @ (d.xpos[m.site_bodyid[sid]] - o)
        assert palm[2] < -0.05 and np.linalg.norm(palm[:2]) < 0.02, f"{arm.name}: z points out of the palm"
        open_gap[arm.name] = _finger_gap(m, d, a, b)
        opening = OPENING[emb.id]
        assert open_gap[arm.name] == pytest.approx(opening, abs=1e-3), f"{arm.name}: measured opening"
        assert open_gap[arm.name] > arm.max_gripper_width, "the widest graspable object fits between open fingers"
    for arm in emb.arms:
        d.ctrl[m.actuator(p + arm.gripper_actuator).id] = arm.gripper_range[1]
    for _ in range(1000):
        mujoco.mj_step(m, d)
    for arm in emb.arms:
        closed = _finger_gap(m, d, *pads[arm.name])
        assert closed < 0.005, f"{arm.name}: fingers close (gap {closed:.4f} m)"
        assert open_gap[arm.name] - closed > 0.04, f"{arm.name}: open {open_gap[arm.name]:.4f} closed {closed:.4f}"


def test_home_covers_arm_joints_within_limits(emb, ik):
    home = build.home_qpos(emb)
    for arm in emb.arms:
        assert set(arm.joints) <= set(home)
    np.testing.assert_allclose(ik.home, [home[j] for j in ik.joint_names])
    assert np.all(ik.home >= ik.lower) and np.all(ik.home <= ik.upper)


def test_ik_reaches_random_targets_within_speed_and_joint_limits(emb, ik):
    assert ik.joint_names == tuple(j for arm in emb.arms for j in arm.joints)
    rng = np.random.default_rng(7)
    peak = 0.0  # largest |dq| / max_step seen: the cap must bind, or the limit check proves nothing
    for _ in range(5):
        # Reachable by construction: the TCP poses of a random configuration near home.
        q_goal = np.clip(ik.home + rng.uniform(-0.5, 0.5, ik.home.shape), ik.lower + 0.05, ik.upper - 0.05)
        targets = ik.tcp_poses(q_goal)
        q = ik.home.copy()
        for _ in range(100):  # 5 s of control
            q_next = ik.solve(q, targets)
            assert np.all(np.abs(q_next - q) <= ik.max_step + 1e-12), "per-step joint-speed limit"
            assert np.all(q_next >= ik.lower) and np.all(q_next <= ik.upper), "joint limits"
            peak = max(peak, float(np.max(np.abs(q_next - q) / ik.max_step)))
            q = q_next
        reached = ik.tcp_poses(q)
        for arm, (pos, quat) in targets.items():
            assert np.linalg.norm(reached[arm][0] - pos) < 0.005, arm
            assert _quat_angle_deg(reached[arm][1], quat) < 3.0, arm
    assert peak == pytest.approx(1.0, abs=1e-9)


def test_ik_respects_speed_limit_on_unreachable_targets(emb, ik):
    home_tcp = ik.tcp_poses(ik.home)
    targets = {arm: (pos + np.array([0.0, 0.0, 1.5]), quat) for arm, (pos, quat) in home_tcp.items()}
    q = ik.home.copy()
    for _ in range(20):
        q_next = ik.solve(q, targets)
        assert np.all(np.abs(q_next - q) <= ik.max_step + 1e-12)
        q = q_next
    for arm, (pos, _) in ik.tcp_poses(q).items():
        assert pos[2] > home_tcp[arm][0][2] + 0.05, f"{arm}: moves toward the target"


def test_ik_holds_arms_without_target(emb, ik):
    q = np.clip(ik.home + 0.1, ik.lower, ik.upper)
    before = ik.tcp_poses(q)
    after = ik.tcp_poses(ik.solve(q, {}))
    for arm in before:
        assert np.linalg.norm(after[arm][0] - before[arm][0]) < 1e-3


def _spdx_from_license_text(text: str) -> set[str]:
    found = set()
    if "Apache License" in text and "Version 2.0" in text:
        found.add("Apache-2.0")
    if "Redistribution and use in source and binary forms" in text:
        found.add("BSD-3-Clause" if "Neither the name" in text else "BSD-2-Clause")
    if text.lstrip().startswith("MIT License") and "Permission is hereby granted, free of charge" in text:
        found.add("MIT")
    return found


def test_licenses_verified_against_menagerie_license_files(emb):
    assert emb.license and "unverified" not in emb.license.lower()
    declared = set(emb.license.split(" AND "))
    folders = {emb.mjcf.split("/")[0], *(a[0].split("/")[0] for a in emb.attachments)}
    expected = set()
    for folder in folders:
        text = model_path(f"{folder}/LICENSE", emb.menagerie_commit).read_text()
        spdx = _spdx_from_license_text(text)
        assert spdx, f"{folder}/LICENSE not recognised"
        expected |= spdx
    assert declared == expected


def test_yam_wrist_cameras_frame_both_pads():
    """At Dream-1 resolution the grasp should sit just below center, even at full opening."""
    model = build.robot_spec(catalog.I2RT_YAM_BIMANUAL).compile()
    data = mujoco.MjData(model)
    for opening in (0.0, 0.0475):
        for arm in ("left", "right"):
            for finger in ("left", "right"):
                data.joint(f"{arm}/{finger}_finger").qpos[:] = opening
        mujoco.mj_forward(model, data)
        for arm in ("left", "right"):
            camera = data.cam(f"{arm}/wrist_cam")
            focal = 88 / np.tan(np.deg2rad(model.cam_fovy[camera.id] / 2))
            for finger in ("left", "right"):
                pad = data.geom(f"{arm}/{finger}_pad").xpos
                x, y, z = camera.xmat.reshape(3, 3).T @ (pad - camera.xpos)
                assert z < 0
                assert 40 < 160 - focal * x / z < 280
                assert 88 < 88 + focal * y / z < 120
