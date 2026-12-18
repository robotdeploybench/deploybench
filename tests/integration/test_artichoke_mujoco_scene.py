"""ArtichokeLoading-v0 on MuJoCo: scene, robot station, machine schedule, heap settling, determinism, cameras,
robot rest poses and real-time factor. Physics runs through PeelerProcess, as an env
would."""

from __future__ import annotations

import math
import os
import time

import pytest

os.environ.setdefault("MUJOCO_GL", "egl")  # headless rendering; must precede the first mujoco import
mujoco = pytest.importorskip("mujoco")

import numpy as np  # noqa: E402

from deploybench.embodiments import card_root_pose, get  # noqa: E402
from deploybench.sim.interface import SimBackend  # noqa: E402
from deploybench.sim.mujoco_backend import MujocoBackend  # noqa: E402
from deploybench.tasks.artichoke.config import SIM_DT, ArtichokeTaskConfig  # noqa: E402
from deploybench.tasks.artichoke.dynamics import PeelerProcess  # noqa: E402
from deploybench.tasks.artichoke.scene import (  # noqa: E402
    REST_POSES,
    build_scene,
    rest_pose,
    robot_contacts,
    robot_mount_pose,
    robot_self_contacts,
    set_robot_rest,
)

pytestmark = [pytest.mark.mujoco]

REFERENCE = "i2rt_yam_bimanual"  # the task's reference robot card


@pytest.fixture(scope="module")
def cfg() -> ArtichokeTaskConfig:
    return ArtichokeTaskConfig()


@pytest.fixture(scope="module")
def scene(cfg):
    return build_scene(cfg, 0)


@pytest.fixture(scope="module")
def robot_scene(cfg):
    emb = get(REFERENCE)
    model, info = build_scene(cfg, 0, robot=emb, robot_rest=rest_pose(emb))
    return model, info, emb


def _session(cfg, model, info, seed: int, events: list | None = None) -> tuple[MujocoBackend, PeelerProcess]:
    be = MujocoBackend(model)
    proc = PeelerProcess(cfg, be, info.bindings, (events if events is not None else []).append)
    set_robot_rest(be, info)
    proc.reset(seed)
    return be, proc


def test_scene_compiles(cfg, scene):
    model, info = scene
    be = MujocoBackend(model)
    assert isinstance(be, SimBackend)
    assert be.dt == info.dt == SIM_DT
    print(f"\nscene (robot=None): nbody {model.nbody} ngeom {model.ngeom} nv {model.nv} nu {model.nu}")
    assert model.joint(info.plate_joint).type == mujoco.mjtJoint.mjJNT_HINGE
    assert model.actuator(info.plate_actuator).trnid[0] == model.joint(info.plate_joint).id
    assert info.cameras == ("video1", "video2_wide", "overview", "top")  # no "line" camera (D-031)
    assert all(model.camera(c).id >= 0 for c in info.cameras)
    # one peeler, the robot station, the pool; nothing of the plant (D-031)
    roots = {model.body(int(b)).name for b in range(1, model.nbody) if model.body_parentid[b] == 0}
    assert roots == {"machine/frame", "station/table", "room/room", *info.artichokes}  # the room is visual only
    assert len(info.artichokes) == cfg.artichoke.n_pool
    b = info.bindings
    assert b.machine_pos == (cfg.layout.station_x_local, cfg.layout.station_y_local, cfg.floor_z)
    assert b.machine_yaw == pytest.approx(math.pi)
    for i, name in enumerate(info.artichokes):
        body = model.body(name)
        assert model.jnt_type[body.jntadr[0]] == mujoco.mjtJoint.mjJNT_FREE
        assert body.mass[0] == pytest.approx(info.art_mass[i])
    # the loading station is in front of the robot station at the task layout's position
    proc = PeelerProcess(cfg, be, b, lambda e: None)
    g = cfg.geom
    expected = (cfg.layout.station_x_local - g.hole_ring_radius, 0.0, cfg.floor_z + g.plate_top)
    np.testing.assert_allclose(proc.loading_station(), expected, atol=1e-9)
    assert model.geom("floor").pos[2] == pytest.approx(cfg.floor_z)


def test_station_table_stands_flush_in_front_of_the_cabinet(cfg, scene):
    """The robot station: top at the plate height, 0.05 m from the cabinet, its origin where the operator stands."""
    model, info = scene
    lay, g = cfg.layout, cfg.geom
    station_pos, station_quat = robot_mount_pose(cfg)
    np.testing.assert_allclose(info.station_pos, station_pos)
    np.testing.assert_allclose(info.station_quat, station_quat)
    np.testing.assert_allclose(info.robot_pos, station_pos)  # no robot: nothing mounted off the station
    assert info.station_top_half == pytest.approx((lay.table_d / 2, lay.table_w / 2))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    top = model.geom("station/top")
    hx, hy, hz = top.size
    centre = data.geom_xpos[top.id]
    assert (hx, hy, 2 * hz) == pytest.approx((lay.table_d / 2, lay.table_w / 2, lay.table_t))
    assert centre[2] + hz == pytest.approx(station_pos[2])  # the station frame sits on the top surface
    assert centre[2] + hz - info.floor_z == pytest.approx(g.plate_top)  # flush with the deck and the plate
    assert centre[0] + hx - station_pos[0] == pytest.approx(lay.table_front)  # the deck ends here, machine side
    np.testing.assert_allclose(info.to_local(station_pos)[:2], (0.85, 0.0), atol=1e-9)  # where the operator stands
    edge = info.to_local(centre + np.array([hx, 0.0, 0.0]))  # machine-side edge
    assert edge[0] - g.cab_front == pytest.approx(0.05) == pytest.approx(cfg.station_gap)
    for i in range(4):
        leg = model.geom(f"station/leg{i}")
        assert data.geom_xpos[leg.id][2] - leg.size[2] == pytest.approx(info.floor_z)  # on the floor
    # the table collides (an arm can hit it) and keeps 0.05 m from every collision geom of the machine
    table = [k for k in range(model.ngeom) if model.body(model.geom_bodyid[k]).name == "station/table"]
    machine = [
        k
        for k in range(model.ngeom)
        if model.body(model.geom_bodyid[k]).name.startswith("machine/") and model.geom_contype[k]
    ]
    visual = {k for k in table if model.geom(k).group[0] != 3 and model.geom(k).name != "station/top"}
    solid = [k for k in table if k not in visual]  # deck, legs and rails; slots, gussets and feet are looks only
    assert {model.geom(k).name for k in solid} >= {"station/top", *(f"station/leg{i}" for i in range(4))}
    assert all(model.geom_contype[k] and model.geom_conaffinity[k] for k in solid)
    assert not any(model.geom_contype[k] or model.geom_conaffinity[k] for k in visual)
    table = solid
    gap = min(mujoco.mj_geomDistance(model, data, a, b, 0.2, None) for a in table for b in machine)
    assert gap == pytest.approx(0.05, abs=1e-6)


def test_minimal_housing_preserves_front_access_and_blocks_side_and_top_access(cfg, scene):
    """Removing exterior fittings must retain the loading slot and the closed pile housing."""
    model, info = scene
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    g = cfg.geom

    def ray(point, direction):
        origin = info.to_world(np.asarray(point, dtype=float))
        vector = info.to_world(np.asarray(point, dtype=float) + direction) - origin
        hit = np.array([-1], dtype=np.int32)
        distance = mujoco.mj_ray(model, data, origin, vector, None, True, model.body("room/room").id, hit)
        return distance, model.geom(int(hit[0])).name if hit[0] >= 0 else None

    inside = (0.0, 0.0, g.slot_top + 0.12)
    for direction, expected in (
        ((1, 0, 0), "machine/housing_front"),
        ((-1, 0, 0), "machine/housing_back"),
        ((0, -1, 0), "machine/housing_left"),
        ((0, 1, 0), "machine/housing_right"),
        ((0, 0, 1), "machine/housing_lid"),
    ):
        distance, name = ray(inside, np.asarray(direction))
        assert distance > 0 and name == expected
    distance, name = ray((0, 0, g.tray_floor + g.tray_lip_h + 0.02), np.array([1, 0, 0]))
    assert distance == -1 and name is None  # the actual loading aperture stays open
    # The lower corners used to leak around the circular tray: the enclosure
    # must have side/back walls and a front sill below the access window too.
    for point, direction, expected in (
        ((g.housing_front_x - 0.03, g.slot_half_w - 0.02, g.tray_floor + 0.02), (1, 0, 0), "machine/housing_sill"),
        ((g.housing_front_x - 0.03, g.slot_half_w - 0.02, g.tray_floor + 0.02), (0, 1, 0), "machine/housing_right"),
        ((g.housing_front_x - 0.03, -g.slot_half_w + 0.02, g.tray_floor + 0.02), (0, -1, 0), "machine/housing_left"),
        ((g.housing_front_x - 0.03, g.slot_half_w - 0.02, g.tray_floor + 0.02), (-1, 0, 0), "machine/housing_back"),
    ):
        distance, name = ray(point, np.asarray(direction))
        assert distance > 0 and name == expected
    distance, name = ray((g.housing_front_x - 0.03, 0.20, g.plate_top + 0.05), np.array([1, 0, 0]))
    assert distance == -1 and name is None  # seated heads can still pass below the hopper sill
    assert model.geom("machine/warning_sign").contype == 0

    # No exterior columns or elevated fittings may extend above the compact housing.
    signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    for index in range(model.ngeom):
        if not model.body(model.geom_bodyid[index]).name.startswith("machine/"):
            continue
        center, half = model.geom_aabb[index, :3], model.geom_aabb[index, 3:]
        corners = data.geom_xpos[index] + (center + signs * half) @ data.geom_xmat[index].reshape(3, 3).T
        assert info.to_local(corners)[:, 2].max() <= g.slot_top + g.housing_h + 0.0041


def test_front_window_has_robot_clearance_and_no_overlapping_front_panels(cfg, scene):
    model, info = scene
    g = cfg.geom
    assert g.slot_top - (g.tray_floor + g.tray_lip_h) == pytest.approx(0.30)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    # A 0.22 m wide, 0.20 m high access envelope clears the frontal panels.
    # This checks the aperture; full-arm reachability is a separate robot/layout concern.
    for y in np.linspace(-0.11, 0.11, 5):
        for z in np.linspace(g.tray_floor + g.tray_lip_h + 0.05, g.slot_top - 0.05, 5):
            origin = info.to_world(np.array([g.housing_front_x - 0.01, y, z]))
            direction = info.to_world(np.array([1.0, 0, 0])) - info.to_world(np.zeros(3))
            hit = np.array([-1], dtype=np.int32)
            assert mujoco.mj_ray(model, data, origin, direction, None, True, model.body("room/room").id, hit) == -1
    # The sill must meet the cheeks at their inner edges instead of covering the
    # same area in the same plane (the stripe-producing depth-buffer conflict).
    sill = model.geom("machine/housing_sill")
    assert sill.size[1] == pytest.approx(g.slot_half_w)
    for side in ("left", "right"):
        cheek = model.geom(f"machine/slot_{side}")
        assert abs(cheek.pos[1]) - cheek.size[1] == pytest.approx(sill.size[1])


def test_continuous_plate_tracks_constant_speed_without_stopping(cfg, scene):
    model, info = scene
    be, proc = _session(cfg, model, info, seed=0, events=[])
    omega = 2 * math.pi / (cfg.geom.n_holes * cfg.machine.index_period_s)
    assert cfg.machine.plate_motion == "continuous"
    for _ in range(400):
        proc.physics_step()
        assert be.joint_velocity(info.plate_joint) == pytest.approx(omega, abs=0.002)
        assert be.joint_position(info.plate_joint) == pytest.approx(omega * proc.time, abs=math.radians(0.05))


def test_optional_indexed_machine_schedule(cfg, scene):
    """First index at t0 = period - move = 0.65 s, then one per 1.10 s; one pitch per index; dwell held."""
    model, info = scene
    import copy

    cfg = copy.deepcopy(cfg)
    cfg.machine.plate_motion = "indexed"
    mc, g = cfg.machine, cfg.geom
    events: list[dict] = []
    be, proc = _session(cfg, model, info, seed=0, events=events)
    pitch = 2 * math.pi / g.n_holes
    n_idx = 4
    t_end = mc.t0 + n_idx * mc.index_period_s
    worst_dwell = 0.0
    for _ in range(round(t_end / be.dt)):
        proc.physics_step()
        t = proc.time
        q = be.joint_position(info.plate_joint)
        if t < mc.t0 - 1e-9:
            assert abs(q) < math.radians(0.05), f"plate moved before t0 (t = {t:.2f} s)"
            continue
        k, phase = divmod(t - mc.t0 + 1e-9, mc.index_period_s)
        if phase >= mc.index_move_s:  # dwell after motion k: the plate holds (k + 1) pitches
            worst_dwell = max(worst_dwell, abs(q - (k + 1) * pitch))
    judged = [e["t"] for e in events if e["type"] == "hole"]
    np.testing.assert_allclose(judged, [mc.t0 + k * mc.index_period_s for k in range(n_idx)], atol=1e-9)
    assert proc.index_count == n_idx
    assert worst_dwell < math.radians(0.05), f"dwell tracking error {math.degrees(worst_dwell):.4f} deg"
    print(f"\nplate dwell tracking error max {math.degrees(worst_dwell):.4f} deg")


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_reset_settles_heap_in_tray(cfg, scene, seed):
    model, info = scene
    be, proc = _session(cfg, model, info, seed)
    snap = proc.snapshot()
    active = proc.active
    assert active.sum() >= 0.85 * cfg.artichoke.pile_init  # a few escapees are parked, not more
    assert np.all(snap.in_pile[active]), "an artichoke rests outside the tray after reset"
    assert not (snap.ground | snap.loose | snap.air)[active].any()
    # parked pool: hidden, out of collision, at its slot
    for i in np.flatnonzero(~active):
        name = info.artichokes[i]
        assert not be.body_visible(name)
        g0, ng = be.model.body_geomadr[be.model.body(name).id], be.model.body_geomnum[be.model.body(name).id]
        assert not be.model.geom_contype[g0 : g0 + ng].any() and not be.model.geom_conaffinity[g0 : g0 + ng].any()
    park = np.asarray(info.bindings.park_slots)
    for _ in range(100):  # 1 s with the plate indexing: the heap stays, the pool does not move
        proc.physics_step()
    snap = proc.snapshot()
    pos, _ = be.body_poses(info.artichokes)
    still_parked = ~active & ~proc.active
    np.testing.assert_allclose(pos[still_parked], park[still_parked], atol=1e-9)
    assert np.all(snap.in_pile[active & proc.active])


def test_hidden_body_is_frozen_and_collision_free(cfg, scene):
    model, info = scene
    be, proc = _session(cfg, model, info, seed=0)
    i = int(np.flatnonzero(proc.active)[0])
    name = info.artichokes[i]
    bid = be.model.body(name).id
    g0, ng = be.model.body_geomadr[bid], be.model.body_geomnum[bid]
    contype0 = be.model.geom_contype[g0 : g0 + ng].copy()
    pos0, _ = be.body_poses([name])
    be.set_body_visible(name, False)
    be.step(50)
    pos1, _ = be.body_poses([name])
    np.testing.assert_allclose(pos1, pos0, atol=1e-9)  # weight cancelled, no contacts
    assert not any(name in pair for pair in be.contacts())
    be.set_body_visible(name, True)
    np.testing.assert_array_equal(be.model.geom_contype[g0 : g0 + ng], contype0)


def test_same_seed_same_poses(cfg, scene):
    model, info = scene
    model2, _ = build_scene(cfg, 0)  # an independent build of the same task config
    runs = []
    for m in (model, model, model2):
        be, proc = _session(cfg, m, info, seed=3)
        for _ in range(250):
            proc.physics_step()
        pos, quat = be.body_poses(info.artichokes)
        runs.append((pos, quat, be.joint_position(info.plate_joint), proc.counts))
    for pos, quat, q, counts in runs[1:]:
        np.testing.assert_array_equal(pos, runs[0][0])
        np.testing.assert_array_equal(quat, runs[0][1])
        assert q == runs[0][2] and counts == runs[0][3]


def _green_pixels(img: np.ndarray) -> int:
    r, g, b = (img[..., k].astype(int) for k in range(3))
    return int(((g > r + 12) & (g > b + 25)).sum())  # artichoke green; floor is brown, steel grey


def test_every_camera_renders(cfg, scene):
    model, info = scene
    be, proc = _session(cfg, model, info, seed=0)
    try:
        for cam in info.cameras:
            w, h = info.camera_res[cam]
            img = be.render(cam, w, h)
            assert img.shape == (h, w, 3) and img.dtype == np.uint8
            assert img.std() > 10, f"camera {cam} renders a flat image"
        # the loading close-up sees the heap through the access slot; hidden bodies are not drawn
        heap = be.render("video1", *info.camera_res["video1"])
        for i in np.flatnonzero(proc.active):
            be.set_body_visible(info.artichokes[i], False)
        empty = be.render("video1", *info.camera_res["video1"])
        # painted leaf scraps on the plate are green too: count what the heads add
        assert _green_pixels(heap) - _green_pixels(empty) > 3000
    finally:
        be.close()


def test_robot_rest_pose_is_collision_free(cfg, robot_scene):
    model, info, emb = robot_scene
    from deploybench.embodiments import home_qpos

    print(f"\nscene (i2rt YAM bimanual): nbody {model.nbody} ngeom {model.ngeom} nv {model.nv} nu {model.nu}")
    # physics options are the scene's, whatever the robot's MJCF asks for
    assert model.opt.timestep == SIM_DT and model.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC
    arm = [emb.prefix + j for j in emb.arms[0].joints]
    assert set(arm) <= set(info.robot_servo_joints)
    # the card root (the IK frame) is station ⊕ mount, the robot's base on the deck or floor
    np.testing.assert_allclose(info.robot_pos, card_root_pose(emb, *robot_mount_pose(cfg, emb))[0])
    be, proc = _session(cfg, model, info, seed=0)
    assert robot_contacts(be, info) == []
    for _ in range(100):
        proc.physics_step()
    assert robot_contacts(be, info) == []
    q_rest = np.array([info.robot_rest[j] for j in arm])
    assert np.abs(be.robot_joint_positions(arm) - q_rest).max() < 0.01  # the servos hold the rest pose
    cabinet_front = cfg.layout.station_x_local - cfg.geom.cab_front
    for a in emb.arms:  # retracted in front of the cabinet face
        tcp, _ = be.site_pose(emb.prefix + a.tcp_site)
        assert tcp[0] < cabinet_front
    # why the task defines its own rest pose: Menagerie's home reaches into the housing here
    for j, q in home_qpos(emb).items():
        be.set_joint_state(emb.prefix + j, q)
    assert any("machine/" in a or "machine/" in b for a, b in robot_contacts(be, info))


def test_yam_rests_collision_free_at_the_station(cfg):
    """The YAM pair has a rest pose at the station touching neither machine, table, floor nor itself."""
    emb = get("i2rt_yam_bimanual")
    assert emb.id in REST_POSES
    model, info = build_scene(cfg, 0, robot=emb, robot_rest=rest_pose(emb))
    root_pos, root_quat = card_root_pose(emb, *robot_mount_pose(cfg, emb))
    np.testing.assert_allclose(info.robot_pos, root_pos)  # the IK frame of the env
    np.testing.assert_allclose(info.robot_quat, root_quat)
    be = MujocoBackend(model)
    proc = PeelerProcess(cfg, be, info.bindings, lambda e: None)
    set_robot_rest(be, info)
    for arm in emb.arms:  # grippers open, as the env leaves them at reset
        be.set_actuator(emb.prefix + arm.gripper_actuator, arm.gripper_range[0])
    assert robot_contacts(be, info) == [] and robot_self_contacts(be, info) == []
    proc.reset(0)  # the heap settles around the robot at rest
    for _ in range(100):
        proc.physics_step()
    assert robot_contacts(be, info) == [], f"{emb.id} touches the scene at rest"
    assert robot_self_contacts(be, info) == [], f"{emb.id} touches itself at rest"
    arm = [emb.prefix + j for a in emb.arms for j in a.joints]
    q_rest = np.array([info.robot_rest[j] for j in arm])
    # the gravity-compensated servos hold it
    assert np.abs(be.robot_joint_positions(arm) - q_rest).max() < 0.04
    cabinet_front = cfg.layout.station_x_local - cfg.geom.cab_front
    for a in emb.arms:  # retracted: every tool in front of the cabinet face, above the table
        tcp, _ = be.site_pose(emb.prefix + a.tcp_site)
        assert tcp[0] < cabinet_front and tcp[2] > 0.1, f"{emb.id}/{a.name} TCP {tcp} is not retracted"


@pytest.mark.slow
def test_real_time_factor(cfg, scene, robot_scene, capsys):
    """RTF of a session (process + physics, robot idle at rest), robot=None and the reference robot."""
    seconds = 10.0
    out = {}
    for label, (model, info) in (("robot=None", scene), ("i2rt YAM bimanual", robot_scene[:2])):
        be, proc = _session(cfg, model, info, seed=0)
        n = round(seconds / be.dt)
        t0 = time.perf_counter()
        for _ in range(n):
            proc.physics_step()
        wall = time.perf_counter() - t0
        out[label] = seconds / wall
        with capsys.disabled():
            print(
                f"\nRTF {label}: {out[label]:.2f} ({seconds:.0f} s simulated in {wall:.2f} s wall, CPU, "
                f"{int(proc.active.sum())} artichokes in play, {be.data.ntree_awake}/{be.model.ntree} trees awake)"
            )
    assert min(out.values()) > 1.0  # faster than real time on a CPU core
