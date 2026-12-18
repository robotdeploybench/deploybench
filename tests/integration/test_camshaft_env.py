"""CamshaftTending-v0 on MuJoCo: scene build, env API, rack supply, line pace and judging, sessions (hold,
random, expert), verification and determinism."""

from __future__ import annotations

import math
import os

import numpy as np
import pytest

os.environ.setdefault("MUJOCO_GL", "egl")  # headless rendering; must precede the first mujoco import
pytest.importorskip("mujoco")
pytest.importorskip("mink")

import mujoco  # noqa: E402

import deploybench  # noqa: E402
from deploybench.cli import verify_run  # noqa: E402
from deploybench.core.fingerprint import fingerprint, recorded_fingerprints  # noqa: E402
from deploybench.core.results import SCHEMA, read_run  # noqa: E402
from deploybench.tasks.camshaft import TASK_ID  # noqa: E402
from deploybench.tasks.camshaft.config import CamshaftTaskConfig  # noqa: E402
from deploybench.tasks.camshaft.env import CONTROL_DT, make_env  # noqa: E402
from deploybench.tasks.camshaft.scene import (  # noqa: E402
    SOLVER,
    build_scene,
    rest_pose,
    robot_contacts,
    robot_self_contacts,
)
from deploybench.tasks.camshaft.session import WALL_CLOCK_FIELDS, run_session, summary_line  # noqa: E402
from deploybench.tasks.common.control import mat_to_quat  # noqa: E402

pytestmark = [pytest.mark.mujoco]

REFERENCE = "i2rt_yam_bimanual"
PANDA_PAIR = "franka_panda_pair_robotiq2f85"


def _comparable(events: list[dict]) -> list[dict]:
    return [{k: v for k, v in e.items() if k not in WALL_CLOCK_FIELDS} for e in events]


def _run(env, seconds: float, action=None) -> list[dict]:
    events = []
    for _ in range(round(seconds / CONTROL_DT)):
        _, _, _, _, info = env.step(env.hold_action() if action is None else action)
        events += info["events"]
    return events


def _lay_on_slat(p, i: int, k: int, collar_to_robot: bool = True, skew_deg: float = 0.0) -> None:
    """Put part ``i`` in the pockets of slat ``k`` by hand, as a perfect robot would (or skewed, or reversed)."""
    xy = p.carrier_xy()[k]
    axis = p.robot_dir * (1.0 if collar_to_robot else -1.0)  # body +x points to the collar
    a = math.radians(skew_deg)
    axis = np.array([axis[0] * math.cos(a) - axis[1] * math.sin(a), axis[0] * math.sin(a) + axis[1] * math.cos(a), 0])
    y_b = np.cross(np.array([0.0, 0.0, 1.0]), axis)
    quat = mat_to_quat(np.stack([axis, y_b, np.cross(axis, y_b)], axis=1))
    p._place(i, np.array([xy[0], xy[1], float(p.seat_z(i)) + 0.002]), quat)


@pytest.fixture(scope="module")
def env():
    e = make_env()
    yield e
    e.close()


def test_scene_builds_with_a_light_free_body_count(env):
    cfg, s = env.cfg, env.scene
    assert len(s.parts) == cfg.part.n_pool == 30 and len(s.carrier_joints) == cfg.conveyor.n_carriers == 14
    free = int((env.sim.model.jnt_type == 0).sum())
    assert free == len(s.parts)  # the parts are the only free bodies
    assert env.sim.dt == pytest.approx(0.005) and env.sim.model.opt.cone == SOLVER["cone"]
    assert {"video1", "front", "overview", "top", "place_close", "rack_close"} <= set(s.cameras)
    assert deploybench.spec(TASK_ID).assets and fingerprint(TASK_ID) == recorded_fingerprints()[TASK_ID]


@pytest.mark.parametrize("camera", ["front", "video1", "rack_close"])
def test_stock_is_in_the_camera_frustum(env, camera):
    """Both ends of every stocked shaft must fit in the advertised view at reset."""
    from deploybench.assets.scenes.camshaft_tending.blueprint import CAMERAS

    obs, _ = env.reset(seed=0)
    m, d = env.sim.model, env.sim.data
    view = d.camera(camera)
    width, height = CAMERAS[camera][2]
    half_height = math.tan(math.radians(m.camera(camera).fovy[0]) / 2)
    # The close-up looks into the station-side rack. The wide views cover both.
    stock = obs["rack_stock"][1] if camera == "rack_close" else obs["rack_stock"].ravel()
    for i in stock:
        core = d.geom(f"{env.scene.parts[i]}/core")
        radius, half_length, _ = m.geom(f"{env.scene.parts[i]}/core").size
        axis = core.xmat.reshape(3, 3)[:, 2]
        for sign in (-1, 1):
            end = core.xpos + sign * half_length * axis
            x, y, z = (end - view.xpos) @ view.xmat.reshape(3, 3)
            assert abs(x) + radius < -z * half_height * width / height
            assert abs(y) + radius < -z * half_height


def test_rest_pose_touches_nothing(env):
    env.reset(seed=0)
    assert robot_contacts(env.sim, env.scene) == [] and robot_self_contacts(env.sim, env.scene) == []


def _piece_boxes(m, d, g: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """World bounding boxes of geom ``g``: one for a primitive, one per connected piece of a mesh (a drawn layer
    is one mesh per material made of many separate shapes)."""
    rot = d.geom_xmat[g].reshape(3, 3)
    if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
        centre = d.geom_xpos[g] + rot @ m.geom_aabb[g, :3]
        half = np.abs(rot) @ m.geom_aabb[g, 3:]
        return [(centre - half, centre + half)]
    mesh = int(m.geom_dataid[g])
    v0, nv = int(m.mesh_vertadr[mesh]), int(m.mesh_vertnum[mesh])
    f0, nf = int(m.mesh_faceadr[mesh]), int(m.mesh_facenum[mesh])
    verts = d.geom_xpos[g] + m.mesh_vert[v0 : v0 + nv] @ rot.T
    parent = list(range(nv))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b, c in m.mesh_face[f0 : f0 + nf]:
        ra = find(int(a))
        parent[find(int(b))] = ra
        parent[find(int(c))] = ra
    roots = np.array([find(i) for i in range(nv)])
    return [(verts[roots == r].min(axis=0), verts[roots == r].max(axis=0)) for r in np.unique(roots)]


def test_nothing_in_the_scene_runs_through_anything_else(env):
    """At reset, boxes around every piece of every thing: the conveyor, each rack, each table, each camshaft and
    each thing of the hall (columns, cabinets, shelving parts, bollards, walls). No two of different things overlap
    (a camshaft may touch the rack it stands in), nothing reaches below the floor, no floor line passes under
    anything that stands on the floor, and the robot at rest is clear of everything but its own mounts."""
    from deploybench.assets.environments.plant_surround.model import SurroundGeom, hall_layout

    env.reset(seed=0)
    m, d = env.sim.model, env.sim.data
    floor = env.cfg.floor_z
    robot = {m.body(b).id for b in env.scene.robot_bodies}
    active_parts = {p for p, active in zip(env.scene.parts, env.process.active, strict=True) if active}
    parked_parts = set(env.scene.parts) - active_parts
    supports = {
        (env.scene.parts[i], rack)
        for rack, stock in zip(("rack_l", "rack_r"), env.process.rack_stock, strict=True)
        for i in stock
        if i >= 0
    }
    things: list[str] = []
    lo, hi = [], []
    for g in range(m.ngeom):
        body = int(m.geom_bodyid[g])
        thing = m.body(body).name.split("/")[0]
        if body in robot or body == 0 or thing == "surround":  # the hall comes from its generator's own layout
            continue
        if thing in parked_parts:  # hidden pool bodies are parked above the floor, outside the racks
            continue
        for a, b in _piece_boxes(m, d, g):
            things.append(thing)
            lo.append(a)
            hi.append(b)
    hall, lines = hall_layout(SurroundGeom())
    for name, (a, b) in hall.items():
        things.append("hall/" + name)
        lo.append(a + [0.0, 0.0, floor])
        hi.append(b + [0.0, 0.0, floor])
    assert {"conveyor", "rack_l", "rack_r", "station", "station_far", "hall/machine1"} <= set(things)
    assert active_parts and active_parts <= set(things)
    lo, hi = np.array(lo), np.array(hi)
    assert len(things) > 1500 and lo[:, 2].min() >= floor - 1e-4
    for i in range(len(things)):  # overlap of box i with every later box: positive along all three axes
        depth = (np.minimum(hi[i], hi[i + 1 :]) - np.maximum(lo[i], lo[i + 1 :])).min(axis=1)
        for j in np.nonzero(depth > 1e-4)[0]:
            a, b = sorted((things[i], things[i + 1 + j]))
            if a == b or (a, b) in supports:
                continue  # a single assembly, or a stocked part resting in its rack
            raise AssertionError((a, b, float(depth[j])))
    for x0, x1, y0, y1 in lines:
        under = (lo[:, 2] < floor + 0.03) & (lo[:, 0] < x1) & (hi[:, 0] > x0) & (lo[:, 1] < y1) & (hi[:, 1] > y0)
        assert not under.any(), (sorted({things[k] for k in np.nonzero(under)[0]}), (x0, x1, y0, y1))
    # the robot at rest: at least 20 mm from every shape of the conveyor, the racks and the parts, and from the
    # tables except where an arm's base stands on its table
    fromto = np.zeros(6)
    others = [
        g
        for g in range(m.ngeom)
        if int(m.geom_bodyid[g]) not in robot
        and int(m.geom_bodyid[g]) != 0
        and m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH
        and not m.body(int(m.geom_bodyid[g])).name.startswith("surround")
    ]
    assert len(others) > 500
    for a in (g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in robot):
        base = m.body(int(m.geom_bodyid[a])).name.endswith("/arm")
        for b in others:
            if np.linalg.norm(d.geom_xpos[a] - d.geom_xpos[b]) > m.geom_rbound[a] + m.geom_rbound[b] + 0.02:
                continue
            if base and m.body(int(m.geom_bodyid[b])).name.startswith("station"):
                continue
            gap = mujoco.mj_geomDistance(m, d, a, b, 0.02, fromto)
            assert gap >= 0.02, (m.body(int(m.geom_bodyid[a])).name, m.geom(b).name, gap)
    # nothing of the hall stands within 50 mm of the cell's fixtures (the hall has no collision: a prop there
    # would be passed through by an arm or a part)
    cell = np.array([not t.startswith("hall/") for t in things])
    cell_lo, cell_hi = lo[cell].min(axis=0), hi[cell].max(axis=0)
    for k in np.nonzero(~cell)[0]:
        if np.any(lo[k] > cell_hi + 0.05) or np.any(hi[k] < cell_lo - 0.05):
            continue  # clear of the box around the whole cell
        gap = np.maximum(lo[cell] - hi[k], lo[k] - hi[cell]).max(axis=1)
        assert gap.min() >= 0.05, (things[k], float(gap.min()))


def test_franka_station_builds():
    from deploybench.embodiments import get

    emb = get(PANDA_PAIR)
    model, info = build_scene(CamshaftTaskConfig(), robot=emb, robot_rest=rest_pose(emb))
    assert info.robot_joints and model.nbody > 50


def test_reset_stocks_the_racks_and_is_deterministic(env):
    obs, info = env.reset(seed=3)
    p = env.process
    snap = p.snapshot()
    assert info["events"] == [] and info["robot_contacts"] == []
    n_stock = 2 * env.cfg.rack.n_slots
    assert (obs["rack_stock"] >= 0).all() and len(set(obs["rack_stock"].ravel())) == n_stock
    assert snap.active.sum() == n_stock and (snap.socket_of[snap.active, 0] >= 0).all()  # every part stands
    assert (obs["slat_parts"] == -1).all()  # the line starts empty
    assert not snap.loose.any() and not snap.ground.any()
    obs2, _ = env.reset(seed=3)
    assert np.array_equal(obs["part_pos"], obs2["part_pos"])
    obs3, _ = env.reset(seed=4)
    assert not np.array_equal(obs["part_pos"], obs3["part_pos"])


def test_the_stock_stands_still(env):
    """A part standing in a rack leans on the comb rods and its foot stop: it settles and stays put."""
    env.reset(seed=1)
    p = env.process
    before = p.snapshot()
    _run(env, 5.0)
    after = p.snapshot()
    act = before.active
    assert np.abs(after.pos[act] - before.pos[act]).max() < 1e-3
    assert (after.socket_of[act, 0] >= 0).all()
    w, x, y, z = after.quat[act].T
    axis_z = 2 * (x * z - w * y)  # world z of the part axis (towards the collar)
    down = np.array([p.rack_down_sign(r) for r in after.socket_of[act, 0]])  # collar down (+1) or up (-1)
    lean = np.degrees(np.arccos(np.clip(-down * axis_z, -1.0, 1.0)))
    assert np.all(np.abs(lean - env.cfg.rack.lean_deg) < 1.5)


def test_step_contract_and_observation(env):
    obs, _ = env.reset(seed=0)
    assert env.metadata["control_hz"] == round(1 / CONTROL_DT) == 20
    assert env.action_dim == 16
    hold = env.hold_action()
    obs, reward, terminated, truncated, info = env.step(hold)
    assert (terminated, truncated, reward) == (False, False, 0.0)
    assert obs["time"] == pytest.approx(CONTROL_DT) and obs["part_pos"].shape == (30, 3)
    assert obs["rack_stock"].shape == (2, 5) and obs["slat_parts"].shape == (14,)
    assert obs["carrier_xy"].shape == (14, 2) and obs["tcp_pos"].shape == (2, 3)
    with pytest.raises(ValueError):
        env.step(np.zeros(3))
    with pytest.raises(ValueError):
        env.step(np.full(16, np.nan))


def test_the_line_never_waits_and_holds_its_pace(env):
    """A held robot loads nothing: every pocket reaching the judging line is missed, one every period; the line moves
    towards world +y; the racks keep their stock."""
    env.reset(seed=0)
    p = env.process
    xy0 = p.carrier_xy().copy()
    events = _run(env, 30.0)
    slots = [e for e in events if e["type"] == "slot"]
    assert len(slots) == 4 and all(e["result"] == "missed" for e in slots)
    assert np.diff([e["t"] for e in slots]) == pytest.approx(env.cfg.line.period_s)
    moved = p.carrier_xy() - xy0
    still_in_open = np.abs(moved[:, 1] - 30.0 * env.cfg.speed) < 1e-6
    assert still_in_open.sum() >= 8 and np.allclose(moved[still_in_open, 0], 0.0)
    assert not [e for e in events if e["type"] in ("picked", "spilled", "dropped", "refill")]
    assert (p.rack_stock >= 0).all()


def test_judging_at_the_line(env):
    """Pockets reaching the judging line: seated with the collar towards the robot is loaded (reward 1); collar the
    wrong way or skewed is mis-seated (an assist); an empty pocket is missed."""
    env.reset(seed=0)
    p = env.process
    free = [int(i) for i in np.flatnonzero(~p.active)]
    order = np.argsort(-p.carrier_xy()[:, 1])  # most downstream first
    upstream = [int(k) for k in order if p.carrier_xy()[k][1] < p.judge_xy[1] - 0.02][:4]
    _lay_on_slat(p, free[0], upstream[0])
    _lay_on_slat(p, free[1], upstream[1], collar_to_robot=False)
    _lay_on_slat(p, free[2], upstream[2], skew_deg=20.0)
    # upstream[3] stays empty
    rewards, events = 0.0, []
    for _ in range(round(42.0 / CONTROL_DT)):
        _, reward, _, _, info = env.step(env.hold_action())
        rewards += reward
        events += info["events"]
    by_slat = {e["carrier"]: e for e in events if e["type"] == "slot"}
    assert by_slat[upstream[0]]["result"] == "loaded" and by_slat[upstream[0]]["part"] == free[0]
    assert by_slat[upstream[1]]["result"] == "misseated" and by_slat[upstream[2]]["result"] == "misseated"
    assert by_slat[upstream[3]]["result"] == "missed"
    assert rewards == 1.0
    from deploybench.tasks.camshaft.metrics import summarize

    log = events + [{"type": "session_end", "t": 42.0, "sim_s": 42.0, "wall_s": 1.0, "rtf": 42.0}]
    s = summarize(log, steady_from_s=0.0)  # the whole log, warm-up included
    assert s["counts"]["loaded"] == 1 and s["counts"]["misseated"] == 2
    assert s["metrics"]["assists_per_hour"] == pytest.approx(3600.0 * 2 / 42.0)


def test_stock_starts_clear_of_rack_supports_before_settling(env, monkeypatch):
    p = env.process
    m = env.sim.model
    scratch = mujoco.MjData(m)
    step = env.sim.step
    stocked = set(p.bindings.parts)

    def check(n=1):
        scratch.qpos[:] = env.sim.data.qpos
        mujoco.mj_forward(m, scratch)
        for c in scratch.contact:
            pair = {m.body(m.geom_bodyid[g]).name for g in c.geom}
            assert not (pair & stocked) or c.dist >= 0, (pair, c.dist)
        step(n)

    monkeypatch.setattr(env.sim, "step", check)
    for seed in range(10):
        env.reset(seed=seed)
        assert (p.rack_stock >= 0).all()


def test_the_racks_are_a_supply_refilled_when_low(env):
    """A part that leaves its socket is picked; a rack below ``refill_below`` standing parts is refilled off-scene
    ``restock_s`` later (no robot near it); the refill fills every empty socket."""
    env.reset(seed=2)
    p, sp = env.process, env.cfg.supply
    stock = p.rack_stock[0].copy()
    k_free = [int(k) for k in np.argsort(p.carrier_xy()[:, 1]) if p.carrier_xy()[k][1] > -0.4][:4]
    for i, k in zip(stock[:4], k_free, strict=True):  # take four of five out by hand, onto the line
        _lay_on_slat(p, int(i), k)
    events = _run(env, 1.0)
    picked = [e for e in events if e["type"] == "picked"]
    assert sorted(e["part"] for e in picked) == sorted(int(i) for i in stock[:4]) and {e["rack"] for e in picked} == {0}
    assert (p.rack_stock[0] >= 0).sum() == 1 < sp.refill_below
    events = _run(env, sp.restock_s + 1.0)
    refills = [e for e in events if e["type"] == "refill"]
    assert len(refills) == 1 and refills[0]["rack"] == 0 and refills[0]["n"] == 4
    assert refills[0]["t"] == pytest.approx(sp.restock_s, abs=0.2)
    assert (p.rack_stock >= 0).all()
    snap = p.snapshot()
    assert (snap.socket_of[p.rack_stock[0], 0] == 0).all()  # the new stock stands


def test_refill_waits_for_a_stray_shaft_bridging_the_rack_edge(env):
    env.reset(seed=2)
    p = env.process
    snap = p.snapshot()
    i = p.rack_stock[0, 0]
    snap.socket_of[i] = -1
    snap.quat[i] = [1, 0, 0, 0]  # horizontal, pointing along x
    snap.pos[i] = p._rack_pos[0] + [env.cfg.rack.length / 2 + 0.10, 0, 0.1]
    assert not p._rack_clear(snap, 0)
    snap.pos[i, 0] += 0.25
    assert p._rack_clear(snap, 0)


def test_the_refill_waits_for_the_robot_to_clear_the_rack(env):
    env.reset(seed=2)
    p = env.process
    assert p._rack_clear(p.snapshot(), 0)
    original = p.backend.body_poses

    def robot_in_rack(names):
        pos, quat = original(names)
        if tuple(names) == tuple(p.bindings.robot_bodies):
            pos = np.array(pos, dtype=float)
            pos[0] = p._rack_pos[0] + np.array([0.0, 0.0, 1.0])
        return pos, quat

    p.backend.body_poses = robot_in_rack
    try:
        assert not p._rack_clear(p.snapshot(), 0)
    finally:
        p.backend.body_poses = original


@pytest.fixture(scope="module")
def hold_run(tmp_path_factory):
    return run_session(tmp_path_factory.mktemp("hold") / "run", 30.0, 0, controller="hold")


def test_hold_session_verifies(hold_run):
    ok, problems = verify_run(hold_run)
    assert ok, problems
    man, events, summary = read_run(hold_run)
    assert summary["schema"] == SCHEMA and summary["task_id"] == TASK_ID
    assert man["task_fingerprint"] == recorded_fingerprints()[TASK_ID]
    c = summary["counts"]
    assert c["slots_judged"] == 1 and c["missed"] == 1 and c["loaded"] == 0  # three more fell in the warm-up
    assert summary["clocks"]["rtf"] > 1.0
    assert summary_line(summary).startswith("slats 1  loaded 0  misseated 0  fill 0.000")


def test_random_controller_runs_and_verifies(tmp_path):
    run = run_session(tmp_path / "rnd", 30.0, 1, controller="deploybench.tasks.camshaft.baselines:RandomController")
    ok, problems = verify_run(run)
    assert ok, problems
    man, _, summary = read_run(run)
    assert man["controller"]["name"] == "random" and summary["counts"]["slots_judged"] >= 1


def test_same_seed_and_actions_give_the_same_events(tmp_path):
    a = run_session(tmp_path / "a", 20.0, 2, controller="deploybench.tasks.camshaft.baselines:RandomController")
    b = run_session(tmp_path / "b", 20.0, 2, controller="deploybench.tasks.camshaft.baselines:RandomController")
    assert _comparable(read_run(a)[1]) == _comparable(read_run(b)[1])


def test_expert_runs_through_the_runner(tmp_path):
    run = run_session(tmp_path / "ex", 15.0, 0, controller="deploybench.tasks.camshaft.expert:ScriptedExpert")
    ok, problems = verify_run(run)
    assert ok, problems
    man, events, _ = read_run(run)
    assert man["controller"]["name"] == "camshaft_scripted_expert"
    assert any(e["type"] == "controller" and "insert" in e["state"] for e in events)  # it reached into the racks
    assert any(e["type"] == "picked" for e in events)


def test_the_grippers_hold_firmly(env):
    """Dressed grippers with the firm grip: hard, overdamped pads whose contact starts a margin ahead of them,
    and a stiff coupling between the two fingers (``workcell_common.dress_grippers``)."""
    from deploybench.assets.scenes.workcell_common import FIRM_PAD_SOLREF, HARD_PAD_SOLIMP

    m = env.sim.model
    for side in ("left", "right"):
        for pad in ("left_pad", "right_pad"):
            g = m.geom(f"robot/{side}/{pad}")
            assert np.allclose(g.solref, FIRM_PAD_SOLREF) and np.allclose(g.solimp, HARD_PAD_SOLIMP)
            assert g.margin[0] == pytest.approx(0.0017 * 0.7)  # 1.2 mm ahead of the pad box
            drawn = [k for k in range(m.ngeom) if m.geom_bodyid[k] == g.bodyid[0] and m.geom_contype[k] == 0]
            assert drawn == []  # nothing is drawn on the fingertips
    eqs = [k for k in range(m.neq) if m.eq_type[k] == mujoco.mjtEq.mjEQ_JOINT]
    assert len(eqs) == 2 and all(np.allclose(m.eq_solimp[k], HARD_PAD_SOLIMP) for k in eqs)


def test_the_expert_loads_the_line_without_sinking_into_anything():
    """The expert's first cycles: parts taken out of both racks and seated on the line, none lost, and no robot geom
    more than 1.5 mm into a camshaft, a rack or the conveyor (before the grip fix the jaws sank up to 29 mm)."""
    from deploybench.tasks.camshaft.expert import ScriptedExpert

    e = make_env()
    try:
        m, d = e.sim.model, e.sim.data
        robot = {m.body(b).id for b in e.scene.robot_bodies}
        worst = [0.0]
        touched: set[str] = set()
        links: set[str] = set()
        step = e.process.physics_step

        def scan() -> None:
            step()
            for c in d.contact[: d.ncon]:
                b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
                if (b1 in robot) != (b2 in robot):
                    links.add(m.body(b1 if b1 in robot else b2).name)
                    worst[0] = min(worst[0], float(c.dist))
                    touched.add(m.body(b2 if b1 in robot else b1).name.split("/")[0].rstrip("0123456789"))
                elif b1 in robot:
                    touched.add("robot")

        e.process.physics_step = scan
        obs, _ = e.reset(seed=0)
        ex = ScriptedExpert()
        ex.reset(e, obs)
        events = []
        for _ in range(round(42.0 / CONTROL_DT)):
            obs, _, _, _, info = e.step(ex.act(obs))
            events += info["events"]
        stats = ex.stats()
        assert stats["picks"] >= 4 and stats["placed"] >= 4 and stats["lost"] == 0
        assert {e_["rack"] for e_ in events if e_["type"] == "picked"} == {0, 1}  # both arms, both racks
        assert [e_["result"] for e_ in events if e_["type"] == "slot"].count("loaded") >= 2
        assert not [e_ for e_ in events if e_["type"] == "slot" and e_["result"] == "misseated"]
        assert worst[0] > -0.0015
        # in these cycles the robot touches camshafts only: no fixture, no table, and not itself
        assert touched == {"camshaft_"}
        # A skewed shaft could reach the wrist camera after the first rack
        # refill, even though the other body was still the grasped part.
        for _ in range(round((120 - 42) / CONTROL_DT)):
            obs, *_ = e.step(ex.act(obs))
        assert touched == {"camshaft_"}
        assert all(name.endswith(("_pad", "_finger")) for name in links), links
        assert e.process.counts["refills"] >= 2
    finally:
        e.close()


def test_the_plant_surroundings_never_touch_the_physics(env):
    m = env.sim.model
    for g in range(m.ngeom):
        if m.body(int(m.geom_bodyid[g])).name.startswith("surround"):
            assert m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0


def test_parts_of_one_type_share_their_model_files():
    from deploybench.assets.scenes.camshaft_tending.workcell import part_shapes

    cfg = CamshaftTaskConfig()
    shapes = part_shapes(cfg)
    assert len(shapes) == cfg.part.n_pool and len(set(shapes)) == cfg.part.n_types


def test_a_misplaced_shaft_can_physically_displace_another(env):
    env.reset(seed=0)
    p = env.process
    i, j = np.flatnonzero(~p.active)[:2]
    # Deliberately overlap two parallel shafts in free space away from all fixtures.
    for index, y in ((i, 0.0), (j, 0.020)):
        p._place(index, np.array([0.62, y, 1.0]), np.array([1.0, 0, 0, 0]))
    names = (p.bindings.parts[i], p.bindings.parts[j])
    assert names in env.sim.contacts()
    env.sim.step(2)
    pos, _ = env.sim.body_poses(names)
    assert pos[1, 1] - pos[0, 1] > 0.020


def test_expert_compensates_a_skewed_grasp_in_both_racks(env):
    from deploybench.tasks.camshaft.expert import ScriptedExpert
    from deploybench.tasks.common.control import quat_matrix

    obs, _ = env.reset(seed=0)
    expert = ScriptedExpert()
    expert.reset(env, obs)
    for arm in expert.arms:
        tcp = obs["tcp_quat"][arm.index]
        for skew in (-0.1, 0.1):
            in_tool = np.array([-np.sqrt(1 - skew**2), skew, 0.0])
            axis = env.process.rack_down_sign(arm.rack) * quat_matrix(tcp) @ in_tool
            command = expert._place_quat(arm, tcp, axis)
            np.testing.assert_allclose(quat_matrix(command) @ in_tool, [1 if arm.flip else -1, 0, 0], atol=1e-8)


def test_judge_rejects_falling_and_already_credited_shafts(env):
    env.reset(seed=0)
    p = env.process
    i = int(np.flatnonzero(~p.active)[0])
    k = 5
    _lay_on_slat(p, i, k)  # the shaft begins 2 mm above its final seat
    snap = p.snapshot()
    assert snap.seated[i]  # close enough geometrically, but in free fall
    p._judge(snap, k, p.time)
    assert p.counts["loaded"] == 0
    _run(env, 0.5)
    p._judge(p.snapshot(), k, p.time)
    assert p.counts["loaded"] == 1
    p._judge(p.snapshot(), k, p.time)
    assert p.counts["loaded"] == 1
    # A new shaft recycled through the same body should still count.
    p._park(i)
    _lay_on_slat(p, i, k)
    _run(env, 0.5)
    p._judge(p.snapshot(), k, p.time)
    assert p.counts["loaded"] == 2


def test_shared_base_cannot_span_the_conveyor():
    from deploybench.embodiments import get

    with pytest.raises(ValueError, match="requires two independent arms"):
        build_scene(CamshaftTaskConfig(), robot=get("franka_fr3_duo_robotiq2f85"))


@pytest.mark.slow
def test_opposing_pandas_keep_serving_both_racks_after_the_second_refill(tmp_path):
    """Joint drift used to strand the empty arms at the stops around 180 s."""
    from deploybench.evaluation.audit_cycle import Audit
    from deploybench.tasks.camshaft.expert import ScriptedExpert

    expert = ScriptedExpert()
    audit = Audit(expert, tmp_path, poses=False)
    run = run_session(tmp_path, 240.0, 0, robot=PANDA_PAIR, controller=audit)
    audit.finish()
    _, events, summary = read_run(run)
    assert verify_run(run)[0]
    assert summary["counts"]["rack_refills"] >= 4
    assert {ev["rack"] for ev in events if ev["type"] == "picked" and ev["t"] > 200} == {0, 1}
    assert any(ev.get("result") == "loaded" and ev["t"] > 220 for ev in events)
    assert expert.stats()["lost"] == 0
    assert not expert.stats().get("abort_insert")
    assert summary["counts"]["misseated"] == summary["counts"]["spilled"] == summary["counts"]["dropped"] == 0
    assert audit.result["steps"] == round(240.0 / audit.result["dt"])
    for contact in audit.result["contacts"]:
        a, b = contact["pair"]
        assert a.startswith("camshaft_") and b.endswith("_pad"), contact


def test_iiwa_grip_does_not_rock_during_first_transfer(monkeypatch):
    """The waiting shaft used to rock back and forth at ~9 Hz despite a steady wrist."""
    from contextlib import closing

    from deploybench.embodiments.catalog import KUKA_PAIR
    from deploybench.tasks.camshaft.expert import ScriptedExpert

    with closing(make_env(robot=KUKA_PAIR.id)) as env:
        obs, _ = env.reset(seed=0)
        expert = ScriptedExpert()
        expert.reset(env, obs)
        axes = {"left": [], "right": []}
        step = env.sim.step

        def measure(n=1):
            step(n)
            for arm in expert.arms:
                if arm.state != "turn":
                    continue
                shaft = env.sim.data.body(env.scene.parts[arm.target]).xmat.reshape(3, 3)[:, 0]
                grip = env.sim.data.body(f"robot/{arm.name}/gripper/base").xmat.reshape(3, 3)
                axes[arm.name].append(grip.T @ shaft)

        monkeypatch.setattr(env.sim, "step", measure)
        for _ in range(round(14 / CONTROL_DT)):
            obs, *_ = env.step(expert.act(obs))
        assert expert.stats()["placed"] >= 1
        for samples in axes.values():
            assert len(samples) >= 3 / env.sim.dt
            # A chord on the unit sphere measures the shaft's orientation change
            # independently of the intended motion of the arm.
            changes = np.linalg.norm(np.diff(samples, axis=0), axis=1)
            assert np.percentile(changes, 95) < 2 * math.sin(math.radians(0.15) / 2)


def test_preview_requires_both_journals_on_the_same_carrier_once():
    from deploybench.evaluation.orders import preview_config, progress

    env = make_env(task_cfg=preview_config(TASK_ID))
    try:
        env.reset(seed=0)
        p = env.process
        i, k = int(p.rack_stock[1, 0]), 5
        _lay_on_slat(p, i, k)
        _run(env, 0.5)
        m, d = env.sim.model, env.sim.data
        end = m.geom(f"{p.bindings.parts[i]}/journal4")
        mask = end.contype[0], end.conaffinity[0]
        end.contype[0] = end.conaffinity[0] = 0
        mujoco.mj_forward(m, d)
        snap = p.snapshot()
        assert snap.seated[i]
        assert any(set(pair) == {p.bindings.parts[i], p.bindings.carrier_bodies[k]} for pair in env.sim.contacts())
        p._judge(snap, k, p.time)
        assert p.counts["misseated"] == 1 and progress(TASK_ID, env).units == 0
        end.contype[0], end.conaffinity[0] = mask
        mujoco.mj_forward(m, d)
        assert not env._journal_support(i, k + 1)
        p._judge(snap, k, p.time)
        p._judge(snap, k, p.time)
        assert p.loaded_by_rack == [0, 1]
        assert progress(TASK_ID, env).units == 1
    finally:
        env.close()


@pytest.mark.skipif(os.getenv("DEPLOYBENCH_TEST_STEEL") != "1", reason="requires Steel and CUDA")
def test_steel_preview_requires_solved_support_at_both_ends(monkeypatch):
    from deploybench.evaluation.orders import preview_config, progress

    env = make_env(backend="steel", task_cfg=preview_config(TASK_ID))
    try:
        env.reset(seed=0)
        p = env.process
        i, k = int(p.rack_stock[1, 0]), 5
        _lay_on_slat(p, i, k)
        _run(env, 0.5)
        snap = p.snapshot()
        assert snap.seated[i] and env._journal_support(i, k)
        assert not env._journal_support(i, k + 1)
        end = env.sim.model.geom(f"{p.bindings.parts[i]}/journal4").id
        measured = list(env.sim.geom_contact_metrics())
        with monkeypatch.context() as patch:
            patch.setattr(
                env.sim,
                "geom_contact_metrics",
                lambda: ((a, b, depth, 0 if end in (a, b) else force) for a, b, depth, force in measured),
            )
            p._judge(snap, k, p.time)
            assert p.counts["misseated"] == 1 and progress(TASK_ID, env).units == 0
        p._judge(snap, k, p.time)
        p._judge(snap, k, p.time)
        assert p.loaded_by_rack == [0, 1] and progress(TASK_ID, env).units == 1
    finally:
        env.close()
