"""Lane batching semantics without Newton or CUDA. A fake engine advances a counter instead of physics."""

import copy
import multiprocessing as mp
import threading

import numpy as np
import pytest

mj = pytest.importorskip("mujoco")
from deploybench.sim.steel_lane import FAMILIES, START, STOP, Engine, Port, SharedRows, SteelLane  # noqa: E402

pytestmark = pytest.mark.mujoco

XML = """
<mujoco>
  <option timestep="0.005"/>
  <worldbody>
    <geom type="plane" size="1 1 .1"/>
    <body name="arm"><joint name="hinge" axis="0 1 0"/><geom size=".02" pos=".1 0 1"/></body>
    <body name="part" pos="0 0 .5"><freejoint/><geom size=".05" pos="0 0 .01"/></body>
  </worldbody>
  <actuator><position joint="hinge" kp="10" kv="1"/></actuator>
</mujoco>"""


class Counter:
    """Adds one to the hinge per step, so a lane can count the physics it received."""

    def __init__(self, model, worlds):
        self.worlds = worlds
        q = np.tile(np.append(model.qpos0, 0.0), (worlds, 1)).astype(np.float32)
        q[:, 4:8] = [0, 0, 0, 1]  # xyzw
        v = np.zeros((worlds, model.nv), np.float32)
        shapes = np.ones((worlds, model.ngeom), np.int32)
        self.host = dict(q=q, qd=v, target_q=q.copy(), target_qd=v.copy(), groups=shapes)
        self.host.update(gravity=np.zeros((worlds, 2), bool), lower=v.copy(), upper=v.copy())
        self.q, self.qd = q.copy(), v.copy()
        self.flags = np.zeros(worlds, bool)
        self.steps, self.writes, self.resets = [], [], []

    def upload(self, name):
        pass

    def write_states(self, worlds):
        self.writes.append(list(worlds))
        self.q[worlds], self.qd[worlds] = self.host["q"][worlds], self.host["qd"][worlds]

    def reset_solver(self, worlds):
        self.resets.append(list(worlds))
        self.flags[worlds] = False

    def step(self, n):
        self.steps.append(n)
        self.q[:, 0] += n

    def overflowed(self):
        return self.flags.copy()

    def check(self):
        if self.flags.any():
            raise RuntimeError("dropped")

    def solved_contacts(self, world):
        return np.zeros(0, dtype=[("a", "i4"), ("b", "i4"), ("depth", "f4"), ("force", "f4")])

    probe_contacts = solved_contacts

    def new_store(self):
        return self.q.copy(), self.qd.copy()

    def live_store(self):
        return self.q, self.qd

    def copy_worlds(self, worlds, source, target):
        for a, b in zip(source, target, strict=True):
            b[worlds] = a[worlds]


@pytest.fixture
def rig():
    model = mj.MjModel.from_xml_string(XML)
    batch = Counter(model, 2)
    layout = {k: (v.shape, v.dtype.str) for k, v in batch.host.items()}
    layout |= {"q_out": layout["q"], "qd_out": layout["qd"], "dirty": ((2, len(FAMILIES)), "|u1")}
    shared = SharedRows(layout)
    shared.arrays["dirty"][:] = 0
    template = {k: v[0].copy() for k, v in batch.host.items()}
    ends = [mp.Pipe() for _ in range(2)]
    engine = Engine(batch, [a for a, _ in ends], shared.arrays, align=20)
    thread = threading.Thread(target=engine.run)
    thread.start()
    ports = [Port(ends[i][1], {k: v[i] for k, v in shared.arrays.items()}, template) for i in range(2)]

    def lane(i):
        return SteelLane(model, ports[i], np.array([-1, 0, 1]), np.arange(model.ngeom), np.array([0]))

    yield engine, batch, ports, lane
    for port in ports:
        port.conn.close()
    thread.join(timeout=10)
    assert not thread.is_alive()
    for port in ports:
        port.rows.clear()
    shared.close()


def test_steps_wait_for_a_read_and_match_the_requested_count(rig):
    engine, batch, ports, lane = rig
    sim = lane(0)
    ports[0].request(START)
    sim.reset()
    batch.steps.clear()
    for _ in range(7):
        sim.step()
    assert not batch.steps  # Nothing read the state yet.
    assert sim.joint_position("hinge") == 7
    assert sim.time() == pytest.approx(7 * 0.005)
    assert batch.steps == [7]
    # A new command must not reach the steps that preceded it.
    sim.step(3)
    sim.drive_joint("hinge", 0.5)
    assert batch.steps == [7, 3]
    sim.step(2)
    assert sim.joint_position("hinge") == 12
    assert engine.rows["target_q"][0, 0] == pytest.approx(0.5)


def test_lanes_advance_by_the_shortest_request(rig):
    _, batch, ports, lane = rig
    sims = [lane(0), lane(1)]
    barrier = threading.Barrier(2)
    seen = {}

    def run(i, counts):
        barrier.wait()
        ports[i].request(START)
        sims[i].reset()
        values = []
        for n in counts:
            sims[i].step(n)
            values.append(sims[i].joint_position("hinge"))
        ports[i].request(STOP)
        seen[i] = values

    threads = [threading.Thread(target=run, args=(i, c)) for i, c in enumerate([(7, 6, 7), (10, 10, 10)])]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert seen == {0: [7, 13, 20], 1: [10, 20, 30]}


def test_reset_discards_pending_steps_and_touches_one_world(rig):
    _, batch, ports, lane = rig
    sim = lane(1)
    ports[1].request(START)
    sim.reset()
    sim.step(4)
    assert sim.joint_position("hinge") == 4
    sim.step(5)
    batch.writes.clear()
    batch.resets.clear()
    sim.reset()
    sim.step(2)
    assert sim.joint_position("hinge") == 2
    assert batch.writes == [[1]] and batch.resets == [[1]]


def test_hidden_body_changes_only_its_own_row(rig):
    engine, _, ports, lane = rig
    sim = lane(0)
    ports[0].request(START)
    sim.reset()
    sim.set_body_visible("part", False)
    assert engine.rows["groups"][0].tolist() == [1, 1, 0]
    assert engine.rows["gravity"][0].tolist() == [False, True]
    sim.reset()
    assert engine.rows["groups"][0].tolist() == [1, 1, 1]
    assert not engine.rows["gravity"][0].any()


def test_capacity_loss_fails_only_the_flagged_lane(rig):
    _, batch, ports, lane = rig
    sim = lane(0)
    ports[0].request(START)
    sim.reset()
    sim.step()
    _ = sim.data
    batch.flags[0] = True
    sim.step()
    with pytest.raises(RuntimeError, match="dropped"):
        _ = sim.data
    with pytest.raises(RuntimeError, match="dropped"):
        ports[0].request(STOP)
    # The world recovers on its next episode.
    ports[0].request(START)
    sim.reset()
    sim.step()
    assert sim.joint_position("hinge") == 1
    ports[0].request(STOP)


def test_released_textures_keep_the_rest_of_the_model():
    from deploybench.sim.steel_lane import release_textures

    texture = """<asset><texture name="t" type="2d" builtin="checker" rgb1="1 1 1" rgb2=".5 .5 .5"
        width="512" height="512"/></asset><worldbody>"""
    model = mj.MjModel.from_xml_string(XML.replace("<worldbody>", texture))
    before = {
        k: getattr(model, k).copy() for k in ("body_mass", "geom_size", "jnt_axis", "actuator_biasprm", "tex_adr")
    }
    assert model.tex_data.all()
    release_textures(model)
    assert not model.tex_data[4096:-4096].any()
    for key, value in before.items():
        np.testing.assert_array_equal(getattr(model, key), value)
    release_textures(mj.MjModel.from_xml_string(XML))  # No textures at all.


@pytest.fixture
def planners():
    """Two lanes with live and preview worlds."""
    model = mj.MjModel.from_xml_string(XML)
    batches = [Counter(model, 2) for _ in range(2)]
    layout = {k: (v.shape, v.dtype.str) for k, v in batches[0].host.items()}
    layout |= {"q_out": layout["q"], "qd_out": layout["qd"], "dirty": ((2, len(FAMILIES)), "|u1")}
    shared = [SharedRows(layout) for _ in batches]
    for rows in shared:
        rows.arrays["dirty"][:] = 0
    template = {k: v[0].copy() for k, v in batches[0].host.items()}
    ends = [mp.Pipe() for _ in range(2)]
    preview = (batches[1], shared[1].arrays)
    engine = Engine(batches[0], [a for a, _ in ends], shared[0].arrays, align=1, preview=preview)
    thread = threading.Thread(target=engine.run)
    thread.start()
    ports = [
        [Port(ends[i][1], {k: v[i] for k, v in rows.arrays.items()}, template, g) for g, rows in enumerate(shared)]
        for i in range(2)
    ]

    def lane(i):
        sim = SteelLane(model, ports[i][0], np.array([-1, 0, 1]), np.arange(model.ngeom), np.array([0]))
        sim.preview_port = ports[i][1]
        return sim

    yield engine, ports, lane
    for live, _ in ports:
        live.conn.close()
    thread.join(timeout=10)
    assert not thread.is_alive()
    for pair in ports:
        for port in pair:
            port.rows.clear()
    for rows in shared:
        rows.close()


def test_planning_freezes_only_its_own_live_world(planners):
    from deploybench.sim.steel_lane import LanePreview

    engine, ports, lane = planners
    sims = [lane(0), lane(1)]
    for i in (0, 1):
        ports[i][0].request(START)
    entered, finished = threading.Event(), threading.Event()
    seen = {}

    def plan():
        sim = sims[0]
        sim.reset()
        sim.step(5)
        seen["before"] = sim.joint_position("hinge")
        preview = LanePreview(sim)
        preview.restore(sim)
        entered.set()
        assert finished.wait(10)  # The other lane completes its live steps meanwhile.
        preview.step(7)
        seen["branch"] = [preview.joint_position("hinge")]
        preview.checkpoint()
        saved = copy.copy(preview)
        saved.data = copy.copy(preview.data)
        for n in (2, 4):
            preview.restore(saved)
            preview.step(n)
            seen["branch"].append(preview.joint_position("hinge"))
        preview.restore(sim)
        seen["branch"].append(preview.joint_position("hinge"))
        sim.step(1)
        seen["live"] = sim.joint_position("hinge")
        ports[0][0].request(STOP)

    def run():
        sim = sims[1]
        sim.reset()
        sim.step(5)
        _ = sim.data
        assert entered.wait(10)
        for _ in range(20):
            sim.step(10)
            _ = sim.data
        seen["other"] = sim.joint_position("hinge")
        finished.set()
        ports[1][0].request(STOP)

    threads = [threading.Thread(target=target, daemon=True) for target in (plan, run)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=20)
        assert not thread.is_alive()
    assert seen == {"before": 5, "branch": [12, 14, 16, 5], "live": 6, "other": 205}
    assert engine.preview_steps == 13
