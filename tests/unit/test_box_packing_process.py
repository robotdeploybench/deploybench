"""PackingProcess on a kinematic mock backend: supplies, judging, assists, carton changeover, restock."""

import math

import numpy as np
import pytest

from deploybench.tasks.box_packing.config import SIM_DT, BoxPackingTaskConfig
from deploybench.tasks.box_packing.dynamics import PackingProcess, ProcessBindings, park_grid
from deploybench.tasks.box_packing.metrics import summarize

N_STEP_CHECK = 5  # one check every 5 physics steps (50 ms at dt = 0.01)
ALONG_X = np.array([math.cos(-math.pi / 4), 0.0, 0.0, math.sin(-math.pi / 4)])  # local y -> world x


def _yaw(deg: float) -> np.ndarray:
    a = math.radians(deg) / 2
    return np.array([math.cos(a), 0.0, 0.0, math.sin(a)])


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ]
    )


class MockBackend:
    """Bodies stay where they are put; no physics."""

    name = "mock"

    def __init__(self, dt: float = SIM_DT) -> None:
        self.dt = dt
        self.n_steps = 0
        self.pos: dict[str, np.ndarray] = {}
        self.quat: dict[str, np.ndarray] = {}
        self.visible: dict[str, bool] = {}
        self.touching = []

    def step(self, n: int = 1) -> None:
        self.n_steps += n

    def time(self) -> float:
        return self.n_steps * self.dt

    def set_time(self, t: float) -> None:
        self.n_steps = round(t / self.dt)

    def reset(self) -> None:
        self.n_steps = 0

    def contacts(self):
        return self.touching

    def body_poses(self, bodies):
        return np.array([self.pos.get(b, np.zeros(3)) for b in bodies]), np.array(
            [self.quat.get(b, np.array([1.0, 0, 0, 0])) for b in bodies]
        )

    def set_body_pose(self, body, pos, quat) -> None:
        self.pos[body] = np.array(pos, dtype=float)
        self.quat[body] = np.array(quat, dtype=float)

    def set_body_visible(self, body, visible) -> None:
        self.visible[body] = bool(visible)


class Session:
    def __init__(self, seed: int = 0, cfg=None, **judge) -> None:
        self.cfg = cfg or BoxPackingTaskConfig()
        for k, v in judge.items():
            setattr(self.cfg.judge, k, v)
        self.cfg.judge.settle_steps = 0
        self.be = MockBackend()
        self.events: list[dict] = []
        n = self.cfg.box.n_pool
        b = ProcessBindings(
            boxes=tuple(f"box_{i:03d}" for i in range(n)),
            carton_body="carton",
            robot_bodies=frozenset({"finger"}),
            carton_pos=(self.cfg.layout.carton_x, self.cfg.layout.carton_y, 0.0),
            park_slots=park_grid(n, self.cfg.floor_z),
        )
        self.b = b
        self.p = PackingProcess(self.cfg, self.be, b, self.events.append)
        self.p.reset(seed)

    def run(self, seconds: float) -> None:
        for _ in range(round(seconds / SIM_DT)):
            self.p.physics_step()

    def put(self, i: int, pos, quat=None) -> None:
        self.be.set_body_pose(self.b.boxes[i], pos, ALONG_X if quat is None else quat)

    def pos(self, i: int) -> np.ndarray:
        return self.be.pos[self.b.boxes[i]]

    def active_in_supply(self, side: int) -> list[int]:
        snap = self.p.snapshot()
        return [int(i) for i in np.flatnonzero(snap.supply_side == side)]

    def kinds(self, kind: str) -> list[dict]:
        return [e for e in self.events if e["type"] == kind]


def _slot(s: Session, side: int, k: int, layer: int) -> np.ndarray:
    return np.array(s.cfg.carton_slot(side, k, layer))


def test_reset_fills_both_supplies_and_an_empty_carton():
    s = Session()
    snap = s.p.snapshot()
    assert s.p.active.sum() == 2 * s.cfg.supply_per_side == 48
    assert (snap.supply_side == 0).sum() == (snap.supply_side == 1).sum() == 24
    assert s.p.carton_present and s.p.carton_count == 0
    assert s.be.visible["carton"] is True
    # left supply boxes lie on the left (+y), lengthwise along x, flat
    for i in s.active_in_supply(0):
        assert s.pos(i)[1] > 0.25 and s.pos(i)[2] < 0.17


def test_supply_scatter_depends_on_the_seed_only():
    a, b, c = Session(seed=1), Session(seed=1), Session(seed=2)
    pa, pb, pc = (np.array([x.pos(i) for i in range(48)]) for x in (a, b, c))
    np.testing.assert_array_equal(pa, pb)
    assert np.abs(pa - pc).max() > 1e-4


def test_a_flat_aligned_box_at_rest_is_packed_after_the_hold_time_and_only_once():
    s = Session()
    s.run(0.1)  # a first check sees the boxes in their supplies
    i = s.active_in_supply(0)[0]
    s.put(i, _slot(s, 0, 0, 0))
    s.run(0.3)
    assert not s.kinds("packed")  # not held long enough (and the first check cannot know it rests)
    s.run(1.0)
    packed = s.kinds("packed")
    assert len(packed) == 1 and packed[0]["art"] == i and packed[0]["layer"] == 0 and packed[0]["half"] == 0
    s.run(2.0)
    assert len(s.kinds("packed")) == 1 and s.p.carton_count == 1
    assert [e["art"] for e in s.kinds("picked")] == [i]  # it left the supply


def test_second_layer_and_other_half():
    s = Session()
    a, b = s.active_in_supply(0)[0], s.active_in_supply(1)[0]
    s.put(a, _slot(s, 0, 0, 1))
    s.put(b, _slot(s, 1, 1, 0))
    s.run(1.5)
    layers = {e["art"]: (e["layer"], e["half"]) for e in s.kinds("packed")}
    assert layers == {a: (1, 0), b: (0, 1)}


@pytest.mark.parametrize("case", ["tilted", "yawed", "five_layers", "outside_wall", "moving"], ids=lambda c: c)
def test_invalid_boxes_are_not_packed(case):
    s = Session()
    i = s.active_in_supply(0)[0]
    pos, quat = _slot(s, 0, 0, 0), ALONG_X
    if case == "tilted":
        a = math.radians(30) / 2
        quat = _qmul(np.array([math.cos(a), math.sin(a), 0.0, 0.0]), ALONG_X)  # 30 deg about x
    elif case == "yawed":
        quat = _qmul(_yaw(25.0), ALONG_X)
    elif case == "five_layers":
        pos = _slot(s, 0, 0, s.cfg.carton.layers - 1) + np.array([0, 0, 0.03])
    elif case == "outside_wall":
        pos = pos + np.array([0.0, 0.4, 0.0])  # beside the carton (it becomes a loose box)
    s.put(i, pos, quat)
    if case == "moving":
        for _ in range(50):
            s.p.physics_step()
            s.put(i, s.pos(i) + np.array([0.0, 0.002, 0.0]), quat)  # 2 mm per step: never at rest
    s.run(1.0)
    assert not s.kinds("packed")


def test_box_knocked_out_of_the_pattern_is_unpacked():
    s = Session()
    i = s.active_in_supply(0)[0]
    s.put(i, _slot(s, 0, 0, 0))
    s.run(1.5)
    assert len(s.kinds("packed")) == 1
    s.put(i, _slot(s, 0, 0, 0), _qmul(_yaw(40.0), ALONG_X))  # pushed askew in the carton
    s.run(0.2)
    assert len(s.kinds("unpacked")) == 1 and s.p.carton_count == 0
    s.run(5.0)  # an invalid box at rest in the carton is taken out by a human
    assert [e["art"] for e in s.kinds("rework")] == [i] and not s.p.active[i]


def test_loose_box_on_the_bench_is_spilled_and_a_floor_box_is_dropped():
    s = Session()
    a, b = s.active_in_supply(0)[:2]
    s.put(a, [0.57, 0.26, 0.014])  # on the bench between the carton and the left supply
    s.put(b, [0.5, 0.0, -0.85])  # on the floor
    s.run(1.3)
    assert [e["art"] for e in s.kinds("dropped")] == [b]
    s.run(3.5)
    assert [e["art"] for e in s.kinds("spilled")] == [a]
    assert not s.p.active[a] and not s.p.active[b]
    c = s.p.counts
    assert c["spilled"] == c["dropped"] == 1


def _fill_carton(s: Session) -> list[int]:
    """Put the whole batch (both supplies) in the carton's slots."""
    c = s.cfg.carton
    slots = [(side, k, layer) for layer in range(c.layers) for side in (0, 1) for k in range(c.cols)]
    boxes = s.active_in_supply(0) + s.active_in_supply(1)
    for i, slot in zip(boxes, slots, strict=True):
        s.put(i, _slot(s, *slot))
    s.run(1.0)
    return boxes


def test_a_full_carton_ends_the_task_and_stays():
    s = Session()
    boxes = _fill_carton(s)
    assert not s.kinds("carton_complete")
    assert s.p.carton_present and s.p.active[boxes].all()
    assert not s.p.done  # the arms get finish_s to clear the carton
    s.run(s.cfg.carton.finish_s)
    done = s.kinds("carton_complete")
    assert len(done) == 1 and done[0]["n"] == s.cfg.carton.capacity == len(boxes)
    assert s.p.done and s.p.counts["cartons"] == 1
    s.run(s.cfg.supply.restock_s + 1.0)
    assert not s.kinds("supplied")  # one batch: nothing new arrives


def test_only_boxes_a_human_removed_come_back_unless_something_is_over_the_supply():
    s = Session()
    first, *rest = s.active_in_supply(0)
    s.put(first, [0.5, 0.0, -0.85])  # on the floor: a human picks it up
    for i in rest:
        s.put(i, [0.5, 0.0, 0.5])  # lifted out and held in the air: the supply is empty
    held = s.active_in_supply(1)[0]
    s.put(held, [s.cfg.layout.carton_x, s.cfg.layout.supply_y, 0.2])  # a box held over the left supply
    s.run(s.cfg.supply.restock_s + 2.0)
    assert [e["art"] for e in s.kinds("dropped")] == [first] and not s.kinds("supplied")
    s.put(held, [0.5, 0.0, 0.5])
    s.run(0.2)
    assert [(e["side"], e["n"]) for e in s.kinds("supplied")] == [(0, 1)]


def test_events_are_time_ordered_and_summary_uses_only_the_log():
    s = Session()
    s.run(0.1)
    i = s.active_in_supply(0)[0]
    s.put(i, _slot(s, 0, 0, 0))
    s.run(2.0)
    log = [*s.events, {"type": "session_end", "t": s.p.time, "sim_s": s.p.time, "wall_s": 1.0, "rtf": 2.0}]
    times = [e["t"] for e in log]
    assert times == sorted(times)
    summ = summarize(log)
    assert summ["counts"]["packed"] == 1 and summ["counts"]["picked"] == 1
    assert s.p.counts["packed"] == 1


def test_the_process_does_not_import_a_simulator():
    import subprocess
    import sys

    code = "import sys, deploybench.tasks.box_packing.dynamics; assert 'mujoco' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)


def test_losing_one_box_restarts_the_entire_finish_interval():
    s = Session()
    boxes = _fill_carton(s)
    c = s.cfg.carton
    s.put(boxes[-1], [0.5, 0.0, 0.5])
    s.run(c.finish_s)
    assert s.p.carton_count == c.capacity - 1
    assert not s.p.done and not s.kinds("carton_complete")
    s.put(boxes[-1], _slot(s, 1, c.cols - 1, c.layers - 1))
    s.run(c.finish_s)
    assert not s.p.done
    s.run(1.0)
    assert s.p.done and len(s.kinds("carton_complete")) == 1


def test_regrasping_a_packed_box_restarts_both_release_and_finish_windows():
    s = Session()
    i = _fill_carton(s)[-1]
    s.be.touching = [("finger", s.b.boxes[i])]
    s.run(s.cfg.carton.finish_s)
    assert not s.p.done and s.p.carton_count == 47
    assert [e["art"] for e in s.kinds("unpacked")] == [i]
    s.be.touching = []
    s.run(s.cfg.judge.pack_hold_s)
    assert s.p.carton_count == 47
    s.run(s.cfg.carton.finish_s)
    assert s.p.carton_count == 48 and not s.p.done
    s.run(0.1)
    assert s.p.done


def test_a_shift_within_the_slot_restarts_the_finish_timer():
    s = Session()
    i = _fill_carton(s)[-1]
    s.put(i, s.pos(i) + [0.002, 0, 0])
    s.run(s.cfg.carton.finish_s)
    assert s.p.carton_count == 48 and not s.p.done
    s.run(0.1)
    assert s.p.done


@pytest.mark.parametrize("kind", ["rework", "spilled", "dropped"])
def test_assists_never_remove_a_box_from_the_gripper(kind):
    s = Session()
    i = s.active_in_supply(0)[0]
    pos, delay = {
        "rework": (_slot(s, 0, 0, 0), s.cfg.judge.rework_s),
        "spilled": ([0.57, 0.26, 0.014], s.cfg.judge.loose_recycle_s),
        "dropped": ([0.5, 0.0, -0.85], s.cfg.judge.drop_recycle_s),
    }[kind]
    s.put(i, pos, _yaw(0))
    s.run(delay / 2)
    s.be.touching = [(s.b.boxes[i], "finger")]
    s.run(delay)
    s.be.touching = []
    s.run(delay)
    assert s.p.active[i] and not s.kinds(kind)
    s.run(0.1)
    assert not s.p.active[i] and len(s.kinds(kind)) == 1


def test_preview_only_counts_the_bottom_layer_and_requires_final_retention():
    from types import SimpleNamespace

    from deploybench.evaluation.orders import Progress, preview_config, progress

    task = "BoxPacking-v0"
    s = Session(cfg=preview_config(task))
    env = SimpleNamespace(process=s.p)
    assert len(s.active_in_supply(0)) == len(s.active_in_supply(1)) == 6
    for i in range(12):
        s.put(i, _slot(s, i // 6, i % 6, 0))
    s.put(11, _slot(s, 1, 4, 1))  # invalid second layer
    s.run(5)
    assert progress(task, env) == Progress(11, False)
    assert not s.kinds("rework")
    s.put(11, _slot(s, 1, 5, 0))
    s.run(1)
    assert progress(task, env) == Progress(12, False, waiting=True)
    s.be.touching = [(s.b.boxes[11], "finger")]
    s.run(0.1)
    assert progress(task, env) == Progress(11, False)
    s.be.touching = []
    s.run(2.4)
    assert progress(task, env) == Progress(12, False, waiting=True)
    s.run(0.2)
    assert progress(task, env) == Progress(12, True)


def test_preview_floor_losses_do_not_trigger_resupply():
    from types import SimpleNamespace

    from deploybench.evaluation.orders import Progress, preview_config, progress

    task = "BoxPacking-v0"
    s = Session(cfg=preview_config(task))
    for i in range(12):
        s.put(i, [0.1, 0, -0.3])
    s.run(10)
    assert not s.kinds("supplied")
    assert progress(task, SimpleNamespace(process=s.p)) == Progress(0, False, irreversible=True)


def test_preview_carton_loses_credit_on_the_final_physics_step():
    from deploybench.evaluation.orders import preview_config

    s = Session(cfg=preview_config("BoxPacking-v0"))
    for i in range(12):
        s.put(i, _slot(s, i // 6, i % 6, 0))
    s.run(2.55 - SIM_DT)
    assert s.p.awaiting_finish
    s.be.touching = [(s.b.boxes[3], "finger")]
    s.p.physics_step()
    assert s.kinds("unpacked")[-1]["t"] == s.p.time == 2.55
    assert s.p.carton_count == 11 and not s.p.done
