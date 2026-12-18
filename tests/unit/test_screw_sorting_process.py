"""The sorting process on a mock backend: supply, picks, judging, assists, discharge, determinism (no simulator)."""

import numpy as np
import pytest

from deploybench.tasks.screw_sorting.config import ScrewSortingConfig
from deploybench.tasks.screw_sorting.dynamics import (
    REGION_BENCH,
    REGION_BOX,
    REGION_COMPARTMENT,
    REGION_GROUND,
    ProcessBindings,
    SortingProcess,
    park_grid,
)

CFG = ScrewSortingConfig()
N = CFG.screws.n_pool
KINDS = tuple(k for k in range(3) for _ in range(CFG.screws.per_type))
BODIES = tuple(f"screw_{i:03d}" for i in range(N))
ROBOT = frozenset({"robot/left/link_6"})


class FakeBackend:
    """Free bodies that stay where they are put; a settable contact list."""

    name = "fake"
    dt = 0.005

    def __init__(self):
        self.pos = {b: np.array(p, float) for b, p in zip(BODIES, park_grid(N, -0.9), strict=True)}
        self.quat = {b: np.array([1.0, 0, 0, 0]) for b in BODIES}
        self.visible = dict.fromkeys(BODIES, True)
        self.touching: list[tuple[str, str]] = []
        self.steps = 0

    def step(self, n=1):
        self.steps += n

    def body_poses(self, bodies):
        return np.array([self.pos[b] for b in bodies]), np.array([self.quat[b] for b in bodies])

    def set_body_pose(self, body, pos, quat):
        self.pos[body], self.quat[body] = np.array(pos, float), np.array(quat, float)

    def set_body_visible(self, body, visible):
        self.visible[body] = visible

    def contacts(self):
        return list(self.touching)


def make(cfg=CFG):
    be, events = FakeBackend(), []
    bindings = ProcessBindings(
        bodies=BODIES, kinds=KINDS, radius=tuple(0.004 for _ in BODIES),
        half_length=tuple(CFG.screws.types[k].half_length for k in KINDS),
        park_slots=tuple(park_grid(N, -0.9)), robot_bodies=ROBOT,
    )  # fmt: skip
    proc = SortingProcess(cfg, be, bindings, events.append, check_dt=0.05)
    return proc, be, events


def run(proc, seconds):
    for _ in range(round(seconds / proc.dt)):
        proc.physics_step()


def active(proc):
    return np.flatnonzero(proc.active)


def test_reset_puts_the_whole_batch_in_the_box():
    proc, be, events = make()
    proc.reset(3)
    act = active(proc)
    assert len(act) == CFG.screws.n_batch == 15
    assert [sum(KINDS[i] == k for i in act) for k in range(3)] == [5, 5, 5]
    assert events == []
    pos = np.array([be.pos[BODIES[i]] for i in act])
    half = np.array([CFG.box.inner_x / 2, CFG.box.inner_y / 2])
    assert (np.abs(pos[:, :2] - proc.box_xy) <= half).all()
    assert all(be.visible[BODIES[i]] for i in act)
    assert not any(be.visible[BODIES[i]] for i in range(N) if i not in act)
    assert proc.time == 0.0 and not proc.done
    run(proc, 0.05)
    assert events == [{"type": "batch", "t": 0.0, "n": 15, "per_type": 5}]


def test_reset_is_deterministic_per_seed():
    a, ba, _ = make()
    b, bb, _ = make()
    a.reset(5)
    b.reset(5)
    assert (a.active == b.active).all()
    c, bc, _ = make()
    c.reset(6)
    assert not np.allclose([ba.pos[x] for x in BODIES], [bc.pos[x] for x in BODIES])


def test_nothing_is_added_when_a_part_leaves_the_box():
    proc, be, _ = make()
    proc.reset(0)
    be.pos[BODIES[int(active(proc)[0])]] = np.array([0.0, 0.5, 0.2])
    run(proc, 4.0)
    assert proc.active.sum() <= CFG.screws.n_batch


def test_pick_is_logged_when_a_part_leaves_the_box():
    proc, be, events = make()
    proc.reset(0)
    i = int(active(proc)[0])
    run(proc, 0.1)
    be.pos[BODIES[i]] = np.array([CFG.layout.box_x, CFG.layout.box_y, 0.2])  # lifted straight up
    run(proc, 0.2)
    picks = [e for e in events if e["type"] == "picked"]
    assert [p["screw"] for p in picks] == [i] and proc.counts["picked"] == 1


def _put_in_compartment(be, proc, i, comp):
    x, y = proc.compartment_xy[comp]
    be.pos[BODIES[i]] = np.array([x, y, CFG.bin.fill_h + 0.004])


def test_part_resting_in_its_compartment_is_correct_and_stays():
    proc, be, events = make()
    proc.reset(0)
    i = int(active(proc)[0])
    comp = CFG.compartment_of_kind(KINDS[i])
    run(proc, 0.1)
    _put_in_compartment(be, proc, i, comp)
    run(proc, 0.6)
    sorted_ = [e for e in events if e["type"] == "sorted"]
    assert len(sorted_) == 1 and sorted_[0]["result"] == "correct" and sorted_[0]["compartment"] == comp
    assert proc.counts["correct"] == 1
    run(proc, 5.0)
    assert proc.active[i] and be.visible[BODIES[i]] and proc.counts["correct"] == 1
    be.pos[BODIES[i]] = np.array([CFG.layout.box_x, CFG.layout.box_y, 0.2])  # taken out again
    run(proc, 0.1)
    assert [e["screw"] for e in events if e["type"] == "removed"] == [i]
    assert proc.counts["correct"] == 0 and proc.counts["removed"] == 1


def test_batch_is_done_once_every_part_is_judged_or_dropped():
    proc, be, events = make()
    proc.reset(0)
    first, *rest = (int(i) for i in active(proc))
    run(proc, 0.1)
    be.pos[BODIES[first]] = np.array([1.5, 0.0, -0.5])  # one lost
    for i in rest:
        _put_in_compartment(be, proc, i, CFG.compartment_of_kind(KINDS[i]))
    run(proc, 1.0)
    assert proc.done and sum(e["type"] == "batch_done" for e in events) == 1
    assert proc.counts["correct"] == 14 and proc.counts["dropped"] == 1


def test_wrong_compartment_is_judged_wrong_once():
    proc, be, events = make()
    proc.reset(0)
    i = int(active(proc)[0])
    wrong = (CFG.compartment_of_kind(KINDS[i]) + 1) % 3
    run(proc, 0.1)
    _put_in_compartment(be, proc, i, wrong)
    run(proc, 1.0)
    res = [e["result"] for e in events if e["type"] == "sorted"]
    assert res == ["wrong"] and proc.counts["wrong"] == 1 and proc.counts["correct"] == 0


def test_a_part_the_robot_still_touches_is_not_judged():
    proc, be, events = make()
    proc.reset(0)
    i = int(active(proc)[0])
    run(proc, 0.1)
    _put_in_compartment(be, proc, i, CFG.compartment_of_kind(KINDS[i]))
    be.touching = [(BODIES[i], "robot/left/link_6")]
    run(proc, 1.0)
    assert not [e for e in events if e["type"] == "sorted"]
    be.touching = []
    run(proc, 0.6)
    assert [e for e in events if e["type"] == "sorted"]


def test_a_moving_part_is_not_judged():
    proc, be, events = make()
    proc.reset(0)
    i = int(active(proc)[0])
    comp = CFG.compartment_of_kind(KINDS[i])
    x, y = proc.compartment_xy[comp]
    for k in range(20):  # 4 mm per check = 0.08 m/s: still rolling
        be.pos[BODIES[i]] = np.array([x + 0.004 * k - 0.04, y, CFG.bin.fill_h + 0.004])
        run(proc, 0.05)
    assert not [e for e in events if e["type"] == "sorted"]


def test_part_loose_on_the_bench_is_dropped_after_the_delay():
    proc, be, events = make()
    proc.reset(0)
    i = int(active(proc)[0])
    run(proc, 0.1)
    be.pos[BODIES[i]] = np.array([0.9, 0.3, 0.006])
    run(proc, CFG.judge.loose_s - 0.3)
    assert not [e for e in events if e["type"] == "dropped"]
    run(proc, 0.6)
    drops = [e for e in events if e["type"] == "dropped"]
    assert len(drops) == 1 and drops[0]["where"] == "bench" and proc.counts["dropped"] == 1
    assert not proc.active[i]


def test_part_fallen_off_the_bench_is_dropped_at_once():
    proc, be, events = make()
    proc.reset(0)
    i = int(active(proc)[0])
    run(proc, 0.1)
    be.pos[BODIES[i]] = np.array([1.5, 0.0, -0.5])
    run(proc, 0.1)
    assert [e["where"] for e in events if e["type"] == "dropped"] == ["fallen"]


def test_snapshot_regions():
    proc, be, _ = make()
    proc.reset(0)
    ids = list(active(proc)[:4])
    be.pos[BODIES[ids[0]]] = np.array([0.9, 0.3, 0.006])
    _put_in_compartment(be, proc, ids[1], 1)
    be.pos[BODIES[ids[2]]] = np.array([1.5, 0.0, -0.5])
    snap = proc.snapshot()
    assert snap.region[ids[0]] == REGION_BENCH and snap.region[ids[1]] == REGION_COMPARTMENT
    assert snap.region[ids[2]] == REGION_GROUND and snap.region[ids[3]] == REGION_BOX
    assert snap.compartment[ids[1]] == 1 and snap.axis().shape == (N, 3)


def test_process_events_are_reproducible():
    logs = []
    for _ in range(2):
        proc, be, events = make()
        proc.reset(11)
        victim = int(active(proc)[0])
        be.pos[BODIES[victim]] = np.array([0.0, 0.5, 0.2])
        run(proc, 4.0)
        logs.append(events)
    assert logs[0] == logs[1] and logs[0]


def test_bindings_validate_lengths():
    with pytest.raises(ValueError, match="entries"):
        ProcessBindings(
            bodies=("a", "b"), kinds=(0,), radius=(0.1, 0.1), half_length=(0.1, 0.1), park_slots=((0, 0, 0), (0, 0, 0))
        )


def test_check_dt_must_match_the_physics_step():
    be = FakeBackend()
    b = ProcessBindings(
        bodies=BODIES, kinds=KINDS, radius=(0.004,) * N, half_length=(0.01,) * N, park_slots=tuple(park_grid(N, -0.9))
    )
    with pytest.raises(ValueError, match="multiple"):
        SortingProcess(CFG, be, b, lambda e: None, check_dt=0.0123)


@pytest.mark.parametrize("kind", ["sorted", "dropped"])
def test_held_time_does_not_count_toward_release_or_assistance(kind):
    proc, be, events = make()
    proc.reset(0)
    i = int(active(proc)[0])
    run(proc, 0.1)
    if kind == "sorted":
        _put_in_compartment(be, proc, i, CFG.compartment_of_kind(KINDS[i]))
        dwell = CFG.judge.rest_s
    else:
        be.pos[BODIES[i]] = np.array([0.9, 0.3, 0.006])
        dwell = CFG.judge.loose_s
    be.touching = [(BODIES[i], "robot/left/link_6")]
    run(proc, dwell + 0.05)
    be.touching = []
    run(proc, dwell - 0.05)
    assert not any(e["type"] == kind for e in events)
    run(proc, 0.15)
    assert sum(e["type"] == kind for e in events) == 1


@pytest.mark.parametrize("correct", [True, False])
@pytest.mark.parametrize("disturbance", ["touch", "lift"])
def test_regrasp_inside_the_same_compartment_withdraws_credit_and_delays_completion(correct, disturbance):
    from deploybench.tasks.screw_sorting.envspec import ENV_SPEC

    proc, be, events = make()
    proc.reset(0)
    i, *others = list(map(int, active(proc)))
    dest = (CFG.compartment_of_kind(KINDS[i]) + int(not correct)) % 3
    _put_in_compartment(be, proc, i, dest)
    run(proc, 0.6)
    assert ENV_SPEC.reward.of(events) == int(correct)
    if disturbance == "touch":
        be.touching = [("robot/left/link_6", BODIES[i])]
    else:
        be.pos[BODIES[i]][2] += 0.03  # still over that compartment, but clear of its floor
    for j in others:
        _put_in_compartment(be, proc, j, CFG.compartment_of_kind(KINDS[j]))
    run(proc, 0.7)
    assert proc.snapshot().compartment[i] == dest and not proc.done
    removed = [e for e in events if e["type"] == "removed"]
    assert len(removed) == 1 and ENV_SPEC.reward.of(removed) == -int(correct)
    assert ENV_SPEC.reward.of(events) == proc.counts["correct"] == len(others)
    be.touching = []
    _put_in_compartment(be, proc, i, dest)
    run(proc, CFG.judge.rest_s)
    assert not proc.done
    run(proc, 0.15)
    assert proc.done and proc.counts["correct"] == len(others) + int(correct)
    assert ENV_SPEC.reward.of(events) == proc.counts["correct"]


def test_preview_allows_correction_after_last_wrong_and_never_restocks_a_loss():
    from types import SimpleNamespace

    from deploybench.evaluation.orders import Progress, preview_config, progress

    task = "ScrewSorting-v0"
    cfg = preview_config(task)
    proc, be, events = make(cfg)
    env = SimpleNamespace(process=proc)
    for lost in (False, True):
        proc.reset(0)
        events.clear()
        first, *others = (int(i) for i in active(proc))
        assert sorted(KINDS[i] for i in active(proc)) == [0, 0, 0, 1, 1, 1, 2, 2, 2]
        for i in others:
            _put_in_compartment(be, proc, i, cfg.compartment_of_kind(KINDS[i]))
        correct = cfg.compartment_of_kind(KINDS[first])
        _put_in_compartment(be, proc, first, (correct + 1) % 3)
        run(proc, 1.0)
        assert progress(task, env) == Progress(8, False)
        assert proc.counts["wrong"] == 1
        if lost:
            be.pos[BODIES[first]] = np.array([1.5, 0, -0.5])
        else:
            _put_in_compartment(be, proc, first, correct)
        run(proc, 0.6)
        assert proc.counts["removed"] == 1
        assert sum(e["type"] == "batch_done" for e in events) == 1
        assert progress(task, env) == Progress(9 - int(lost), not lost, irreversible=lost)


def test_preview_regrasp_on_the_last_physics_step_prevents_completion():
    from deploybench.evaluation.orders import preview_config

    cfg = preview_config("ScrewSorting-v0")
    proc, be, events = make(cfg)
    proc.reset(0)
    first, *others = active(proc)
    for i in others:
        _put_in_compartment(be, proc, i, cfg.compartment_of_kind(KINDS[i]))
    run(proc, 0.5)
    assert proc.counts["correct"] == 8
    _put_in_compartment(be, proc, first, cfg.compartment_of_kind(KINDS[first]))
    run(proc, 0.4 - proc.dt)
    be.touching = [(BODIES[others[0]], "robot/left/link_6")]
    proc.physics_step()
    assert events[-1]["t"] == proc.time == 0.9
    assert proc.counts["correct"] == 8 and proc.counts["removed"] == 1
    assert not proc.done
