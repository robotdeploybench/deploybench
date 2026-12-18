"""PeelerProcess on a kinematic mock backend: schedule, judging, discharge, supply, assists, metrics."""

import math
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from deploybench.sim.interface import SimBackend
from deploybench.tasks.artichoke.config import SIM_DT, ArtichokeTaskConfig, cycloid
from deploybench.tasks.artichoke.dynamics import (
    PeelerProcess,
    ProcessBindings,
    ReleaseGate,
    index_drive,
    park_grid,
    shape_bindings,
)
from deploybench.tasks.artichoke.metrics import summarize

PLATE = "peeler/spin"
HEAD = 0.05  # m, stem cut -> head centre of every mock artichoke
UP = np.array([1.0, 0.0, 0.0, 0.0])
PITCH = 2 * math.pi / 16


def _tilt_x(deg: float) -> np.ndarray:
    a = math.radians(deg) / 2
    return np.array([math.cos(a), math.sin(a), 0.0, 0.0])


class MockBackend:
    """Kinematic stand-in for a physics engine: bodies stay where they are put, joints reach their target."""

    name = "mock"

    def __init__(self, dt: float = SIM_DT) -> None:
        self.dt = dt
        self.n_steps = 0
        self.q: dict[str, float] = {}
        self.qd: dict[str, float] = {}
        self.targets: dict[str, tuple[float, float]] = {}
        self.pos: dict[str, np.ndarray] = {}
        self.quat: dict[str, np.ndarray] = {}
        self.visible: dict[str, bool] = {}
        self.drive_log: list[tuple[int, str, float, float]] = []  # (step about to run, joint, q, qd)
        self.hooks: list = []  # called after every step (test-controlled motion)

    def step(self, n: int = 1) -> None:
        for _ in range(n):
            self.n_steps += 1
            for j, (q, qd) in self.targets.items():
                self.q[j], self.qd[j] = q, qd
            for hook in list(self.hooks):
                hook()

    def time(self) -> float:
        return self.n_steps * self.dt

    def set_time(self, t: float) -> None:
        self.n_steps = round(t / self.dt)

    def reset(self) -> None:
        self.n_steps = 0

    def contacts(self) -> list[tuple[str, str]]:
        return []

    def joint_position(self, joint: str) -> float:
        return self.q.get(joint, 0.0)

    def joint_velocity(self, joint: str) -> float:
        return self.qd.get(joint, 0.0)

    def set_joint_state(self, joint: str, q: float, qd: float = 0.0) -> None:
        self.q[joint], self.qd[joint] = q, qd

    def drive_joint(self, joint: str, q_target: float, qd_target: float = 0.0) -> None:
        self.targets[joint] = (q_target, qd_target)
        self.drive_log.append((self.n_steps, joint, q_target, qd_target))

    def body_poses(self, bodies):
        return np.array([self.pos[b] for b in bodies]), np.array([self.quat[b] for b in bodies])

    def set_body_pose(self, body: str, pos, quat) -> None:
        self.pos[body] = np.array(pos, dtype=float)
        self.quat[body] = np.array(quat, dtype=float)

    def set_body_visible(self, body: str, visible: bool) -> None:
        self.visible[body] = bool(visible)

    def body_speeds(self, bodies):
        return np.zeros(len(bodies))  # kinematic: bodies are always at rest

    def set_sleep_tolerance(self, tolerance: float) -> float:
        return 0.0

    def robot_joint_positions(self, joints):
        return np.zeros(len(joints))

    def set_robot_joint_targets(self, joints, q) -> None:
        pass

    def set_actuator(self, actuator: str, value: float) -> None:
        pass

    def site_pose(self, site: str):
        return np.zeros(3), UP.copy()

    def render(self, camera: str, width: int = 640, height: int = 480):
        return np.zeros((height, width, 3), dtype=np.uint8)

    def close(self) -> None:
        pass


def _bindings(cfg: ArtichokeTaskConfig, n: int) -> ProcessBindings:
    lay = cfg.layout
    return ProcessBindings(
        plate_joint=PLATE,
        bodies=tuple(f"art{i:03d}" for i in range(n)),
        head_offset=(HEAD,) * n,
        head_radius=(0.034,) * n,
        length=(0.11,) * n,
        machine_pos=(lay.station_x_local, lay.station_y_local, cfg.floor_z),  # the task layout
        machine_yaw=math.pi,
        park_slots=park_grid(n, cfg.floor_z),
    )


class Session:
    """A process on the mock, with test helpers to move artichokes as a robot (or gravity) would."""

    def __init__(self, *, seed: int = 0, relocate_supplied: bool = True, plate_motion: str = "indexed", **art) -> None:
        self.cfg = ArtichokeTaskConfig()
        # Existing dwell-law tests remain explicit coverage of the optional indexed mode.
        self.cfg.machine.plate_motion = plate_motion
        # the timing and supply tests are written for the plant period and a heap all round the tray
        self.cfg.machine.index_period_s = 1.10
        for k, v in {
            "pile_init": 4,
            "pile_target": 0,
            "pile_sector_deg": 180.0,
            "pile_r_min": 0.0,
            "pile_min_front_x": None,
            "supply_x": None,
            **art,
        }.items():
            setattr(self.cfg.artichoke, k, v)
        self.be = MockBackend()
        self.events: list[dict] = []
        self.drops: list[np.ndarray] = []
        self.riders: dict[int, int] = {}  # body -> hole it rides in
        self.relocate_supplied = relocate_supplied
        self.b = _bindings(self.cfg, self.cfg.artichoke.n_pool)
        self.proc = PeelerProcess(self.cfg, self.be, self.b, self._emit)
        self.be.hooks.append(self._ride)
        self.proc.reset(seed)

    def _emit(self, ev: dict) -> None:
        self.events.append(ev)
        if ev["type"] == "supplied":
            self.drops.append(self.proc.snapshot().head[ev["art"]].copy())
            if self.relocate_supplied:  # it falls onto the heap, away from the drop point
                self.put_local(ev["art"], (-0.15, 0.0, self.cfg.geom.tray_floor + 0.04))

    def _ride(self) -> None:
        for i, k in list(self.riders.items()):
            if self.proc.active[i]:
                self.put_world(i, self.proc.hole_positions()[k])
            else:
                del self.riders[i]

    def put_world(self, i: int, head, quat=UP) -> None:
        """Place body i so that its head centre is at a world point."""
        quat = np.asarray(quat, dtype=float)
        w, x, y, _ = quat
        z_axis = np.array([2 * (x * quat[3] + w * y), 2 * (y * quat[3] - w * x), 1 - 2 * (x * x + y * y)])
        self.be.set_body_pose(self.b.bodies[i], np.asarray(head, dtype=float) - HEAD * z_axis, quat)

    def put_local(self, i: int, head_local, quat=UP) -> None:
        self.put_world(i, self.proc.to_world(np.asarray(head_local, dtype=float)), quat)

    def seat(self, i: int, hole: int, dz: float = 0.0, quat=UP, ride: bool = False) -> None:
        self.put_world(i, self.proc.hole_positions()[hole] + [0.0, 0.0, dz], quat)
        if ride:
            self.riders[i] = hole

    def run_until(self, t: float) -> None:
        while self.proc.time < t - 1e-9:
            self.proc.physics_step()

    def of(self, kind: str) -> list[dict]:
        return [e for e in self.events if e["type"] == kind]


# --------------------------------------------------------------------------- interface, bindings


def test_mock_satisfies_the_backend_interface():
    assert isinstance(MockBackend(), SimBackend)


def test_process_module_is_simulator_free():
    code = (
        "import sys, deploybench.tasks.artichoke.dynamics; "
        "print(','.join(m for m in ('genesis', 'torch', 'trimesh', 'mujoco', 'mink') if m in sys.modules))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert out == ""


def test_bindings_validate_lengths_and_shape_dims():
    cfg = ArtichokeTaskConfig()
    b = _bindings(cfg, 3)
    with pytest.raises(ValueError, match="park_slots"):
        ProcessBindings(**{**b.__dict__, "park_slots": b.park_slots[:2]})
    dims = shape_bindings([SimpleNamespace(diameter=0.068, height=0.07, stem_len=0.02)])
    assert dims["head_offset"] == pytest.approx((0.02 + 0.42 * 0.07,))
    assert dims["head_radius"] == pytest.approx((0.034,))
    assert dims["length"] == pytest.approx((0.09,))


def test_check_cadence_must_fit_the_physics_step():
    cfg = ArtichokeTaskConfig()
    with pytest.raises(ValueError, match="multiple"):
        PeelerProcess(cfg, MockBackend(dt=0.003), _bindings(cfg, 2), lambda e: None)
    PeelerProcess(cfg, MockBackend(dt=0.002), _bindings(cfg, 2), lambda e: None)  # 25 steps per check


def test_frames_match_the_task_layout():
    s = Session()
    g = s.cfg.geom
    # task layout: world = (0.85 - x', 0 - y', z' + floor_z), robot station at the world origin
    assert s.proc.to_world(np.array([0.3, 0.1, 1.0])) == pytest.approx([0.55, -0.1, 1.0 + s.cfg.floor_z])
    p = np.array([[0.1, -0.2, 0.5], [0.4, 0.3, 0.9]])
    assert s.proc.to_local(s.proc.to_world(p)) == pytest.approx(p)
    holes = s.proc.hole_positions(0.0)
    assert holes.shape == (16, 3)
    assert holes[0] == pytest.approx([0.85 - g.hole_ring_radius, 0.0, g.plate_top + s.cfg.floor_z])
    assert s.proc.loading_station() == pytest.approx(holes[0])
    # positive plate rotation carries hole 15 into the loading station
    assert s.proc.hole_positions(PITCH)[15] == pytest.approx(holes[0])


# --------------------------------------------------------------------------- schedule and drive


def test_index_schedule_first_at_0_65_then_every_1_10():
    s = Session()
    s.run_until(12.0)
    holes = s.of("hole")
    assert [e["t"] for e in holes] == pytest.approx([0.65 + 1.10 * k for k in range(11)], abs=1e-9)
    assert [e["hole"] for e in holes] == [(-k) % 16 for k in range(11)]
    assert s.proc.index_count == s.proc.counts["index_steps"] == 11


def test_plate_drive_is_updated_every_physics_step_on_the_cycloid():
    s = Session()
    n0, step0 = len(s.be.drive_log), s.be.n_steps  # the mock also counted the reset's settle steps
    s.run_until(2.5)
    log = [(n - step0, q, qd) for n, j, q, qd in s.be.drive_log[n0:] if j == PLATE]
    assert [n for n, _, _ in log] == list(range(round(2.5 / SIM_DT)))  # one target per step, before it

    def k(n):
        return round(n * 0.01 / SIM_DT)  # step index at the 10 ms step's time, whatever the physics step

    by_step = {n: (q, qd) for n, q, qd in log}
    assert by_step[k(30)] == (0.0, 0.0) and by_step[k(65)] == (0.0, 0.0)  # dwell before the first index
    u = 0.15 / 0.45  # t = 0.80 s, a third into the first motion
    p, v = u - math.sin(2 * math.pi * u) / (2 * math.pi), 1 - math.cos(2 * math.pi * u)
    assert by_step[k(80)] == pytest.approx((p * PITCH, v * PITCH / 0.45))
    assert by_step[k(110)] == pytest.approx((PITCH, 0.0))  # motion over at 1.10 s
    assert by_step[k(175)] == pytest.approx((PITCH, 0.0))  # second motion starts at 1.75 s
    assert by_step[k(220)] == pytest.approx((2 * PITCH, 0.0))
    assert cycloid(1.0) == pytest.approx((1.0, 0.0))
    # the mock plate follows its target exactly
    assert s.proc.plate_angle == pytest.approx(2 * PITCH)


def test_time_to_next_index_and_loading_hole():
    s = Session()
    assert s.proc.time_to_next_index == pytest.approx(0.65)
    s.run_until(0.30)
    assert s.proc.time_to_next_index == pytest.approx(0.35) and not s.proc.plate_moving
    s.run_until(0.70)
    assert s.proc.plate_moving and s.proc.time_to_next_index == 0.0
    assert s.proc.loading_hole == 15  # the hole arriving at the station
    s.run_until(1.20)
    assert not s.proc.plate_moving and s.proc.time_to_next_index == pytest.approx(0.55)
    assert s.proc.hole_positions()[15] == pytest.approx(s.proc.loading_station())


def test_judging_is_not_tied_to_the_check_cadence():
    s = Session()
    s.cfg.machine.start_delay_s = 0.63  # not on the 0.05 s check grid
    s.run_until(2.0)
    assert [e["t"] for e in s.of("hole")] == pytest.approx([0.63, 1.73])


def test_index_drive_before_start_and_float_robust_starts():
    mc = ArtichokeTaskConfig().machine
    mc.plate_motion = "indexed"
    assert index_drive(mc, 16, 0.0) == (0.0, 0.0)
    # 0.65 + 1.10 k computed in floats must still count as a start (not one step late)
    s = Session()
    s.run_until(600.0)
    assert len(s.of("hole")) == 545
    assert np.diff([e["t"] for e in s.of("hole")]) == pytest.approx(1.10, abs=1e-9)


# --------------------------------------------------------------------------- judging


def test_continuous_plate_never_dwells_and_judges_departing_holes():
    s = Session(plate_motion="continuous")
    p = s.proc
    omega = PITCH / s.cfg.machine.index_period_s
    assert p.plate_moving and p.plate_omega == pytest.approx(omega)
    assert p.time_to_next_index == pytest.approx(0.55)
    s.seat(0, 0, ride=True)
    s.run_until(0.55)
    assert p.loading_hole == 0 and p.time_to_next_index == 0  # due now, not judged yet
    s.run_until(0.60)
    assert s.of("hole")[0] == {
        "type": "hole",
        "t": 0.55,
        "hole": 0,
        "n": 1,
        "result": "loaded",
        "upright": True,
        "period_s": 1.10,
    }
    assert p.loading_hole == 15 and p.time_to_next_index == pytest.approx(1.05)
    s.seat(1, 15, ride=True)
    n0 = len(s.be.drive_log)
    s.run_until(4.0)
    assert all(qd == pytest.approx(omega) for _, joint, _, qd in s.be.drive_log[n0:] if joint == PLATE)
    assert [e["t"] for e in s.of("hole")] == pytest.approx([0.55, 1.65, 2.75, 3.85])
    assert [e["hole"] for e in s.of("hole")] == [0, 15, 14, 13]
    assert [e["result"] for e in s.of("hole")] == ["loaded", "loaded", "missed", "missed"]
    assert p.plate_angle == pytest.approx(omega * (p.time - SIM_DT))
    s.run_until(9.0)
    assert p.active[0]  # no early discharge at the preceding hole deadline
    s.run_until(9.40)
    assert not p.active[0]
    processed = s.of("processed")
    assert [(e["hole"], e["t"]) for e in processed] == [(0, pytest.approx(0.55 + 8 * 1.10))]
    s.proc.reset(0)
    assert p.plate_angle == 0 and p.plate_omega == pytest.approx(omega) and p.index_count == 0


def test_loaded_with_placed_event():
    s = Session()
    s.run_until(0.30)
    s.seat(0, 0)
    s.run_until(0.70)
    assert s.of("placed") == [{"type": "placed", "t": 0.30, "art": 0, "hole": 0}]
    assert s.of("hole")[0] == {
        "type": "hole",
        "t": 0.65,
        "hole": 0,
        "n": 1,
        "result": "loaded",
        "upright": True,
        "period_s": 1.10,
    }
    assert s.proc.counts["loaded"] == s.proc.counts["loaded_upright"] == 1


def test_missed():
    s = Session()
    s.run_until(0.70)
    assert s.of("hole") == [
        {"type": "hole", "t": 0.65, "hole": 0, "n": 0, "result": "missed", "upright": False, "period_s": 1.10}
    ]
    assert s.proc.counts["missed"] == 1


def test_double():
    s = Session()
    s.put_world(0, s.proc.hole_positions()[0] + [0.0, 0.015, 0.0])
    s.put_world(1, s.proc.hole_positions()[0] + [0.0, -0.015, 0.0])
    s.run_until(0.70)
    ev = s.of("hole")[0]
    assert (ev["result"], ev["n"]) == ("loaded", 2)
    assert s.proc.counts["double"] == 1 and s.proc.counts["loaded"] == 1


@pytest.mark.parametrize(
    ("require", "tilt_deg", "result", "upright"),
    [
        (True, 180.0, "wrong_orientation", False),
        (True, 45.0, "wrong_orientation", False),
        (True, 20.0, "loaded", True),
        (False, 180.0, "loaded", False),  # default task: orientation is recorded, not required
    ],
)
def test_orientation(require, tilt_deg, result, upright):
    s = Session(require_upright=require)
    s.seat(0, 0, quat=_tilt_x(tilt_deg))
    s.run_until(0.70)
    ev = s.of("hole")[0]
    assert (ev["result"], ev["upright"]) == (result, upright)
    assert s.proc.counts[result] == 1


@pytest.mark.parametrize(
    ("offset", "result"),
    [
        ((0.0, 0.0, 0.04), "loaded"),
        ((0.0, 0.0, 0.06), "missed"),  # held above the hole: not seated
        ((0.0, 0.0, -0.08), "missed"),  # below the seat window
        ((0.0, 0.06, 0.0), "missed"),  # beside the opening
    ],
)
def test_in_hole_window(offset, result):
    s = Session()
    s.put_world(0, s.proc.hole_positions()[0] + np.array(offset))
    s.run_until(0.70)
    assert s.of("hole")[0]["result"] == result


# --------------------------------------------------------------------------- discharge


def test_discharge_after_8_index_steps():
    s = Session()
    s.seat(0, 0, ride=True)
    s.run_until(9.0)
    assert s.of("hole")[0]["result"] == "loaded"
    t_dis = 0.65 + 7 * 1.10  # start of the 8th index motion: the hole ends it 8 pitches past loading
    assert s.of("processed") == [{"type": "processed", "t": pytest.approx(t_dis), "art": 0, "hole": 0}]
    i_proc = s.events.index(s.of("processed")[0])
    assert len([e for e in s.events[:i_proc] if e["type"] == "hole"]) == 8
    assert not s.proc.active[0] and not s.be.visible["art000"]
    assert s.be.pos["art000"] == pytest.approx(s.b.park_slots[0])
    assert s.proc.counts["processed"] == 1


# --------------------------------------------------------------------------- supply


def test_supply_rate_and_target():
    s = Session(pile_init=0, pile_target=60)
    s.run_until(10.0)
    sup = s.of("supplied")
    assert [e["t"] for e in sup] == pytest.approx([0.5 * k for k in range(20)], abs=1e-9)
    inlet = s.proc.to_world(np.array([*s.cfg.geom.inlet_xy, s.cfg.geom.slot_top + 0.12]))
    for p in s.drops:
        assert np.all(np.abs(p[:2] - inlet[:2]) <= 0.04 + 1e-9) and p[2] == pytest.approx(inlet[2])
    assert all(s.be.visible[s.b.bodies[e["art"]]] for e in sup)
    s.run_until(40.0)
    assert s.proc.counts["supplied"] == len(s.of("supplied")) == 60  # stops at the heap target
    assert s.of("supplied")[-1]["t"] == pytest.approx(29.5)


def test_supply_draws_only_from_the_parked_pool():
    s = Session(pile_init=0, pile_target=60, n_pool=10)
    s.run_until(10.0)
    arts = [e["art"] for e in s.of("supplied")]
    assert sorted(arts) == list(range(10)) and s.proc.active.all()


def test_supply_waits_for_a_clear_drop_point():
    s = Session(pile_init=0, pile_target=60, relocate_supplied=False)
    s.run_until(0.05)
    (first,) = s.of("supplied")
    inlet = s.proc.to_world(np.array([*s.cfg.geom.inlet_xy, s.cfg.geom.slot_top + 0.12]))
    s.put_world(first["art"], inlet)  # stuck right under the chute
    s.run_until(2.0)
    assert len(s.of("supplied")) == 1
    s.put_local(first["art"], (-0.15, 0.0, s.cfg.geom.tray_floor + 0.04))
    s.relocate_supplied = True
    s.run_until(2.05)
    assert [e["t"] for e in s.of("supplied")] == pytest.approx([0.0, 2.0])


# --------------------------------------------------------------------------- assists


def test_spill_and_drop_are_cleared_after_their_delays():
    s = Session()
    g = s.cfg.geom
    s.put_local(0, (0.0, 0.55, g.plate_top + 0.03))  # loose on the deck
    s.put_local(1, (0.6, 0.6, 0.05))  # on the floor
    s.run_until(4.0)
    assert s.of("dropped") == [{"type": "dropped", "t": 1.0, "art": 1}]
    assert s.of("spilled") == [{"type": "spilled", "t": 3.0, "art": 0}]
    for i in (0, 1):
        assert not s.proc.active[i] and not s.be.visible[s.b.bodies[i]]
        assert s.be.pos[s.b.bodies[i]] == pytest.approx(s.b.park_slots[i])
    assert s.proc.active[2:4].all()  # still on the heap
    assert (s.proc.counts["spilled"], s.proc.counts["dropped"]) == (1, 1)


def test_spill_timer_restarts_when_the_artichoke_is_picked_up():
    s = Session()
    deck = (0.0, 0.55, s.cfg.geom.plate_top + 0.03)
    s.put_local(2, deck)
    s.run_until(2.0)
    s.put_local(2, (0.37, 0.3, s.cfg.geom.plate_top + 0.3))  # held in the air
    s.run_until(2.5)
    s.put_local(2, deck)
    s.run_until(6.0)
    assert s.of("spilled") == [{"type": "spilled", "t": 5.5, "art": 2}]


# --------------------------------------------------------------------------- reset


def test_heads_out_of_reach_do_not_stop_the_chute():
    s = Session(pile_init=0, pile_target=1, pile_min_front_x=0.13, relocate_supplied=False)
    s.put_local(79, (-0.15, 0.0, s.cfg.geom.tray_floor + 0.04))  # deep in the tray, in play
    s.proc._parked[79] = False
    for _ in range(round(1.0 / SIM_DT)):
        s.proc.physics_step()
    assert s.of("supplied")


def test_seating_audit_matches_discharge_in_a_closed_batch():
    from deploybench.evaluation.audit_cycle import _seating

    session = Session(plate_motion="continuous", pile_init=10)
    seats = []
    _seating(SimpleNamespace(process=session.proc, cfg=session.cfg), seats)
    for item in range(10):
        session.seat(item, session.proc.loading_hole, ride=True)
        session.run_until((item + 1) * session.cfg.machine.index_period_s)
    session.run_until(20.0)
    loads = [row for row in seats if row["event"] == "hole"]
    exits = [row for row in seats if row["event"] == "processed"]
    assert [row["art"] for row in loads] == list(range(10))
    assert [(row["art"], row["hole"]) for row in exits] == [(row["art"], row["hole"]) for row in loads]
    assert [(row["art"], row["t"]) for row in exits] == [(e["art"], e["t"]) for e in session.of("processed")]
    assert all(row["tilt_deg"] == 0 and row["inserted_pct"] > 35 for row in seats)
    counts = summarize([*session.events, {"type": "session_end", "sim_s": session.proc.time}])["counts"]
    assert counts["batch"] == counts["loaded"] == counts["loaded_upright"] == 10
    assert not any(counts[k] for k in ("supplied", "dropped", "spilled", "double", "held_heads"))


def test_default_batch_is_ten_at_the_front_and_is_not_resupplied():
    s = Session(pile_sector_deg=55.0, pile_r_min=0.13, pile_init=10)
    assert s.of("batch") == [{"type": "batch", "t": 0.0, "n": 10}]
    local = s.proc.snapshot().local[s.proc.active]
    assert len(local) == 10 and np.all(np.abs(np.arctan2(local[:, 1], local[:, 0])) < math.radians(65))
    for _ in range(round(3.0 / SIM_DT)):
        s.proc.physics_step()
    assert not s.of("supplied")


def test_reset_spawns_and_settles_the_heap():
    s = Session(pile_init=60, pile_target=60)
    ac = s.cfg.artichoke
    assert s.proc.time == 0.0 and s.be.n_steps == ac.settle_steps  # settling is not session time
    assert s.proc.active.sum() == 60 and s.proc.snapshot().in_pile.sum() == 60
    for i in np.flatnonzero(~s.proc.active):
        assert not s.be.visible[s.b.bodies[i]] and s.be.pos[s.b.bodies[i]] == pytest.approx(s.b.park_slots[i])
    assert s.proc.plate_angle == 0.0
    again = Session(pile_init=60, pile_target=60)
    other = Session(pile_init=60, pile_target=60, seed=1)
    assert np.array_equal(s.be.body_poses(s.b.bodies)[0], again.be.body_poses(s.b.bodies)[0])
    assert not np.array_equal(s.be.body_poses(s.b.bodies)[0], other.be.body_poses(s.b.bodies)[0])


def test_reset_parks_what_rolls_off_the_tray_while_settling():
    s = Session(pile_init=10)
    state = {"n": 0}

    def roll_off():
        state["n"] += 1
        if state["n"] == 10:
            s.put_local(3, (0.6, 0.6, 0.05))

    s.be.hooks.append(roll_off)
    s.proc.reset(0)
    assert s.proc.active.sum() == 9 and not s.proc.active[3]


def test_batch_cannot_silently_start_with_a_smaller_denominator():
    with pytest.raises(RuntimeError, match="0 of 10 reachable heads"):
        Session(pile_init=10, pile_min_front_x=1.0, pile_redrops=1)


def test_continuous_tray_is_rejected():
    cfg = ArtichokeTaskConfig()
    cfg.geom.tray_mode = "continuous"
    with pytest.raises(NotImplementedError):
        PeelerProcess(cfg, MockBackend(), _bindings(cfg, 2), lambda e: None)


# --------------------------------------------------------------------------- scripted session -> metrics


def test_scripted_session_summary():
    """A mock robot loads two holes in three from the heap; one spill and one drop are injected."""
    s = Session(pile_init=60, pile_target=60)
    p, g = s.proc, s.cfg.geom
    n_ctl = round(0.05 / SIM_DT)
    T = 60.0
    for _ in range(round(T / 0.05)):
        if not p.plate_moving and p.index_count % 3 != 2 and p.loading_hole not in s.riders.values():
            heap = np.flatnonzero(p.snapshot().in_pile)
            s.seat(int(heap[0]), p.loading_hole, ride=True)
        if p.time == 5.0:
            s.put_local(int(np.flatnonzero(p.snapshot().in_pile)[0]), (0.0, 0.55, g.plate_top + 0.03))
        if p.time == 7.0:
            s.put_local(int(np.flatnonzero(p.snapshot().in_pile)[0]), (0.6, 0.6, 0.05))
        for _ in range(n_ctl):
            p.physics_step()
    s.events.append(
        {
            "type": "session_end",
            "t": p.time,
            "sim_s": p.time,
            "wall_s": 1.0,
            "rtf": p.time,
            "controller_latency_ms_mean": 0.0,
            "controller_latency_ms_p95": 0.0,
        }
    )
    summary = summarize(s.events)
    c, m = summary["counts"], summary["metrics"]
    n_holes = 54  # index starts 0.65 + 1.10 k <= 59.99 s
    loaded = sum(k % 3 != 2 for k in range(n_holes))
    assert (c["holes_judged"], c["loaded"], c["missed"]) == (n_holes, loaded, n_holes - loaded)
    assert (c["double"], c["wrong_orientation"], c["spilled"], c["dropped"]) == (0, 0, 1, 1)
    assert m["fill_rate"]["value"] == pytest.approx(2 / 3)
    assert m["loads_per_min"] == pytest.approx(loaded)  # 60 s window
    assert m["assists_per_hour"] == pytest.approx(2 / T * 3600)
    for k in ("loaded", "missed", "double", "wrong_orientation", "spilled", "dropped", "supplied"):
        assert c[k] == p.counts[k], k
    assert c["supplied"] > 0 and p.counts["processed"] > 0  # the pool cycles: heap -> hole -> discharge -> chute


# --------------------------------------------------------------------------- release gate (RTB-2.8.26), on by default

ROBOT = frozenset({"robot/hand"})


def _gated_session(touching: set[int] | None = None, *, cfg_s="default", **process_kw) -> Session:
    """A session whose process knows the robot bodies; ``touching`` holds the heads a robot touches now.

    ``cfg_s`` sets ``ArtichokeConfig.release_untouched_s`` (left as the task default unless given); ``process_kw`` may
    carry the ``release_gate_s`` override.
    """
    touching = set() if touching is None else touching
    s = Session()
    if cfg_s != "default":
        s.cfg.artichoke.release_untouched_s = cfg_s
    s.proc = PeelerProcess(s.cfg, s.be, s.b, s._emit, robot_bodies=ROBOT, **process_kw)
    s.proc.reset(0)
    s.be.contacts = lambda: [(s.b.bodies[i], "robot/hand") for i in sorted(touching)]
    return s


def test_the_gate_is_part_of_the_task_definition():
    assert ArtichokeTaskConfig().to_dict()["artichoke"]["release_untouched_s"] == 0.25
    assert _gated_session().proc.release_gate.untouched_s == 0.25
    with pytest.raises(ValueError, match="release_untouched_s"):
        type(ArtichokeTaskConfig().artichoke)(release_untouched_s=-1.0)


def test_default_judge_refuses_a_head_the_robot_still_touches():
    s = _gated_session({0})
    s.seat(0, 0)
    s.run_until(0.70)
    ev = s.of("hole")[0]
    assert (ev["result"], ev["n"], ev["held"]) == ("missed", 0, 1)
    assert s.proc.counts["missed"] == 1 and s.proc.counts["loaded"] == 0
    assert (s.proc.counts["held_refused"], s.proc.counts["held_heads"]) == (1, 1)


@pytest.mark.parametrize(
    ("cfg_s", "kw"),
    [(None, {}), (0.0, {}), ("default", {"release_gate_s": 0}), ("default", {"release_gate_s": None})],
)
def test_the_disable_values_judge_as_before(cfg_s, kw):
    """None or 0 in the config, or an override of 0 or None, turns the gate off: contact is ignored, no extra key."""
    s = _gated_session({0}, cfg_s=cfg_s, **kw)
    assert s.proc.release_gate is None
    s.seat(0, 0)
    s.run_until(0.70)
    ev = s.of("hole")[0]
    assert ev["result"] == "loaded" and "held" not in ev
    assert s.proc.counts["held_refused"] == 0


def test_the_override_beats_the_config():
    assert _gated_session(cfg_s=None, release_gate_s=0.4).proc.release_gate.untouched_s == 0.4
    s = _gated_session({0}, release_gate_s=0.0)  # config says 0.25, override says off
    s.seat(0, 0)
    s.run_until(0.70)
    assert s.of("hole")[0]["result"] == "loaded"


@pytest.mark.parametrize(("release_at", "result"), [(0.30, "loaded"), (0.55, "missed")])
def test_release_gate_needs_the_head_untouched_for_the_interval(release_at, result):
    touching = {0}
    s = _gated_session(touching)
    s.seat(0, 0)
    s.run_until(release_at)
    touching.clear()  # the robot lets go
    s.run_until(0.70)
    assert s.of("hole")[0]["result"] == result


def test_a_one_step_contact_flicker_inside_the_window_is_caught():
    """Contact for a single physics step, between two 20 Hz checks and before the deadline step, still refuses."""
    s = _gated_session()
    s.be.contacts = lambda: [(s.b.bodies[0], "robot/hand")] if abs(s.proc.time - 0.63) < 1e-6 else []
    s.seat(0, 0)
    s.run_until(0.70)
    assert s.of("hole")[0]["result"] == "missed" and s.of("hole")[0]["held"] == 1


def test_contact_before_the_window_does_not_matter():
    s = _gated_session()
    s.be.contacts = lambda: [(s.b.bodies[0], "robot/hand")] if s.proc.time < 0.3 else []
    s.seat(0, 0)
    s.run_until(0.70)
    assert s.of("hole")[0]["result"] == "loaded"


def test_release_gate_ignores_contact_with_other_bodies_and_other_heads():
    s = _gated_session()
    s.be.contacts = lambda: [(s.b.bodies[0], "peeler/plate"), (s.b.bodies[1], "robot/hand")]  # plate; other head
    s.seat(0, 0)
    s.run_until(0.70)
    assert s.of("hole")[0]["result"] == "loaded"


def test_one_untouched_head_in_a_hole_with_a_held_one_still_loads():
    s = _gated_session({1})
    s.seat(0, 0)
    s.seat(1, 0)
    s.run_until(0.70)
    ev = s.of("hole")[0]
    assert (ev["result"], ev["n"], ev["held"]) == ("loaded", 1, 1)
    assert (s.proc.counts["held_refused"], s.proc.counts["held_heads"]) == (0, 1)  # the hole was paid


def test_release_gate_rejects_a_non_positive_interval():
    with pytest.raises(ValueError, match="positive"):
        ReleaseGate(0.0, frozenset())


def test_metrics_report_held_refused_without_changing_the_others():
    from deploybench.tasks.artichoke.metrics import summarize

    def hole(t, result, **kw):
        return {
            "type": "hole",
            "t": t,
            "hole": 0,
            "n": 0 if result == "missed" else 1,
            "result": result,
            "upright": False,
            "period_s": 1.10,
            **kw,
        }

    end = {"type": "session_end", "t": 10.0, "sim_s": 10.0}
    plain = [hole(1.0, "missed"), hole(2.0, "loaded"), end]
    held = [hole(1.0, "missed", held=1), hole(2.0, "loaded", held=1), end]  # second: one kept head, the hole is paid
    a, b = summarize(plain), summarize(held)
    assert (a["counts"]["held_refused"], b["counts"]["held_refused"], b["counts"]["held_heads"]) == (0, 1, 2)
    for k in ("holes_judged", "loaded", "missed", "wrong_orientation", "double", "loaded_upright"):
        assert a["counts"][k] == b["counts"][k]
    assert a["metrics"] == b["metrics"]


def test_resubmitting_the_same_head_cannot_inflate_yield():
    s = Session(pile_init=1)
    s.seat(0, 0, ride=True)
    s.run_until(0.70)
    s.seat(0, 15, ride=True)
    s.run_until(1.80)
    assert [e["result"] for e in s.of("hole")] == ["loaded", "missed"]
    s.events.append({"type": "session_end", "sim_s": s.proc.time})
    assert summarize(s.events)["metrics"]["batch_yield"] == 1
    # A physically new supply uses a recycled pool ID and is eligible again.
    s.proc._park(0)
    s.proc._place(0, np.zeros(3), UP)
    s.seat(0, 14, ride=True)
    s.run_until(2.90)
    assert s.of("hole")[-1]["result"] == "loaded"


@pytest.mark.parametrize("period", [4.40, 2.20, 1.47])
def test_partial_period_counts_actual_deadlines_up_to_but_excluding_session_end(period):
    s = Session(plate_motion="continuous")
    s.cfg.machine.index_period_s = period
    s.run_until(2.5 * period)
    assert len(s.of("hole")) == 2
    s.proc.physics_step()
    assert [e["t"] for e in s.of("hole")] == pytest.approx([period * (i + 0.5) for i in range(3)])


def test_preview_waits_for_last_deadline_and_stops_if_no_uncredited_heads_remain():
    from types import SimpleNamespace

    from deploybench.evaluation.orders import Progress, progress

    s = Session(pile_init=10)
    env = SimpleNamespace(process=s.proc)
    for i in range(1, 10):
        s.proc._park(i)
    s.seat(0, 0, ride=True)
    assert progress("ArtichokeLoading-v0", env) == Progress(0, False, waiting=True)
    s.run_until(0.70)
    assert progress("ArtichokeLoading-v0", env) == Progress(1, False, irreversible=True)


def test_hole_classification_matches_dense_distances_for_sparse_pool():
    s = Session(pile_init=10)
    p, g = s.proc, s.cfg.geom
    for angle in (0.0, 0.35, 2.4):
        s.be.q[PLATE] = angle
        for index, dz in enumerate((-0.076, -0.074, 0.0, 0.049, 0.051, 0.0, 0.0, 0.0, 0.0, 0.0)):
            s.seat(index, index, dz=dz)
        # Parked bodies must be ignored even if their measured position is over a hole.
        s.seat(40, 1)
        s.put_local(8, [0, 0, g.plate_top])
        snap = p.snapshot()
        d = np.linalg.norm(snap.local[:, None, :2] - p._hole_positions_local(angle)[None, :, :2], axis=2)
        z = snap.local[:, 2]
        in_window = (z > g.plate_top - min(g.funnel_depth, 0.045) - 0.03) & (z < g.plate_top + 0.05)
        near = (d < g.funnel_top_d / 2 + 0.012).any(axis=1)
        expected = np.where(p.active & in_window & near, d.argmin(axis=1), -1)
        np.testing.assert_array_equal(snap.hole_of, expected)
        assert snap.hole_of[2] == 2 and snap.hole_of[40] == -1
