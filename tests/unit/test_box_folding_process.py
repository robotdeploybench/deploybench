"""BoxFoldingProcess on a kinematic mock backend: blank placement, locks, judging, assists, determinism (no simulator)."""

import math
from dataclasses import replace

import numpy as np
import pytest

from deploybench.tasks.box_folding.assets.folding_box import HINGES, PANELS, WALLS
from deploybench.tasks.box_folding.config import SIM_DT, BoxFoldingConfig
from deploybench.tasks.box_folding.dynamics import BoxFoldingProcess, ProcessBindings
from deploybench.tasks.box_folding.envspec import ENV_SPEC
from deploybench.tasks.box_folding.metrics import summarize

UP = np.array([1.0, 0.0, 0.0, 0.0])
HALF_PI = math.pi / 2


class MockBackend:
    """Bodies stay where they are put, joints keep the angle they are given; no physics."""

    name = "mock"

    def __init__(self, dt: float = SIM_DT) -> None:
        self.dt = dt
        self.n_steps = 0
        self.pos: dict[str, np.ndarray] = {}
        self.quat: dict[str, np.ndarray] = {}
        self.visible: dict[str, bool] = {}
        self.q: dict[str, float] = {}
        self.eq: dict[str, bool] = {}
        self.touching: list[tuple[str, str]] = []

    def step(self, n: int = 1) -> None:
        self.n_steps += n

    def body_poses(self, bodies):
        return np.array([self.pos.get(b, np.zeros(3)) for b in bodies]), np.array(
            [self.quat.get(b, UP) for b in bodies]
        )

    def set_body_pose(self, body, pos, quat) -> None:
        self.pos[body] = np.array(pos, dtype=float)
        self.quat[body] = np.array(quat, dtype=float)

    def set_body_visible(self, body, visible) -> None:
        self.visible[body] = bool(visible)

    def joint_position(self, joint) -> float:
        return self.q.get(joint, 0.0)

    def set_joint_state(self, joint, q, qd=0.0) -> None:
        self.q[joint] = float(q)

    def equality_active(self, name) -> bool:
        return self.eq.get(name, False)

    def set_equality_active(self, name, active) -> None:
        self.eq[name] = bool(active)

    def contacts(self):
        return list(self.touching)


class Session:
    def __init__(self, seed: int = 0, video_start: bool = False, **judge) -> None:
        self.cfg = BoxFoldingConfig()
        for k, v in judge.items():
            setattr(self.cfg.judge, k, v)
        self.cfg.blank.settle_steps = 0
        self.cfg.blank.video_start = video_start
        self.be = MockBackend()
        self.events: list[dict] = []
        self.b = ProcessBindings(
            box="fbox",
            panels=tuple("fbox" if p == "floor" else f"fbox_{p}" for p in PANELS),
            creases=tuple(f"fbox_j_{h}" for h in HINGES),
            locks=tuple(f"fbox_lock_{h}" for h in HINGES),
            blank=(0.0, -0.17, 0.0),
            park=(0.0, 0.0, -0.6),
            arm_of_body={"robot/left/gripper": "left", "robot/right/gripper": "right"},
        )
        self.p = BoxFoldingProcess(self.cfg, self.be, self.b, self.events.append)
        self.p.reset(seed)

    def run(self, seconds: float) -> None:
        for _ in range(round(seconds / SIM_DT)):
            self.p.physics_step()

    def fold(self, panels=WALLS, angle=HALF_PI) -> None:
        for h in panels:
            self.be.set_joint_state(f"fbox_j_{h}", angle)

    def move(self, pos) -> None:
        self.be.set_body_pose("fbox", pos, UP)
        for p in PANELS[1:]:
            self.be.set_body_pose(f"fbox_{p}", pos, UP)

    def kinds(self, kind: str) -> list[dict]:
        return [e for e in self.events if e["type"] == kind]


def test_reset_places_one_flat_blank_with_seeded_jitter_and_announces_it():
    s = Session(seed=4)
    assert s.p.active and s.p.time == 0.0 and [e["type"] for e in s.events] == ["blank_new"]
    pos = s.be.pos["fbox"]
    assert abs(pos[0]) <= s.cfg.blank.jitter_xy and abs(pos[1] - -0.17) <= s.cfg.blank.jitter_xy
    assert pos[2] == pytest.approx(s.cfg.box.board_t / 2 + 0.0005)
    angles = [s.be.q[f"fbox_j_{h}"] for h in HINGES]
    assert all(0.0 <= a <= 0.2 for a in angles) and not any(s.be.eq.values())
    snap = s.p.snapshot()
    assert snap.tilt_deg == pytest.approx(0.0, abs=0.01) and snap.on_bench and not snap.folded
    other = Session(seed=5)
    assert not np.array_equal(other.be.pos["fbox"], pos)


def test_the_snap_locks_engage_in_the_generators_order_and_each_wall_reports_side_up():
    s = Session()
    s.fold(("front", "back"))
    s.run(0.2)
    assert [e["panel"] for e in s.kinds("locked")] == ["front", "back"]
    s.fold(("end_pos", "end_neg"))
    s.run(0.2)
    assert {e["panel"] for e in s.kinds("locked")} == {"end_pos", "end_neg", "front", "back"}
    assert {e["panel"] for e in s.kinds("side_up")} == set(WALLS) and len(s.kinds("fold_started")) == 1
    assert s.be.eq["fbox_lock_front"] and not s.be.eq["fbox_lock_lid"]


def test_a_side_wall_does_not_lock_before_the_front_and_back_walls():
    s = Session()
    s.fold(("end_pos", "end_neg"))
    s.run(0.2)
    assert not s.kinds("locked") and len(s.kinds("side_up")) == 2


def test_folded_needs_the_walls_the_hold_time_and_no_gripper_touching():
    s = Session()
    s.fold()
    s.be.touching = [("fbox_front", "robot/left/gripper")]
    s.run(s.cfg.judge.hold_s + 1.0)
    assert not s.kinds("folded") and s.kinds("touch") == [
        {"type": "touch", "t": s.kinds("touch")[0]["t"], "n": 0, "arm": "left"}
    ]
    s.be.touching = []
    s.run(s.cfg.judge.hold_s - 0.2)
    assert not s.kinds("folded")
    s.run(0.5)
    (e,) = s.kinds("folded")
    assert e["n"] == 0 and e["touches"] == 1 and e["after_s"] == pytest.approx(e["t"])
    assert s.p.counts["folded"] == 1


def test_a_box_held_in_the_air_or_tilted_is_not_folded():
    s = Session()
    s.fold()
    s.move((0.0, -0.17, 0.12))  # lifted
    s.run(2.0 * s.cfg.judge.hold_s)
    assert not s.kinds("folded")
    s.move((0.0, -0.17, s.cfg.box.board_t / 2))
    s.be.quat["fbox"] = np.array([math.cos(0.4), math.sin(0.4), 0.0, 0.0])  # 46 degrees
    s.run(2.0 * s.cfg.judge.hold_s)
    assert not s.kinds("folded")


def test_a_folded_box_is_taken_away_and_the_next_blank_comes_after_the_gap():
    s = Session()
    s.fold()
    s.run(s.cfg.judge.hold_s + s.cfg.judge.remove_s + 0.3)
    (rem,) = s.kinds("blank_removed")
    assert rem["result"] == "folded" and not s.p.active and not any(s.be.visible[b] for b in s.b.panels)
    assert not any(s.be.eq.values()) and all(s.be.q[j] == 0.0 for j in s.b.creases)
    s.run(s.cfg.blank.gap_s - 0.3)
    assert not s.p.active
    s.run(0.6)
    assert s.p.active and [e["n"] for e in s.kinds("blank_new")] == [0, 1] and all(s.be.visible[b] for b in s.b.panels)
    assert not any(s.be.eq.values()), "the new blank has no locks engaged"


def test_a_lid_closed_blank_counts_as_closed_and_ends_only_in_the_closed_mode():
    s = Session(target="closed")
    s.fold(HINGES)
    s.run(s.cfg.judge.hold_s + 0.5)
    assert s.kinds("folded") and s.kinds("closed") and s.p.active, "the closed target waits for the lid"
    s.run(s.cfg.judge.remove_s + 0.2)
    assert s.kinds("blank_removed")[0]["result"] == "closed"


def test_assists_end_the_blank_and_bring_a_new_one():
    s = Session()
    s.move((0.0, -0.17, s.cfg.floor_z))
    s.run(s.cfg.judge.drop_recycle_s + 0.3)
    assert [e["type"] for e in s.events if e["type"] in ("dropped", "blank_removed")] == ["dropped", "blank_removed"]
    s.run(s.cfg.blank.gap_s + 0.2)
    assert s.p.active
    s.move((0.55, 0.0, 0.0015))
    s.run(s.cfg.judge.stray_s + 0.3)
    assert len(s.kinds("strayed")) == 1
    s.run(s.cfg.blank.gap_s + 0.2)
    s.run(s.cfg.blank.timeout_s + 0.5)
    assert len(s.kinds("timeout")) == 1 and s.p.counts["blanks"] == 4 + (0 if s.p.active else -1)


def test_a_fold_that_comes_undone_reports_side_down():
    s = Session()
    s.fold(("front",))
    s.run(0.2)
    assert len(s.kinds("side_up")) == 1
    s.fold(("front",), angle=0.4)
    s.run(0.2)
    assert [e["panel"] for e in s.kinds("side_down")] == ["front"]


def test_same_seed_same_events_and_metrics_derive_from_them():
    logs = []
    for _ in range(2):
        s = Session(seed=3)
        s.fold()
        s.run(s.cfg.judge.hold_s + s.cfg.judge.remove_s + 1.0)
        logs.append(s.events)
    assert logs[0] == logs[1]
    summary = summarize([*logs[0], {"type": "session_end", "t": 6.0, "sim_s": 6.0}])
    assert summary["counts"]["folded"] == 1 and summary["metrics"]["fold_rate"]["value"] == 1.0


def test_a_bad_check_dt_or_bindings_are_rejected():
    s = Session()
    with pytest.raises(ValueError):
        BoxFoldingProcess(s.cfg, s.be, s.b, s.events.append, check_dt=0.013)
    bad = ProcessBindings("fbox", s.b.panels[:3], s.b.creases, s.b.locks, s.b.blank, s.b.park, {})
    with pytest.raises(ValueError):
        BoxFoldingProcess(s.cfg, s.be, bad, s.events.append)


def test_the_precreased_start_has_the_back_wall_up_without_counting_it_as_progress():
    s = Session(seed=2, video_start=True)
    a = {h: s.be.q[f"fbox_j_{h}"] for h in HINGES}
    assert a["back"] == pytest.approx(HALF_PI) and math.radians(60) <= a["front"] <= math.radians(80)
    assert all(a[h] <= 0.16 for h in ("end_pos", "end_neg"))  # the side walls lie flat
    s.run(0.3)
    assert not s.kinds("fold_started") and not s.kinds("side_up")
    assert [e["panel"] for e in s.kinds("locked")] == ["back"]
    s.fold(("end_pos",))
    s.run(0.2)
    assert len(s.kinds("fold_started")) == 1


def test_walls_just_inside_the_angle_window_cannot_pass_without_their_locks():
    s = Session()
    s.fold(angle=HALF_PI - (s.cfg.box.lock_tol + s.cfg.box.judge_tol) / 2)
    s.run(s.cfg.judge.hold_s + 0.2)
    assert s.p.snapshot().folded and not s.p.snapshot().locked.any()
    assert not s.kinds("folded")


def test_box_outside_work_area_cannot_score_during_assist_grace_period():
    s = Session()
    s.fold()
    s.move((0.55, 0.0, s.cfg.box.board_t / 2))
    s.run(s.cfg.judge.hold_s + 0.2)
    assert not s.p.snapshot().on_bench
    assert not s.kinds("folded") and not s.kinds("strayed")


def test_closed_target_does_not_pay_for_open_box():
    s = Session(target="closed")
    s.fold()
    s.run(s.cfg.judge.hold_s + 0.2)
    assert not s.kinds("folded")
    s.fold(("lid", "tuck"))
    s.run(s.cfg.judge.hold_s + 0.2)
    assert s.kinds("folded") and s.kinds("closed")
    s.fold(("lid",), angle=0.0)
    s.p.physics_step()
    assert s.kinds("fold_lost")[-1]["result"] == "closed"
    summary = summarize([*s.events, {"type": "session_end", "t": s.p.time, "sim_s": s.p.time}])
    assert summary["counts"]["closed"] == summary["counts"]["folded"] == 0


def test_one_substep_regrasp_interrupts_release_and_revokes_retained_credit():
    s = Session()
    s.fold()
    s.run(0.5 + SIM_DT)
    for after_credit in (False, True):
        s.be.touching = [("fbox_front", "robot/left/gripper")]
        s.p.physics_step()  # neither touch lands on a 20 Hz control boundary
        s.be.touching = []
        assert len(s.kinds("fold_lost")) == int(after_credit)
        assert ENV_SPEC.reward.of(s.events) == s.p.counts["folded"] == 0
        s.run(s.cfg.judge.hold_s - 0.1)
        assert s.p.counts["folded"] == 0
        s.run(0.2)
        assert s.p.counts["folded"] == 1
    s.run(s.cfg.judge.remove_s)
    assert len(s.kinds("blank_removed")) == 1 and len(s.kinds("folded")) == 2
    summary = summarize([*s.events, {"type": "session_end", "t": s.p.time, "sim_s": s.p.time}])
    assert summary["counts"]["fold_lost"] == 1
    assert summary["counts"]["folded"] == ENV_SPEC.reward.of(s.events) == 1
    assert summary["metrics"]["time_to_fold_s"]["values"] == [s.kinds("folded")[-1]["after_s"]]


@pytest.mark.parametrize("disturbance", ["corner", "ridge", "inner", "rolled", "housing"])
def test_live_cardboard_geometry_and_release_gate_credit(disturbance):
    s = Session()
    s.b = replace(
        s.b,
        leaves=("corner_body", "ridge_body", "inner_body"),
        sides=((0, "ridge_body", "inner_body", "ridge", "inner", "flat", "rolled"),),
        corners=(("corner", 2),),
        arm_of_body={"robot/housing": "robot"},
    )
    s.p = BoxFoldingProcess(s.cfg, s.be, s.b, s.events.append)
    s.p.reset(0)
    s.fold()
    s.run(0.1)
    for joint in ("corner", "ridge", "inner"):
        s.be.set_joint_state(joint, HALF_PI)
    s.run(s.cfg.judge.hold_s + 0.2)
    assert s.kinds("tucked") and s.p.counts["folded"] == 1
    if disturbance == "housing":
        s.be.touching = [("corner_body", "robot/housing")]
    elif disturbance == "rolled":
        s.be.set_equality_active("rolled", False)
    else:
        s.be.set_joint_state(disturbance, 0)
    s.p.physics_step()
    assert s.p.counts["folded"] == 0 and s.kinds("fold_lost")


def test_last_solved_contact_of_session_cannot_escape_the_retention_gate(monkeypatch):
    s = Session()
    s.fold()
    s.run(1.2 - SIM_DT)
    assert s.p.counts["folded"] == 1
    step = s.be.step

    def final_step(n):
        step(n)
        s.be.touching = [("fbox_front", "robot/left/gripper")]

    monkeypatch.setattr(s.be, "step", final_step)
    s.p.physics_step()
    assert s.kinds("fold_lost")[-1]["t"] == s.p.time
    assert ENV_SPEC.reward.of(s.events) == 0


@pytest.mark.parametrize("depth,valid", [(0.002, True), (0.0025, False), (0.00585, False)])
def test_steel_full_thickness_contact_disqualifies_only_the_current_blank(depth, valid):
    s = Session()
    s.be.name = "steel"
    rows = [(("robot/left/gripper", "fbox_front"), depth, 4.0)]
    s.be.contact_metrics = lambda: rows
    s.p.physics_step()
    rows.clear()
    s.fold()
    s.run(s.cfg.judge.hold_s + 0.2)
    assert bool(s.kinds("folded")) == valid
    assert len(s.kinds("board_penetration")) == int(not valid)
    s.p.reset(0)
    s.fold()
    s.run(s.cfg.judge.hold_s + 0.2)
    assert s.p.counts["folded"] == 1
