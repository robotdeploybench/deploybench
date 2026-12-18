"""The snap-lock fast path must preserve every transition of the pure rule."""

import math
from dataclasses import replace
from itertools import product

from test_box_folding_process import Session

from deploybench.tasks.box_folding.assets.folding_box import FOLDED, HINGES, lock_rule


def test_all_pairs_of_crease_patterns_match_full_cascade():
    station = Session()
    tol = station.cfg.box.lock_tol
    patterns = [dict(zip(HINGES, values, strict=True)) for values in product((0.0, FOLDED), repeat=len(HINGES))]
    # A first pattern establishes already-latched panels. On the next tick,
    # any panel can enter or leave tolerance and multiple locks can cascade.
    for first, second in product(patterns, repeat=2):
        station.p._release_all()
        station.events.clear()
        locked = dict.fromkeys(HINGES, False)
        expected = []
        for angles in (first, second):
            for _ in range(3):
                for panel, ok in lock_rule(angles, locked, tol).items():
                    if ok and not locked[panel]:
                        locked[panel] = True
                        expected.append(panel)
            for joint, angle in zip(station.b.creases, angles.values(), strict=True):
                station.be.set_joint_state(joint, angle)
            station.p._update_locks()
            assert [event["panel"] for event in station.events] == expected
            assert [station.be.eq[name] for name in station.b.locks] == list(locked.values())


def test_candidate_on_tolerance_boundary_locks_on_that_step():
    station = Session()
    station.cfg.box = replace(station.cfg.box, lock_tol=0.125)
    edge = FOLDED + station.cfg.box.lock_tol
    station.fold(HINGES, math.nextafter(edge, math.inf))
    station.p.physics_step()
    assert not station.kinds("locked")
    station.fold(HINGES, edge)
    station.p.physics_step()
    assert [event["panel"] for event in station.kinds("locked")] == [
        "front",
        "back",
        "end_pos",
        "end_neg",
        "tuck",
        "lid",
    ]
    assert all(event["t"] == station.be.dt for event in station.kinds("locked"))
