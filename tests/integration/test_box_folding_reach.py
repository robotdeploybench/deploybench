"""Reachability of the bench area where the blank lies, for the reference robot (kinematic IK success map)."""

from __future__ import annotations

import math

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("mink")

from deploybench.embodiments import get  # noqa: E402
from deploybench.sim.ik import ArmIK  # noqa: E402
from deploybench.tasks._control_utils import heading_frame, quat_conj, quat_mul  # noqa: E402
from deploybench.tasks.box_folding.config import BoxFoldingConfig  # noqa: E402

pytestmark = pytest.mark.mujoco


def success_map(pitches=(90, 70, 50), flips=(False, True), z=0.02, step=0.06, iters=80):
    """Fraction of the grid around the blank each arm reaches (tool within 5 mm and 3 degrees) with any tried tool pose.

    The area is the blank's footprint grown by its working margin: x within 0.24 m of the blank centre, y from 0.19 m
    in front of it to 0.25 m behind it (the lid side). ``pitches`` are the tool's angle below horizontal (90 = straight
    down), ``flips`` roll the tool half a turn about its approach axis. Both arms use the same points; the left arm
    heads +x, the right arm -x.
    """
    cfg = BoxFoldingConfig().layout
    ik = ArmIK(get("aloha_bimanual"), dt_control=0.05)
    xs = cfg.blank_x + np.arange(-0.24, 0.2401, step)
    ys = cfg.blank_y + np.arange(-0.19, 0.2501, step)
    hits = {"left": 0, "right": 0}
    for x in xs:
        for y in ys:
            for arm, yaw in (("left", 0.0), ("right", math.pi)):
                ok = False
                for pitch in pitches:
                    for flip in flips:
                        if ok:
                            break
                        quat = heading_frame(yaw, math.radians(pitch), flip)[0]
                        target = np.array([x, y, z])
                        q = np.array(ik.home)
                        for _ in range(iters):
                            q = ik.solve(q, {arm: (target, quat)})
                        pos, rot = ik.tcp_poses(q)[arm]
                        dq = quat_mul(quat_conj(rot), quat)
                        ok = bool(np.linalg.norm(pos - target) < 0.005 and 2 * math.acos(min(1.0, abs(dq[0]))) < 0.05)
                hits[arm] += ok
    n = len(xs) * len(ys)
    return {arm: v / n for arm, v in hits.items()}, n


def test_most_of_the_blank_area_is_reached_by_each_arm():
    frac, n = success_map()
    assert n >= 50
    assert frac["left"] >= 0.9 and frac["right"] >= 0.9, frac
