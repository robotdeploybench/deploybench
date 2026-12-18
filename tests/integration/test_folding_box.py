"""Folding box: flat blank settles, scripted spatulas fold and close it, determinism, speed, byte-reproducible build.

No robot: ``_folding_box_rig`` folds the box with kinematic spatulas (mocap plates) that slide under a flap and swing it
about its crease, the motion of a gripper's lower finger, with a plate on the floor standing in for the second hand.
"""

from __future__ import annotations

import hashlib
import time

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

import _folding_box_rig as rig  # noqa: E402

from deploybench.core import assets as library  # noqa: E402
from deploybench.tasks.box_folding.assets import folding_box as fb  # noqa: E402

pytestmark = [pytest.mark.mujoco, pytest.mark.slow]

FLAT = fb.BlankPose(0.0, 0.0, 0.0, (0.0,) * len(fb.HINGES))


def _digest(root):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.iterdir())}


def test_flat_blank_settles_and_stays_flat():
    model, data, handles, p = rig.build_rig(spatulas=False)
    for pose in (FLAT, fb.sample_pose(1), fb.sample_pose(2)):
        rig.reset(model, data, handles, pose, p)
        start = fb.state_vector(data, handles).copy()
        for _ in range(int(5 / model.opt.timestep)):
            mujoco.mj_step(model, data)
        end = fb.state_vector(data, handles)
        assert np.abs(data.qvel).max() < 5e-3
        # on the table, not sunk or bounced; raised flaps hold their angle, so a lifted blank rocks on them a few mm
        assert -2e-4 < end[2] - p.board_t / 2 < (2e-4 if pose == FLAT else 8e-3)
        assert np.abs(end[:2] - start[:2]).max() < 2e-3 and abs(end[7:].max() - start[7:].max()) < 0.02
        assert not fb.judge_fold(fb.joint_angles(data, handles)).folded
        assert not any(fb.lock_flags(data, handles).values())
    assert (
        data.ncon <= 45
    )  # cheap: a few boxes per lying panel (the end walls are three stacked boxes, the ears and strip more)


def test_flaps_stay_where_they_are_pushed():
    model, data, handles, p = rig.build_rig(spatulas=False)
    rig.reset(model, data, handles, fb.BlankPose(0, 0, 0, (0.1,) * 6), p)
    data.qpos[handles.qpos["front"]] = 0.9  # a wall left half-way up
    # Move the coupled flaps with it. Leaving them behind preloads both equality constraints.
    for side in ("pos", "neg"):
        data.qpos[handles.follower_qpos[f"front_flap_{side}"]] = 0.9
    mujoco.mj_forward(model, data)
    for _ in range(int(2 / model.opt.timestep)):
        mujoco.mj_step(model, data)
    assert abs(data.qpos[handles.qpos["front"]] - 0.9) < 0.03  # cardboard memory: no spring-back, no sagging
    assert abs(data.qpos[handles.qpos["end_pos"]] - 0.1) < 0.01


@pytest.fixture(scope="module")
def folded_run():
    model, data, handles, p = rig.build_rig()
    rig.reset(model, data, handles, fb.BlankPose(0.0, 0.0, 0.0, (fb.FoldingBoxParams.memory_lift,) * 6), p)
    log = rig.run_fold(model, data, handles, p, hold_s=5.0)
    return log


def test_scripted_pushers_fold_and_close_the_box(folded_run):
    after = folded_run["snapshot_after_fold"]
    assert after["folded"] and after["closed"] and after["progress"] > 0.97
    assert all(after["locked"].values())
    order = [name for _, name in folded_run["locks"]]
    assert set(order) == set(fb.HINGES)
    assert order.index("front") < order.index("end_pos") and order.index("back") < order.index(
        "end_pos"
    )  # the FEFCO 0427 order
    assert order.index("tuck") <= order.index("lid")


def test_box_stays_folded_for_five_seconds(folded_run):
    final = folded_run["final"]
    assert final["folded"] and final["closed"] and all(final["locked"].values())
    assert folded_run["hold_angle_drift"] < 0.01  # rad over the 5 s hold


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_fold_works_from_jittered_blanks(seed):
    model, data, handles, p = rig.build_rig()
    rig.reset(model, data, handles, fb.sample_pose(seed), p)
    log = rig.run_fold(model, data, handles, p, hold_s=1.0)
    assert log["final"]["closed"], log["final"]["angles"]


def test_an_unfolded_box_is_not_judged_folded_after_wrong_pushes():
    model, data, handles, p = rig.build_rig()
    rig.reset(model, data, handles, fb.BlankPose(0, 0, 0, (0.1,) * 6), p)
    log = rig.run_fold(model, data, handles, p, hold_s=0.5, order=("front", "back"))
    assert not log["final"]["folded"] and not log["final"]["closed"]  # two walls up is not a box


def test_determinism_same_seed_same_bits():
    def run():
        model, data, handles, p = rig.build_rig()
        rig.reset(model, data, handles, fb.sample_pose(5), p)
        trace = []
        rig.run_fold(model, data, handles, p, hold_s=0.5, record=lambda m, d: trace.append(fb.state_vector(d, handles)))
        return np.array(trace), data.qpos.copy()

    (a, qa), (b, qb) = run(), run()
    assert a.tobytes() == b.tobytes() and qa.tobytes() == qb.tobytes()


def test_step_rate_at_the_task_timestep(capsys):
    model, data, handles, p = rig.build_rig(spatulas=False)
    rig.reset(model, data, handles, fb.sample_pose(3), p)
    n = 4000
    t = time.perf_counter()
    for _ in range(n):
        mujoco.mj_step(model, data)
    rate = n / (time.perf_counter() - t)
    print(f"folding box alone: {rate:.0f} steps/s at dt={model.opt.timestep}")
    assert rate > 3000  # a loose floor (it measures ~50k/s on a laptop): catches a contact explosion only


def test_build_is_byte_reproducible_and_goes_through_the_library(tmp_path, monkeypatch):
    a, b = tmp_path / "a", tmp_path / "b"
    fb.box_mjcf(a)
    fb.box_mjcf(b)
    assert _digest(a) == _digest(b) and (a / "physics.json").is_file()
    assert {"model.xml", "physics.json", "tex_fbox_atlas.png"} == set(_digest(a))
    variant = fb.FoldingBoxParams(wall_h=0.065)  # not packaged: built into two separate caches
    paths = []
    for name in ("c1", "c2"):
        monkeypatch.setenv("DEPLOYBENCH_CACHE", str(tmp_path / name))
        paths.append(fb.box_asset(variant))
    assert paths[0] != paths[1] and str(tmp_path) in str(paths[0])
    assert _digest(paths[0].parent) == _digest(paths[1].parent)
    assert library._matches(paths[0].parent, fb.box_parameters(variant))


def test_standalone_model_attaches_like_a_pool_body(tmp_path):
    """The task scene attaches the model with a prefix (``attach_pool_body``): equalities and exclusions must survive."""
    path = fb.box_mjcf(tmp_path)
    parent = mujoco.MjSpec.from_string(
        '<mujoco><worldbody><geom name="table" type="plane" size="1 1 .1"/></worldbody></mujoco>'
    )
    child = mujoco.MjSpec.from_file(str(path))
    parent.attach(child, prefix="box/", frame=parent.worldbody.add_frame())
    model = parent.compile()
    handles = fb.FoldingBoxHandles(model, prefix="box/")
    data = mujoco.MjData(model)
    fb.set_pose(model, data, handles, FLAT, 0.0)
    mujoco.mj_forward(model, data)
    for _ in range(200):
        mujoco.mj_step(model, data)
    assert model.neq == len(fb.HINGES) + 4 + 2 + 2 * 2
    # One plane contact manifold per solid board part, up to four points per manifold.
    table = model.geom("table").id
    contacts = [int(b if a == table else a) for a, b in data.contact.geom]
    assert all(table in pair for pair in data.contact.geom)
    solid = set(np.flatnonzero((model.geom_contype | model.geom_conaffinity) != 0)) - {table}
    assert len(solid) == len(fb.PANELS) + len(fb.FOLLOWERS) + 4
    assert set(contacts) == solid and max(contacts.count(g) for g in solid) <= 4
    assert model.body_subtreemass[model.body("box/body").id] == pytest.approx(fb.FoldingBoxParams().total_mass)
    assert abs(data.qpos[handles.free_adr + 2] - fb.FoldingBoxParams.board_t / 2) < 2e-4
