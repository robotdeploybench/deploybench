"""Replicated worlds must reproduce the single-world Steel backend exactly on CUDA."""

import json
import os

import numpy as np
import pytest

pytestmark = [
    pytest.mark.mujoco,
    pytest.mark.skipif(os.getenv("DEPLOYBENCH_TEST_STEEL") != "1", reason="requires Steel and CUDA"),
]

TASKS = ("box_packing", "screw_sorting", "camshaft", "box_folding_jig", "box_folding")


class Trace:
    def __init__(self, env):
        self.env, self.rows = env, []

    def add(self, frame, obs, raw, action):
        self.rows.append(np.concatenate([self.env.sim.data.qpos, self.env.sim.data.qvel, action]))


def episode(env, expert, task, seed, frames):
    """Full coordinates, velocities, actions and events of one scripted episode."""
    from deploybench.demonstrations.rollout import rollout

    trace = Trace(env)
    record = rollout(task, env, expert, seed, "ocbench", frames, trace)
    return np.array(trace.rows), json.dumps(record["events"], default=lambda x: x.tolist()), record["end"]


def fail_mid_episode(env, expert, task, seed, frames):
    if seed < 0:
        env.reset(0)
        env.step(None)
        raise ValueError("planned failure")
    return episode(env, expert, task, seed, frames)


def _same(a, b):
    np.testing.assert_array_equal(a[0], b[0])
    assert a[1:] == b[1:]


@pytest.mark.parametrize("task", TASKS)
def test_worlds_match_the_reference_with_staggered_resets(task, monkeypatch):
    from newton._src.sim import collide

    from deploybench.demonstrations import station
    from deploybench.demonstrations.steel_pool import SteelPool

    # Unequal lengths restart lanes while their neighbors are mid-episode. Repeated
    # seeds land on different lanes, next to different neighbors.
    jobs = [(100, 150), (101, 40), (102, 95), (103, 23), (100, 150), (104, 61), (101, 40), (100, 150)]
    # One Box Folding world falls below the pair count where Newton splits its GJK/MPR
    # kernel. Select the split kernel here too, or contacts differ in their last bit.
    monkeypatch.setattr(collide, "_SPLIT_GJK_MPR_FULL_PAIR_COUNT_THRESHOLD", 0)
    monkeypatch.setattr(collide, "_SPLIT_GJK_MPR_LEAN_PAIR_COUNT_THRESHOLD", 0)
    env, factory = station(task, backend="steel")
    try:
        reference = {job: episode(env, factory(), task, *job) for job in sorted(set(jobs))}
    finally:
        env.close()
    for worlds, workers, align in ((1, 1, None), (3, 2, 1), (5, 2, None)):
        with SteelPool(dict(task=task, fps=30), episode, worlds, workers, align=align) as pool:
            futures = [(job, pool.submit(task, *job)) for job in jobs]
            for job, future in futures:
                _same(future.result(), reference[job])
        assert pool.stats["worlds"] == worlds


def test_artichoke_plans_match_the_reference(monkeypatch):
    """Each lane predicts in a private world while its neighbors keep moving."""
    from newton._src.sim import collide

    from deploybench.demonstrations import station
    from deploybench.demonstrations.steel_pool import SteelPool

    monkeypatch.setattr(collide, "_SPLIT_GJK_MPR_FULL_PAIR_COUNT_THRESHOLD", 0)
    monkeypatch.setattr(collide, "_SPLIT_GJK_MPR_LEAN_PAIR_COUNT_THRESHOLD", 0)
    # Long enough to plan, execute one transfer and plan again from the disturbed heap.
    jobs = [(100, 360), (101, 360), (102, 120)]
    env, factory = station("artichoke", backend="steel")
    try:
        reference = {job: episode(env, factory(), "artichoke", *job) for job in jobs}
    finally:
        env.close()
    with SteelPool(dict(task="artichoke", fps=30), episode, 3, 2) as pool:
        futures = [(job, pool.submit("artichoke", *job)) for job in jobs + jobs[:1]]
        for job, future in futures:
            _same(future.result(), reference[job])
    assert pool.stats["preview_steps"] < pool.stats["preview_lane_steps"]  # Plans overlapped.


def _batch(worlds, **options):
    from deploybench.demonstrations import station
    from deploybench.sim.steel_batch import SteelBatch
    from deploybench.sim.steel_lane import Blueprint, lane_factory

    with lane_factory(Blueprint):
        env, _ = station("box_packing", backend="steel")
    return SteelBatch(env.sim.model, worlds, **options)


def test_masked_reset_preserves_neighbors_and_matches_a_fresh_world():
    runs = []
    for edit in (False, True):
        batch = _batch(3)
        # Compile-time poses drop the part pool, so every world is rich in new contacts.
        batch.step(15)
        if edit:
            batch.write_states([1])
            batch.reset_solver([1])
        batch.step(15)
        batch.check()
        runs.append((batch.q.copy(), batch.qd.copy()))
        if not edit:
            fresh = _batch(1)
            fresh.step(15)
        batch.close()
    for kept in (0, 2):
        np.testing.assert_array_equal(runs[0][0][kept], runs[1][0][kept])
        np.testing.assert_array_equal(runs[0][1][kept], runs[1][1][kept])
    assert np.abs(runs[0][0][1] - runs[1][0][1]).max() > 1e-4
    np.testing.assert_array_equal(runs[1][0][1], fresh.q[0])
    np.testing.assert_array_equal(runs[1][1][1], fresh.qd[0])


def test_graphs_match_eager_steps():
    poses = []
    for graph in (True, False):
        batch = _batch(2, graph=graph)
        batch.step(25)
        poses.append(batch.q.copy())
        np.testing.assert_array_equal(batch.state.joint_q.numpy().reshape(2, -1), batch.q)
        contacts = batch.solved_contacts(1)
        assert len(contacts) and np.isfinite(contacts["force"]).all()
        batch.close()
    np.testing.assert_array_equal(*poses)


def test_row_overflow_is_reported_for_the_affected_world_only():
    batch = _batch(2, free_body_constraint_max=16, warn_constraint_overflow=False)
    # World 1 has no shapes in contact. World 0 needs far more than 16 rows.
    batch.host["groups"][1] = 0
    batch.upload("groups")
    batch.step(40)
    assert batch.overflowed().tolist() == [True, False]
    with pytest.raises(RuntimeError, match="dropped"):
        batch.check()
    batch.reset_solver([0])
    assert not batch.overflowed().any()
    batch.close()


def test_failed_episode_leaves_the_engine_usable():
    from deploybench.demonstrations.steel_pool import SteelPool

    task = "box_packing"
    with SteelPool(dict(task=task, fps=30), fail_mid_episode, 2, 1) as pool:
        good = pool.submit(task, 100, 30)
        bad = pool.submit(task, -1, 30)
        again = [pool.submit(task, 100, 30) for _ in range(3)]
        with pytest.raises(RuntimeError, match="planned failure"):
            bad.result()
        for future in again:
            _same(future.result(), good.result())


def test_cancelled_work_does_not_delay_shutdown():
    import time

    from deploybench.demonstrations.steel_pool import SteelPool

    with SteelPool(dict(task="box_packing", fps=30), episode, 2, 1) as pool:
        pool.submit("box_packing", 100, 3).result()
        futures = [pool.submit("box_packing", seed, 18000) for seed in range(100, 106)]
        start = time.perf_counter()
        for future in futures:
            future.cancel()
    assert time.perf_counter() - start < 15


def test_two_engines_split_seeds_and_match_one_engine(tmp_path, monkeypatch):
    from deploybench.cli import main

    # Two visible entries of the same GPU start two real solver processes.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,0")
    logs = []
    for name, worlds, devices in (("one", "4", ["0"]), ("two", "2", ["0", "1"])):
        flags = ["--backend", "steel", "--worlds", worlds, "--workers", "4", "--devices", *devices]
        limits = ["--seeds", "100:107", "--timeout", "1.5", "--out", str(tmp_path / name)]
        assert main(["demos", "validate", "box_packing", *flags, *limits]) == 0
        logs.append([json.loads(line) for line in (tmp_path / name / "box_packing/episodes.jsonl").open()])
    assert [row["seed"] for row in logs[1]] == list(range(100, 107))
    assert [row.pop("steel_worlds") for row in logs[0]] == [4] * 7
    assert [row.pop("steel_worlds") for row in logs[1]] == [2] * 7
    assert logs[0] == logs[1]
