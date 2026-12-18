import json

import pytest

pytest.importorskip("mujoco")
pytest.importorskip("mink")

pytestmark = [pytest.mark.mujoco, pytest.mark.slow]


def test_expert_loads_holes_through_the_action_space_and_records_a_demo(tmp_path):
    from deploybench.demonstrations.record_demos import main

    assert main(["ArtichokeLoading-v0", "--out", str(tmp_path), "--seconds", "20", "--no-images"]) == 0
    run = tmp_path / "seed00000"
    summary = json.loads((run / "summary.json").read_text())
    assert summary["counts"]["loaded"] >= 1
    assert (run / "demo.npz").is_file()


@pytest.mark.parametrize("seed", [0, 1])
def test_closed_batch_uses_both_arms_and_discharges_ten_distinct_heads(seed):
    import numpy as np

    from deploybench.tasks.artichoke.env import CONTROL_DT, make_env
    from deploybench.tasks.artichoke.planner import make_expert

    env = make_env()
    try:
        obs, _ = env.reset(seed=seed)
        expert = make_expert()
        expert.reset(env, obs)
        events = []
        assignments = [set(), set()]
        for _ in range(round(120 / CONTROL_DT)):
            time = env.sim.data.time
            qpos = env.sim.data.qpos.copy()
            action = expert.act(obs)
            # Even a rejected preview cannot advance the session clock or move a body.
            assert env.sim.data.time == time
            np.testing.assert_array_equal(env.sim.data.qpos, qpos)
            plan = expert.annotate()
            for targets, item, state in zip(assignments, plan["arm_target"], plan["arm_state"], strict=True):
                if state == "release":
                    assert item >= 0
                    targets.add(item)
            obs, _, _, _, info = env.step(action)
            events.extend(info["events"])
            for event in info["events"]:
                if event.get("result") == "loaded":
                    snap = env.process.snapshot()
                    (item,) = np.flatnonzero(snap.hole_of == event["hole"])
                    assert snap.local[item, 2] <= env.cfg.geom.plate_top + 0.004
        loads = [e for e in events if e.get("result") == "loaded"]
        processed = [e["art"] for e in events if e["type"] == "processed"]
        assert len(loads) == len(processed) == len(set(processed)) == 10
        assert all(e["n"] == 1 and e["period_s"] == 2.2 and not e.get("held") for e in loads)
        assert all(e["upright"] for e in loads)
        assert not any(e.get("held") or e["type"] in {"dropped", "spilled"} for e in events)
        for load, discharge in zip(loads, (e for e in events if e["type"] == "processed"), strict=True):
            assert discharge["hole"] == load["hole"]
            assert discharge["t"] - load["t"] == pytest.approx(8 * 2.2)
        left, right = assignments
        assert left and right and left.isdisjoint(right)
        assert left | right == set(processed)
    finally:
        env.close()
