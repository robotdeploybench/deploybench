"""Full development orders, one fresh solver per recording and per exact replay."""

import json
import os

import pytest

from deploybench.cli import verify_run
from deploybench.core.registry import _resolve, spec
from deploybench.core.results import read_run
from deploybench.core.timing import Timing
from deploybench.evaluation.audit_cycle import Audit
from deploybench.evaluation.design import CALIBRATION_SEEDS, ROBOT, SEEDS, TASKS, preview_rules, preview_seconds
from deploybench.evaluation.orders import preview_config, preview_expert, target
from deploybench.evaluation.protocol import outcome
from deploybench.evaluation.review_contacts import review
from deploybench.evaluation.session import Tracked
from deploybench.tasks.common.demos import replay_demo

pytestmark = [
    pytest.mark.mujoco,
    pytest.mark.slow,
    pytest.mark.skipif(os.getenv("DEPLOYBENCH_STEEL_ORDERS") != "1", reason="full Steel development sweep"),
]

# Do not consume reserved preview seeds. Additional public development cases are
# outside the scored preview and are never exported as model results.
DEVELOPMENT = [*SEEDS, *CALIBRATION_SEEDS, 100, 101, 102, 103, 104]


@pytest.mark.parametrize("seed", DEVELOPMENT)
@pytest.mark.parametrize("task", TASKS)
def test_steel_reference_order(tmp_path, task, seed):
    seconds = preview_seconds(task)
    condition = dict(seconds=seconds, target=target(task), backend="steel")
    plan = dict(profile="preview", rules=preview_rules(), tasks={task: condition}, models={})
    job = dict(model="expert", task=task, seed=seed)
    ctrl = Tracked(preview_expert(task), plan, job)
    audit = Audit(ctrl, tmp_path, False)
    _resolve(spec(task).runner)(
        tmp_path,
        seconds,
        seed,
        controller=audit,
        backend="steel",
        robot=ROBOT,
        task_cfg=preview_config(task, seconds),
        timing=Timing(),
        after_step=ctrl.monitor,
    )
    audit.finish()
    manifest, events, _ = read_run(tmp_path)
    assert manifest["backend"] == "steel" and manifest["hardware"]["sim_device"].startswith("cuda")
    assert verify_run(tmp_path)[0]
    result = outcome(condition, events[-1])
    stats = audit.result
    assert stats["steps"] * stats["dt"] == pytest.approx(result["actual_s"])
    assert stats["joint_margin_fraction"]
    assert all(row["depth_mm"] is not None and row["peak_contact_n"] is not None for row in stats["contacts"])
    report = replay_demo(tmp_path, tmp_path / "replay")
    stats.update(**job, **result, robot=ROBOT, replay=report, scene_hash=ctrl.scene_hash)
    (tmp_path / "stats.json").write_text(json.dumps(stats, indent=2, allow_nan=False))
    print("STEEL_ORDER", task, seed, result, report["identical"], flush=True)
    assert verify_run(tmp_path / "replay")[0]
    assert report["exact_actions"] and report["identical"] and report["order_equal"]
    inspection = review(tmp_path)
    assert inspection["pairs"] and inspection["peak_contact_n"] > 0
    assert not any("inter-arm" in row["flags"] for row in inspection["review"])
    for row in inspection["review"]:
        if not row["depth_mm"] and not row["peak_contact_n"]:
            continue  # speculative proximity only
        # Match the YAM jig envelope in test_box_folding_contacts. A light
        # brush by the gripper housing is allowed on the lid or inner leaves.
        part, arm = row["pair"]
        assert task == "BoxFolding-v0" and arm.endswith("link_6"), row
        assert part in {"blank/fbox_lid", "blank/fbox_inner_pos", "blank/fbox_inner_neg"}, row
    assert not any(e["type"] == "board_penetration" for e in events)
    assert result["success"] and result["useful"] == target(task)


def test_steel_offline_protocol(tmp_path):
    """Exercise batch admission, three-view recording, receipts and offline resume."""
    from deploybench.evaluation.batch import controls, run, scan
    from deploybench.evaluation.design import design

    plan = design(["dream-1"], dict(profile="preview", backend="steel", preview_seed=0))
    run(plan, tmp_path, controls_only=True)
    checks = controls(plan, tmp_path, verify_only=True)
    assert len(checks) == 24 and checks == json.loads((tmp_path / "controls.json").read_text())
    run(plan, tmp_path, controls_only=True, resume=True)
    _, pending, rows = scan(plan, tmp_path)
    assert len(pending) == len(TASKS)
    assert all(job["model"] == "dream-1" and not folders for job, _, folders in pending)
    assert {row["task"] for row in rows} == set(TASKS)
    for row in rows:
        assert row["model"] == "expert" and row["attempts"] == 1 and not row["calls"]
        assert row["success"] and row["useful"] == target(row["task"])
