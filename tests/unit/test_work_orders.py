"""Finite orders are replayable and leave the native v0 variants available."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from deploybench.assets.scenes.camshaft_tending import blueprint as camshaft_tending
from deploybench.assets.scenes.screw_sorting import blueprint as screw_sorting
from deploybench.core.observations import YAM_CAMERAS
from deploybench.core.registry import _resolve, spec
from deploybench.evaluation.design import PREVIEW_GOALS, TASKS, design, preview_seconds
from deploybench.evaluation.orders import Progress, preview_config, progress, target
from deploybench.tasks.common.demos import manifest_config


def test_calibration_and_preview_share_complete_work_orders():
    preview = design(["gpt-6.3-astra"], {"profile": "preview"})
    calibration = design(["gpt-6.3-astra"], {"profile": "calibration"})
    goals = preview["agent"]["goals"]
    for task, brief in PREVIEW_GOALS.items():
        assert goals[task].startswith(brief) and calibration["agent"]["goals"][task].startswith(brief)
    assert preview["agent"]["history_turns"] == calibration["agent"]["history_turns"] == 2
    assert set(goals) == set(TASKS)
    for task, text in goals.items():
        assert f"{preview_seconds(task):g} simulated seconds" in text and "No replacement stock" in text
        quantity = "one" if target(task) == 1 else str(target(task))
        assert quantity in text.split()
    gate = preview_config("ArtichokeLoading-v0").artichoke.release_untouched_s
    assert f"{gate} seconds" in goals["ArtichokeLoading-v0"]
    assert "single bottom layer" in goals["BoxPacking-v0"]
    folding = goals["BoxFolding-v0"]
    assert "folding jig" in folding and "Extract it and release it upright on the bench" in folding


def test_directions_in_work_orders_match_overhead_cameras():
    top = YAM_CAMERAS["overhead"]
    cfg = preview_config("ScrewSorting-v0")
    eye, aim, _, _, up = screw_sorting.CAMERAS[top]
    right = np.cross(np.subtract(aim, eye), up)
    kinds = sorted(cfg.bin.kinds, key=lambda k: right[:2] @ cfg.compartment_centre(k))
    lengths = [round(1000 * cfg.screws.types[k].shank_len) for k in kinds]
    sorting = PREVIEW_GOALS["ScrewSorting-v0"]
    assert "left to right in the overhead view" in sorting
    assert f"{lengths[0]} mm, {lengths[1]} mm and {lengths[2]} mm" in sorting

    cfg = preview_config("CamshaftTending-v0")
    # The station is at the world origin. The collar must face it from the conveyor.
    up = camshaft_tending.CAMERAS[top][-1]
    assert cfg.seat.collar_to_robot and cfg.layout.conveyor_x > 0 and up == (-1, 0, 0)
    assert "collar toward the top of the overhead view" in PREVIEW_GOALS["CamshaftTending-v0"]


@pytest.mark.parametrize("task", TASKS)
def test_preview_configuration_round_trip(task):
    make = _resolve(spec(task).config)
    native = make().to_dict()
    cfg = preview_config(task)
    loaded = manifest_config(task, json.loads(json.dumps(cfg.to_dict())))
    assert loaded.to_dict() == cfg.to_dict()
    assert make().to_dict() == native
    if task == "BoxPacking-v0":
        assert (native["carton"]["capacity"], native["carton"]["layers"]) == (48, 4)
        assert (cfg.carton.capacity, cfg.carton.layers) == (12, 1)
    elif task == "ScrewSorting-v0":
        assert native["screws"]["batch_per_type"] == 5
        assert cfg.screws.n_batch == 9 and cfg.order_mode
    elif task == "CamshaftTending-v0":
        assert native["supply"]["refill_below"] == 2
        assert cfg.require_end_journals and cfg.supply.refill_below == 0
    elif task == "BoxFolding-v0":
        assert not native["jig"]["enabled"] and cfg.jig.enabled
    else:
        assert cfg.artichoke.pile_init == target(task) == 10 and not cfg.artichoke.pile_target


def test_camshaft_progress_caps_each_rack_separately():
    task = "CamshaftTending-v0"
    p = SimpleNamespace(loaded_by_rack=[6, 4], pending=np.array([False]))
    env = SimpleNamespace(process=p)
    assert progress(task, env) == Progress(9, False, irreversible=True)
    p.loaded_by_rack = [5, 5]
    assert progress(task, env) == Progress(10, True)


def test_order_prompts_match_judge_thresholds():
    art = preview_config("ArtichokeLoading-v0")
    assert f"{art.machine.index_period_s:g} seconds" in PREVIEW_GOALS["ArtichokeLoading-v0"]
    packing = preview_config("BoxPacking-v0")
    goal = PREVIEW_GOALS["BoxPacking-v0"]
    assert f"flat within {packing.judge.flat_tol_deg:g} degrees" in goal
    assert f"long sides within {packing.judge.yaw_tol_deg:g} degrees" in goal
    assert f"untouched for {packing.judge.pack_hold_s:g} seconds" in goal
    assert f"{packing.carton.finish_s:g} more seconds" in goal and "carton_count" in goal
    sorting = preview_config("ScrewSorting-v0").judge
    goal = PREVIEW_GOALS["ScrewSorting-v0"]
    assert f"below {sorting.rest_speed * 1000:g} mm/s" in goal and f"{sorting.rest_s:g} seconds" in goal
    seat = preview_config("CamshaftTending-v0").seat
    goal = PREVIEW_GOALS["CamshaftTending-v0"]
    assert f"{seat.tol_deg:g} degrees" in goal and "both end journals" in goal
    for tol, direction in [
        (seat.tol_axis, "along the shaft"),
        (seat.tol_line, "along the conveyor"),
        (seat.tol_z, "vertically"),
    ]:
        assert f"{tol * 1000:g} mm {direction}" in goal
    fold = preview_config("BoxFolding-v0")
    goal = PREVIEW_GOALS["BoxFolding-v0"]
    assert f"{fold.judge.floor_tilt_deg:g} degrees" in goal and f"{fold.box.judge_tol:g} rad" in goal
    assert f"untouched for {fold.judge.hold_s:g} second" in goal and f"removal {fold.judge.remove_s:g} seconds" in goal


def test_extended_calibration_keeps_stock_and_updates_every_clock():
    from deploybench.core.fingerprint import digest

    name = "gpt-6.3-astra"
    plan = design([name], dict(profile="calibration", calibration_seconds=600))
    assert plan["rules"]["no_progress_s"] == 120 and plan["reference"] is None
    for task, condition in plan["tasks"].items():
        assert condition["seconds"] == 600 and condition["target"] == target(task)
        assert condition["config_hash"] == digest(preview_config(task, 600).to_dict())
        assert plan["models"][name]["estimate"]["per_episode"][task]["calls"] == 300
        goal = plan["agent"]["goals"][task]
        assert "600 simulated seconds" in goal and "120 active seconds" in goal
        assert ("new crease lock" in goal) == (task == "BoxFolding-v0")
    cfg = preview_config("BoxPacking-v0", 600)
    assert cfg.carton.capacity == 12 and cfg.carton.layers == 1
    assert cfg.supply.restock_s == cfg.judge.rework_s == cfg.judge.loose_recycle_s == 600
    assert preview_config("ScrewSorting-v0", 600).judge.loose_s == 600
    assert preview_config("BoxFolding-v0", 600).blank.timeout_s == 600
    assert "no_progress_s" not in design([name], {"profile": "preview"})["rules"]


@pytest.mark.parametrize("seconds", [True, 180.0, 0, 178, 181, 601, 602])
def test_invalid_extension(seconds):
    with pytest.raises(ValueError, match="calibration_seconds"):
        design(["gpt-6.3-astra"], dict(profile="calibration", calibration_seconds=seconds))


@pytest.mark.parametrize("profile", ["native", "preview", "launch", "full"])
def test_extension_only_for_calibration(profile):
    with pytest.raises(ValueError, match="calibration_seconds"):
        design(["gpt-6.3-astra"], dict(profile=profile, calibration_seconds=600))


def test_shared_yam_judges_and_single_task_subset():
    from deploybench.evaluation.design import registry

    task = "ArtichokeLoading-v0"
    cfg = preview_config(task)
    assert cfg.seat_radius_m == 0.03 and cfg.artichoke.require_upright
    assert cfg.artichoke.upright_tol_deg == 30 and cfg.artichoke.release_untouched_s == 0.25
    assert "30 mm" in PREVIEW_GOALS[task] and "30 degrees" in PREVIEW_GOALS[task]
    assert "touching that funnel" in PREVIEW_GOALS[task]
    full = design(list(registry()), dict(profile="preview"))
    single = design(["gpt-6.3-astra"], dict(profile="preview", preview_task=task, preview_seed=1))
    assert full["rules"] == single["rules"] and full["rules"]["fold_progress"]
    assert single["tasks"] == {task: full["tasks"][task]}
    assert single["agent"]["goals"] == {task: full["agent"]["goals"][task]}
    assert single["estimated_calls"] == 479 and single["nominal_sessions"] == 2
    for profile, value in (("native", task), ("calibration", task), ("preview", "bad")):
        with pytest.raises(ValueError, match="preview_task"):
            design(["gpt-6.3-astra"], dict(profile=profile, preview_task=value))


@pytest.mark.parametrize(
    "radius,angle,contact,expected",
    [
        (0.0299, 29.9, True, "loaded"),
        (0.0301, 0, True, "missed"),
        (0.01, 30.1, True, "wrong_orientation"),
        (0, 0, False, "missed"),
    ],
)
def test_seat_requires_contact_radius_and_orientation(radius, angle, contact, expected):
    from deploybench.tasks.artichoke.dynamics import PeelerProcess

    cfg = preview_config("ArtichokeLoading-v0")
    events = []
    judge = SimpleNamespace(
        cfg=cfg,
        loading_hole=0,
        plate_angle=0,
        _credited=np.zeros(1, bool),
        release_gate=None,
        _hole_positions_local=lambda theta: np.zeros((1, 3)),
        _seat_contact=lambda i, k: contact,
        _stats=dict.fromkeys(("loaded", "missed", "wrong_orientation", "double", "loaded_upright"), 0),
        emit=events.append,
    )
    a = np.radians(angle) / 2
    snap = SimpleNamespace(
        hole_of=np.array([0]), local=np.array([[radius, 0, 0]]), quat=np.array([[np.cos(a), np.sin(a), 0, 0]])
    )
    PeelerProcess._judge(judge, snap, 1.1)
    assert events[0]["result"] == expected


def test_fold_progress_is_secondary_and_does_not_double_count():
    from deploybench.evaluation.protocol import fold_progress, outcome

    marks = ["pickup", "wall/front", "wall/front", "corner/0", "tuck/0"]
    assert fold_progress(marks, False) == 28.75
    full = [
        "pickup",
        "seat",
        "extract",
        *[f"wall/{i}" for i in range(4)],
        *[f"corner/{i}" for i in range(4)],
        "tuck/0",
        "tuck/1",
    ]
    assert fold_progress(full, False) == 90 and fold_progress(full, True) == 100
    order = dict(units=0, stop="no_progress", wait_s=0, task_progress=90)
    row = outcome(dict(target=1, seconds=325.5), dict(steps=2000, sim_s=100, controller_stats=dict(order=order)))
    assert row["task_progress"] == 90 and not row["success"]
    assert row["completion_rate"] == row["session_units_per_min"] == 0
