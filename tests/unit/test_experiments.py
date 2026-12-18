import pytest

from deploybench.evaluation.experiments import load, prepare


def design():
    return {
        "seeds": {"development": [0, 1]},
        "conditions": {"hold": {"task": "ArtichokeLoading-v0", "level": "L2-sustained"}},
    }


def test_level_duration_and_partition_hygiene():
    cfg = design()
    cfg["seeds"]["calibration"] = [98761]
    plan = prepare(cfg, "development")
    assert plan["conditions"]["hold"]["seconds"] == 600
    assert "98761" not in str(plan["seeds"])
    assert plan["seeds"] == [0, 1]
    cfg["seeds"]["held_out"] = [98761]
    with pytest.raises(ValueError, match="overlap"):
        prepare(cfg, "development")


@pytest.mark.parametrize(
    "changes",
    [
        {"workers": 0},
        {"workers": 2, "gpus": [0]},
        {"threads": -2},
        {"seeds": {"development": [0, 0]}},
        {"seeds": {"calibration": [100], "development": [1]}},
        {"conditions": {}},
        {"gpu": [0]},
    ],
)
def test_invalid_design_rejected(changes):
    with pytest.raises(ValueError):
        prepare({**design(), **changes}, "development")


def test_duplicate_experiment_and_keys(tmp_path):
    cfg = design()
    cfg["conditions"]["other"] = cfg["conditions"]["hold"].copy()
    with pytest.raises(ValueError, match="duplicate"):
        prepare(cfg, "development")
    path = tmp_path / "bad.json"
    path.write_text('{"a": 1,"a": 2}')
    with pytest.raises(ValueError, match="duplicate"):
        load(path)


@pytest.mark.parametrize(
    "row",
    [
        {"robot": "unknown"},
        {"robot": "aloha_bimanual"},
        {"robot": "franka_panda_pair_robotiq2f85", "controller": "expert"},
        {"controller": "unknown"},
        {"controller": "expert_video"},
        {"policy": "not-a-factory"},
        {"timing": {"mode": "latency_charged", "delay_ms": True}},
        {"timing": {"period": 1}},
    ],
)
def test_reject_invalid_condition_before_scheduling(row):
    cfg = design()
    cfg["conditions"]["hold"].update(row)
    with pytest.raises(ValueError):
        prepare(cfg, "development")


@pytest.mark.parametrize("seed", [102, 103, 111, 200, 201, 202, 203, 215, 305, 311, 407, 523])
def test_prior_development_seeds_cannot_be_private(seed):
    cfg = design()
    cfg["seeds"]["held_out"] = [seed]
    with pytest.raises(ValueError, match="development only"):
        prepare(cfg, "development")


@pytest.mark.parametrize(
    "extra",
    [
        {"robot": "i2rt_yam_bimanual"},
        {"seconds": 600.0},
        {"level": "L2"},
        {"timing": {"mode": "latency_charged", "delay_ms": 10.0}},
        {"controller": "deploybench.tasks.box_packing.expert:make_expert"},
    ],
)
def test_equivalent_conditions_are_duplicates(extra):
    first = {
        "task": "BoxPacking-v0",
        "controller": "expert",
        "seconds": 600,
        "timing": {"mode": "latency_charged", "delay_ms": 10},
    }
    if "level" in extra:
        first["task"] = "CamshaftTending-v0"
    cfg = {"seeds": {"development": [0]}, "conditions": {"a": first, "b": {**first, **extra}}}
    with pytest.raises(ValueError, match="duplicate"):
        prepare(cfg, "development")


def test_jig_expert_and_bare_bench_hold_coexist():
    cfg = {
        "seeds": {"development": [0]},
        "conditions": {
            "jig": {"task": "BoxFolding-v0", "level": "jig", "controller": "expert", "robot": "aloha_bimanual"},
            "hold": {"task": "BoxFolding-v0", "robot": "aloha_bimanual"},
        },
    }
    assert len(prepare(cfg, "development")["conditions"]) == 2


@pytest.mark.parametrize(
    "task,robot",
    [
        ("BoxPacking-v0", "franka_fr3_duo_robotiq2f85"),
        ("CamshaftTending-v0", "franka_panda_pair_robotiq2f85"),
    ],
)
def test_development_expert_on_franka(task, robot):
    cfg = design()
    cfg["conditions"] = {"test": dict(task=task, controller="expert", robot=robot)}
    row = prepare(cfg, "development")["conditions"]["test"]
    assert row["robot"] == robot
    assert row["args"][row["args"].index("--controller") + 1] == "expert"


@pytest.mark.parametrize("task", ["ArtichokeLoading-v0", "ScrewSorting-v0"])
def test_yam_only_plans_refuse_franka_before_execution(task):
    cfg = design()
    cfg["conditions"] = {"test": dict(task=task, controller="expert", robot="franka_fr3_duo_robotiq2f85")}
    with pytest.raises(ValueError, match="unsupported robot"):
        prepare(cfg, "development")


def test_plan_distinguishes_control_modes():
    cfg = design()
    base = dict(cfg["conditions"]["hold"], policy="example:factory")
    cfg["conditions"] = {
        mode: dict(base, control_mode=mode) for mode in ("joint_pos", "eef_delta_pose", "eef_abs_pose")
    }
    plan = prepare(cfg, "development")
    for mode, condition in plan["conditions"].items():
        args = condition["args"]
        assert args[args.index("--control-mode") + 1] == mode
    cfg["conditions"]["default"] = base
    with pytest.raises(ValueError, match="duplicate"):
        prepare(cfg, "development")
