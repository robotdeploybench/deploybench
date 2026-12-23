"""Settings, selection and secret isolation, without provider calls."""

import json
from pathlib import Path

import pytest

from deploybench.cli import main
from deploybench.evaluation.cli import DEFAULT_SETTINGS, read_settings
from deploybench.evaluation.design import registry

ROOT = Path(__file__).resolve().parents[2]


def dry_run(capsys, *args):
    assert main(["evaluate", "--dry-run", *args]) == 0
    return json.loads(capsys.readouterr().out)


def test_yaml_default_selection_and_limits(tmp_path, monkeypatch, capsys):
    pytest.importorskip("yaml")
    monkeypatch.chdir(tmp_path)
    DEFAULT_SETTINGS.parent.mkdir()
    DEFAULT_SETTINGS.write_bytes((ROOT / DEFAULT_SETTINGS).read_bytes())
    monkeypatch.setenv("OPENAI_API_KEY", "openai-sentinel")
    monkeypatch.setenv("OPENROUTER_API_KEY", "router-sentinel")
    p = dry_run(capsys)
    assert p == dry_run(capsys, "--settings", str(DEFAULT_SETTINGS))
    assert "cohort: projected call limit exceeded" in p["budget_warnings"]
    assert "cohort: projected spend limit exceeded" in p["budget_warnings"]
    assert p["profile"] == "preview" and p["agent"]["chunk_steps"] == 40
    assert (
        set(p["models"])
        == set(registry())
        == {
            "gpt-6.3-astra",
            "claude-fable-5.2",
            "claude-opus-5.5",
            "claude-opus-5.6",
            "gemini-4-neon",
            "grok-4.7",
            "dream-1",
            "molmoact2",
            "pi0.5",
            "lingbot-vla-v2-6b",
            "gr00t-n1.7",
        }
    )
    assert p["seeds"] == [0, 1, 3]
    assert len(p["jobs"]) == 180 and sum(j["model"] == "expert" for j in p["jobs"]) == 15
    assert all("args" not in t for t in p["tasks"].values())
    assert {k: t["seconds"] for k, t in p["tasks"].items()} == {
        "ArtichokeLoading-v0": 957.5,
        "BoxPacking-v0": 463,
        "ScrewSorting-v0": 691.5,
        "CamshaftTending-v0": 1011,
        "BoxFolding-v0": 325.5,
    }
    assert p["tasks"]["BoxFolding-v0"]["order"]["fixture"] == "jig"
    with pytest.raises(SystemExit):
        main(["evaluate", "--settings", str(DEFAULT_SETTINGS), "--live", "--out", "blocked"])
    assert not Path("blocked").exists()
    assert set(p["agent"]["goals"]) == set(p["tasks"])
    assert "12 boxes" in p["agent"]["goals"]["BoxPacking-v0"]
    assert "9 M3 screws" in p["agent"]["goals"]["ScrewSorting-v0"]
    assert p["settings"]["max_calls"] == 48 and p["settings"]["max_usd"] == 5
    assert p["models"]["gpt-6.3-astra"]["options"]["min_interval_s"] == 19
    projected = p["models"]["gpt-6.3-astra"]["estimate"]["total"]
    assert projected["estimated_usd"] == pytest.approx(124.272)
    assert projected["input_tokens"] == 12945000 and projected["image_tokens"] is None
    assert p["ready_models"] == [] and "sentinel" not in json.dumps(p)
    assert dry_run(capsys, "--all") == p
    assert dry_run(capsys, "--all", "--settings", str(DEFAULT_SETTINGS)) == p
    name = "gpt-6.3-astra"
    filtered = dry_run(capsys, "--model", name)
    assert filtered == dry_run(capsys, "--model", name, "--settings", str(DEFAULT_SETTINGS))
    for key in ("profile", "tasks", "settings", "agent", "seeds"):
        assert filtered[key] == p[key]
    assert filtered["models"] == {name: p["models"][name]}
    assert filtered["estimated_calls"] == 5178
    assert filtered["jobs"] == [j for j in p["jobs"] if j["model"] in ("expert", name)]


def test_opus_56_pilot_is_separate_from_published_lineup(capsys):
    name = "claude-opus-5.6"
    plan = dry_run(capsys, "--model", name)
    assert list(plan["models"]) == [name] and plan["ready_models"] == []
    row = plan["models"][name]
    assert row["checkpoint"] == row["options"]["revision"] == "claude-opus-5-6"
    assert row["pricing_date"] == "2026-12-22"
    assert row["chunk_ticks"] == 40 and row["options"]["max_tokens"] == 512
    assert row["options"]["validated"] is False
    assert row["options"]["max_calls"] == 30 and row["options"]["max_usd"] == 1
    assert name not in read_settings(ROOT / "configs/yam5.yaml")["models"]


@pytest.mark.parametrize("selector", [[], ["--all"], ["--model", "gpt-6.3-astra"]])
def test_missing_default_never_switches_profiles(tmp_path, monkeypatch, capsys, selector):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit):
        dry_run(capsys, *selector)
    error = capsys.readouterr().err
    assert str(DEFAULT_SETTINGS) in error and "--settings" in error


@pytest.mark.parametrize("mode", ["--controls", "--live"])
def test_execution_requires_explicit_settings(tmp_path, capsys, mode):
    out = tmp_path / "unselected"
    with pytest.raises(SystemExit):
        main(["evaluate", mode, "--all", "--out", str(out)])
    assert "--settings" in capsys.readouterr().err
    assert not out.exists()


def test_settings_require_selection_and_reject_secret_fields(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    settings = Path("settings.json")
    settings.write_text('{"models": {"claude-fable-5.2": {}}}')
    plan = dry_run(capsys, "--settings", str(settings))
    assert plan["profile"] == "preview" and list(plan["models"]) == ["claude-fable-5.2"]
    assert dry_run(capsys, "--all", "--settings", str(settings)) == plan
    with pytest.raises(SystemExit):
        main(["evaluate", "--dry-run", "--model", "grok-4.7", "--settings", str(settings)])
    for raw in ("[]", '{"models":[]}', '{"models":{}}', '{"models":{"claude-fable-5.2":{"api_key":"sentinel"}}}'):
        settings.write_text(raw)
        with pytest.raises(SystemExit):
            main(["evaluate", "--dry-run", "--settings", str(settings)])
        assert "sentinel" not in str(capsys.readouterr())


def test_reject_malformed_yaml_and_duplicate_keys(tmp_path):
    pytest.importorskip("yaml")
    settings = tmp_path / "settings.yml"
    for source in ("max_calls: 1\nmax_calls: 2\n", "models: [sentinel\n"):
        settings.write_text(source)
        with pytest.raises(ValueError, match="invalid or duplicate") as exc:
            read_settings(settings)
        assert "sentinel" not in str(exc.value)


def test_pilot_selection_uses_configured_language_models_only(tmp_path):
    from deploybench.evaluation.pilot import pilot

    for name in ("dream-1", "grok-4.7"):
        with pytest.raises(ValueError, match="configured pilot model"):
            pilot(tmp_path / "unused", name, {"models": {"dream-1": {}}})
    assert not (tmp_path / "unused").exists()


def test_isolated_astra_calibration(capsys, monkeypatch):
    pytest.importorskip("yaml")
    name = "gpt-6.3-astra"
    task = "BoxPacking-v0"
    monkeypatch.setenv("OPENAI_API_KEY", "offline-sentinel")
    settings = str(ROOT / "examples/astra-box-packing.yaml")
    p = dry_run(capsys, "--settings", settings)
    assert p == dry_run(capsys, "--calibration", "--settings", settings, "--model", name)
    assert p["jobs"] == [{"model": name, "task": task, "seed": 8}]
    assert p["nominal_sessions"] == 1 and p["reference"] is None and p["profile"] == "calibration"
    assert list(p["tasks"]) == list(p["agent"]["goals"]) == p["models"][name]["tasks"] == [task]
    assert p["seeds"] == [8] and p["tasks"][task]["seconds"] == 180 and p["tasks"][task]["target"] == 12
    assert p["agent"]["chunk_steps"] == 40 and p["control_hz"] == 20
    assert not p["budget_warnings"] and p["estimated_calls"] == 90 and p["estimated_usd"] == pytest.approx(2.16)
    assert p["settings"]["max_attempts"] == 1 and p["excluded_models"] == [name]
    for limits in (p["settings"], p["models"][name]["options"]):
        assert limits["max_usd"] == 5 and limits["max_calls"] == 100
    assert "offline-sentinel" not in json.dumps(p)


@pytest.mark.parametrize(
    "case",
    [
        None,
        {},
        {"task": "BoxPacking-v0"},
        {"task": "unknown", "seed": 8},
        {"task": "BoxPacking-v0", "seed": 0},
        {"task": "BoxPacking-v0", "seed": 8.0},
        {"task": "BoxPacking-v0", "seed": 9, "extra": "sentinel"},
    ],
)
def test_invalid_calibration_case_never_expands_to_full_batch(case):
    from deploybench.evaluation.design import design

    with pytest.raises(ValueError, match="calibration_case"):
        design(["gpt-6.3-astra"], {"profile": "calibration", "calibration_case": case})


def test_calibration_case_cannot_select_scored_or_multiple_models():
    from deploybench.evaluation.design import design

    case = {"task": "BoxPacking-v0", "seed": 9}
    for profile, names in (("preview", ["gpt-6.3-astra"]), ("calibration", ["gpt-6.3-astra", "dream-1"])):
        with pytest.raises(ValueError, match="calibration_case"):
            design(names, {"profile": profile, "calibration_case": case})


def test_extended_astra_dry_run_retains_budget_limits(tmp_path, capsys):
    pytest.importorskip("yaml")
    settings = read_settings(ROOT / "examples/astra-box-packing.yaml")
    path = tmp_path / "extended.json"
    path.write_text(json.dumps(dict(settings, calibration_seconds=600)))
    plan = dry_run(capsys, "--settings", str(path))
    assert len(plan["jobs"]) == 1 and plan["tasks"]["BoxPacking-v0"]["target"] == 12
    assert plan["estimated_calls"] == 300 and plan["estimated_usd"] == pytest.approx(7.20)
    assert plan["settings"]["max_calls"] == 100 and plan["settings"]["max_usd"] == 5
    assert "cohort: projected call limit exceeded" in plan["budget_warnings"]
    assert "cohort: projected spend limit exceeded" in plan["budget_warnings"]


@pytest.mark.parametrize("seed", [0, 1, 3])
def test_single_preview_seed_keeps_full_orders_and_expert(seed, tmp_path):
    from deploybench.evaluation.design import design
    from deploybench.evaluation.export import write

    name = "gpt-6.3-astra"
    settings = dict(profile="preview", models={name: dict(input_tokens=2500, output_tokens=100)})
    full = design([name], settings)
    single = design([name], dict(settings, preview_seed=seed))
    assert single["seeds"] == [seed] and single["group"] != full["group"]
    assert single["jobs"] == [job for job in full["jobs"] if job["seed"] == seed]
    assert single["nominal_sessions"] == 10 and single["reference"] == "expert"
    for key in ("tasks", "rules", "agent", "cameras", "control_hz", "weight_per_task"):
        assert single[key] == full[key]
    assert single["estimated_calls"] == 1726 and single["estimated_usd"] == pytest.approx(41.424)
    rows = [
        dict(
            **job,
            run_id=str(i),
            session_units_per_min=1,
            useful=3,
            calls=[],
            telemetry={},
            evidence=str(i),
            wall_s=3,
            session_assists_per_hour=0,
            assists=0,
        )
        for i, job in enumerate(single["jobs"])
    ]
    write(single, rows, tmp_path / "export", origin="preview")
    board = json.loads((tmp_path / "export/leaderboard.json").read_text())
    assert board["rows"][0]["status"] == "preliminary"


@pytest.mark.parametrize("seed", [None, False, -1, 0.0, "0", 2, 8, 9, [0, 1]])
def test_invalid_single_preview_seed(seed):
    from deploybench.evaluation.design import design

    with pytest.raises(ValueError, match="preview_seed"):
        design(["gpt-6.3-astra"], dict(profile="preview", preview_seed=seed))


@pytest.mark.parametrize("profile", ["native", "launch", "full", "calibration"])
def test_single_preview_seed_rejects_other_profiles(profile):
    from deploybench.evaluation.design import design

    with pytest.raises(ValueError, match="preview_seed"):
        design(["gpt-6.3-astra"], dict(profile=profile, preview_seed=0))
