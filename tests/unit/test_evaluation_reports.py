"""Postprocessing is offline, independent of provider credentials and model family."""

import csv
import json
from types import SimpleNamespace

import pytest

from deploybench.cli import main
from deploybench.evaluation import batch, report
from deploybench.evaluation.design import design, preview_rules
from deploybench.evaluation.experiments import load
from deploybench.policies.yam_local import LOCAL
from deploybench.policies.yam_snapshots import SNAPSHOTS
from deploybench.reporting.overview import BRANDS, CHECKPOINTS, PARAMETERS, SIZE_NOTES, overview


@pytest.fixture
def cohorts(tmp_path, monkeypatch):
    """Mock the physics receipts only. Use real CLI, score, exporters and publication."""
    records = {}

    def create(label, name, seed=None, *, rate=1, unknown=False):
        root = tmp_path / label
        root.mkdir()
        settings = dict(profile="preview")
        if seed is not None:
            settings["preview_seed"] = seed
        plan = design([name], settings)
        plan["ready_models"] = [name]
        (root / "design.json").write_text(json.dumps(plan))
        (root / "controls.json").write_text("{}")
        rows = []
        for i, job in enumerate(plan["jobs"]):
            expert = job["model"] == "expert"
            target = plan["tasks"][job["task"]]["target"]
            folder = root / job["model"] / job["task"] / f"seed_{job['seed']:03d}"
            (folder / "attempt-0000").mkdir(parents=True)
            (folder / "attempt-0000/video.mp4").write_bytes(b"fixture")
            (folder / "result.json").write_text('{"attempt":"attempt-0000"}')
            order = {"fold_milestones": [], "task_progress": 100}
            rows.append(
                dict(
                    **job,
                    run_id=f"{label}-{i}",
                    evidence=f"receipt-{label}-{i}",
                    telemetry=dict(order=order),
                    calls=[] if expert else [dict(usd=None if unknown else 0.01, reserved_usd=0.1)],
                    success=True,
                    completion_rate=100,
                    useful=target,
                    target=target,
                    session_units_per_min=1 if expert else rate,
                    wall_s=1,
                    assists=0,
                    session_assists_per_hour=0,
                    actual_s=1,
                    charged_s=1,
                    stop_reason="complete",
                    scene_hash="scene",
                )
            )
        records[root] = rows
        return root

    monkeypatch.setattr(report, "controls", lambda *a, **k: {})
    monkeypatch.setattr(report, "scan", lambda plan, root: (SimpleNamespace(overrun=False), [], records[root]))
    return create, records


def test_live_publishes_and_offline_merges_without_charging(tmp_path, monkeypatch, cohorts):
    create, records = cohorts
    name = "gpt-6.3-astra"
    roots = [create(f"part{s}", name, s, rate=0.3) for s in (0, 1, 3)]
    other = create("local", "molmoact2", unknown=True)
    monkeypatch.chdir(tmp_path)
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps(dict(profile="preview", preview_seed=0, models={name: {}})))
    calls = []
    monkeypatch.setattr(batch, "run", lambda plan, path, **kwargs: calls.append(path))
    assert main(["evaluate", "--live", "--out", str(roots[0]), "--settings", str(settings)]) == 0
    current = tmp_path / "runs/reports/current"
    assert load(current / "leaderboard.json")["rows"][0]["rank"] is None
    assert main(["evaluate", "--report", str(roots[1]), str(other), str(roots[2])]) == 0
    assert main(["evaluate", "--report"]) == 0
    assert calls == [roots[0]]
    top, second = load(current / "leaderboard.json")["rows"]
    assert top["model"] == "molmoact2" and top["rank"] == 1 and top["usd"] is None
    assert top["budget_debit_usd"] == pytest.approx(1.5)
    assert second["score"] == pytest.approx(30) and second["rank"] == 2 and second["episodes"] == 15
    assert second["usd"] == pytest.approx(0.15)
    assert len(list(csv.DictReader((current / name / "per_seed.csv").read_text().splitlines()))) == 15
    result = load(current / name / "results.json")
    for row in result["episodes"] + result["expert"]:
        video = current / name / row["video"]
        assert video.is_file() and not video.parent.readlink().is_absolute()
    assert "Mean progress 100.00%" in (current / name / "index.html").read_text()
    page = (current / "index.html").read_text()
    assert 'href="overview.css"' in page
    assert (current / "overview.css").stat().st_size > 0
    assert (
        page.index("Overall completion")
        < page.index("Performance by task")
        < page.index("Time relative to expert")
        < page.index("<details><summary>Times by task</summary>")
        < page.index("<b>What is the expert?</b>")
        < page.index('id="metric"')
    )
    assert page.index('datetime="2026-12-11"') < page.index('datetime="2026-05-05"')
    assert page.count('class="yam-share"') == page.count('class="yam-time"') == 10
    assert "0.02×<small>1 s" in page
    assert page.count("<b>0.02×</b>") == 2 and page.count("<b>1.00×</b>") == 1
    assert "No model finished" not in page and "ended early" not in page
    assert "<details><summary>Additional charts" in page
    assert page.count('<div class="yam-well"><b>100%</b>') == 2
    assert page.count('class="yam-share" style="--level:100.000%"') == 10
    assert "API cost (USD)" in page and "<td>Local inference</td>" in page
    assert "<td>0.15</td>" in page
    assert (current / "molmoact2" / "index.html").read_text().count("Local inference") == 16
    assert "yam-zoom" not in page
    assert all(f"<em>{tick}%</em>" in page for tick in (0, 25, 50, 75, 100))
    assert "<h1>Model results</h1>" in page
    assert "YAM-5" not in page and "· PREVIEW" not in page
    assert "<option>Mean order completion</option>" in page
    assert '<div class="plot" aria-label="BoxPacking · completion" hidden>' in page
    assert page.count('class="column"') == 22
    for logo in ("openai.png", "ai2.png"):
        assert page.count(f'<img src="logos/{logo}"') == 12
        assert (current / "logos" / logo).is_file()
    assert "Mean wall time per episode" in page
    assert second["total_wall_s"] == 15 and second["mean_sim_s"] == 1
    assert all(t["total_wall_s"] == 3 for t in result["tasks"])
    assert "--accent:#08685e" in page and "--ink-bar:#000000" in page and "--brand:#f0529c" in page
    assert "Time limit 463 s" in page and "Time limit 326 s" in page
    assert page.count("<video ") == 2
    assert "Fold progress" in page and "0–100%" in page
    assert "gpt-6.3-astra 512" in page
    trials = json.loads(page.split('id="trials">')[1].split("</script>")[0])
    csv_rows = list(csv.DictReader((current / "episodes.csv").read_text().splitlines()))
    assert len(trials) == len(csv_rows) == 30
    assert {t["horizon_s"] for t in trials} == {957.5, 463, 691.5, 1011, 325.5}
    assert len({(r["model"], r["task"], r["seed"]) for r in trials}) == 30
    for trial, row in zip(trials, csv_rows, strict=True):
        assert trial["run_id"] == row["run_id"]
        for key in ("video", "expert_video"):
            assert trial[key] == row[key]
            assert (current / row[key]).is_file()
    assert len(load(current / "sources.json")) == 4
    assert len(list(current.glob("cohorts/*/costs.json"))) == 4
    previous = current.resolve()
    records[other][0]["evidence"] = "changed"
    with pytest.raises(ValueError, match="published evidence"):
        report.publish([], current.parent)
    assert previous == current.resolve()


def test_overview_shows_average_seconds_and_explains_early_endings():
    medians = preview_rules()["expert_median_s"]
    multiples = {"pi0.5": 3, "gpt-6.3-astra": 8}
    table = [dict(model=m, status="complete", cr=0) for m in multiples]
    tasks = [dict(model=m, task=t, cr=0, mean_sim_s=x * medians[t]) for m, x in multiples.items() for t in medians]
    episodes = [dict(model=m, task=t, success=False, stop_reason="no_progress") for m in multiples for t in medians]
    page = overview(table, tasks, episodes)
    assert "No model finished a full order." in page and "ended early" not in page
    # Time never ranks the models: the order is the one of the first chart.
    assert page.index("<b>1.00×</b>") < page.index("<b>8.00×</b>") < page.index("<b>3.00×</b>")
    table[0]["cr"] = 5
    best = overview(table, tasks, episodes)
    assert best.index("<b>1.00×</b>") < best.index("<b>3.00×</b>") < best.index("<b>8.00×</b>")
    assert best.index("<strong>π0.5</strong>") < best.index("<strong>GPT-6.3 Astra</strong>")
    assert page.count("3.00×<small>") == page.count("8.00×<small>") == 5
    episodes[0]["stop_reason"] = "irreversible"
    page = overview(table, tasks, episodes)
    assert "<b>1.00×</b> <em>69 s</em>" in page and "<b>3.00×</b> <em>207 s</em>" in page
    assert page.index("No model finished") < page.index("Time relative to expert") < page.index("some episodes ended")
    assert (
        page.index("Times by task") < page.index("1 of 10 episodes ended early")
        and page.count("<small>1 ended early</small>") == 1
    )
    episodes[-1]["success"] = True
    assert "No model finished" not in overview(table, tasks, episodes)


def test_overview_puts_completion_next_to_api_cost():
    medians = preview_rules()["expert_median_s"]
    completion = {"gpt-6.3-astra": 7.407, "gemini-4-neon": 9.259, "dream-1": 0, "grok-4.7": 0, "pi0.5": 0}
    table = [dict(model=m, status="complete", cr=cr) for m, cr in completion.items()]
    tasks = [dict(model=m, task=t, cr=0, mean_sim_s=1) for m in completion for t in medians]
    costs = {"gpt-6.3-astra": (30, 3600), "grok-4.7": (20, 3600), "dream-1": (1, 1800), "gemini-4-neon": (40, 3600)}
    page = overview(table, tasks, [], costs=costs)
    assert "<b>US$30</b></span>" in page and "<b>US$2</b></span>" in page
    assert '<b class="yam-done">7.4%<small> completed' in page and page.count('class="yam-done"') == 4
    assert "Models that ran on a local GPU have no API price" in page
    assert "Each model worked for 30 to 60 minutes in total" in page
    assert page.index("Performance by task") < page.index("API cost per hour") < page.index("Time relative to expert")
    assert "API cost per hour" not in overview(table, tasks, [])
    page = overview(table, tasks, [], costs=costs, replays='<section id="replay"></section>')
    assert page.index("Performance by task") < page.index('id="replay"') < page.index("API cost per hour")
    assert page.count("<div") == page.count("</div>")
    assert page.index("For π0.5 we used community versions") < page.index("Time relative to expert")
    assert page.index("Performance by task") < page.index("Model size") < page.index("Checkpoints used")
    assert (
        'huggingface.co/RoboColosseum/yam-pi0.5"><code>yam-pi0.5</code>' in page
        and "<code>gpt-6.3-astra</code>" in page
    )
    ranked = [page.index(f"<b>US${n}</b></span>") for n in (2, 20, 30, 40)]
    assert ranked == sorted(ranked)


def test_model_sizes_never_guess_undisclosed_figures():
    medians = preview_rules()["expert_median_s"]
    models = ["gpt-6.3-astra", "grok-4.7", "g0.5", "lingbot-vla-v2-6b"]
    table = [dict(model=m, status="complete", cr=0) for m in models]
    tasks = [dict(model=m, task=t, cr=0, mean_sim_s=1) for m in models for t in medians]
    sizes = overview(table, tasks, []).split("<h3>Model size</h3>")[1]
    order = ['class="yam-guess">Likely trillions<', "<b>2.1T</b>", "<b>6.4B</b>", "<b>2.9B</b>"]
    assert [sizes.count(x) for x in order] == [1] * 4
    assert sorted(order, key=sizes.index) == order
    assert "stated by Elon Musk" in sizes and "GPT-3, 175B" in sizes and "Our guess." not in sizes
    assert set(BRANDS) == set(PARAMETERS) | set(SIZE_NOTES)


def test_listed_checkpoints_match_the_pinned_weights():
    pinned = {m: SNAPSHOTS[key]["checkpoint"] for m, (key, *_) in LOCAL.items()}
    pinned["molmoact2"] = SNAPSHOTS["molmoact2"]["checkpoint"]
    assert pinned == {m: name for m, (name, source) in CHECKPOINTS.items() if "API" not in source}


def test_conflicts_never_replace_prior_results(tmp_path, cohorts):
    create, records = cohorts
    root = create("first", "dream-1", 0)
    dest = tmp_path / "reports"
    page = report.publish([root], dest)
    original = page.resolve()
    second = create("other", "molmoact2", 0)
    records[second][0]["scene_hash"] = "other"
    with pytest.raises(ValueError, match="mismatched experts"):
        report.publish([second], dest)
    assert page.resolve() == original
    with pytest.raises(ValueError, match="conflicting episodes"):
        report._merge(
            {("dream-1", "BoxPacking-v0", 0): dict(evidence="a")},
            dict(model="dream-1", task="BoxPacking-v0", seed=0, evidence="b"),
        )
    plan = load(second / "design.json")
    plan["rules"]["stall_s"] = 999
    (second / "design.json").write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="incompatible evaluation"):
        report.publish([second], dest)
    assert page.resolve() == original


def test_reports_require_verified_preview(tmp_path, cohorts):
    create, _ = cohorts
    root = create("example", "dream-1", 0)
    (root / "controls.json").write_text('{"tampered":true}')
    with pytest.raises(ValueError, match="changed controls"):
        report.publish([root], tmp_path / "reports")
    assert not (tmp_path / "reports/current").exists()
    with pytest.raises(SystemExit):
        main(["evaluate", "--report", str(root), "--live"])
    with pytest.raises(SystemExit):
        main(["evaluate", "--report", "--calibration"])


def test_claude_and_local_policies_share_the_scored_preview(tmp_path, cohorts):
    create, _ = cohorts
    names = {"claude-fable-5.2", "claude-opus-5.5", "praxis-1-yam-nvfp4", "lingbot-vla-v2-6b"}
    roots = [create(name, name) for name in sorted(names)]
    destination = tmp_path / "reports"
    report.publish(roots, destination)
    rows = load(destination / "current/leaderboard.json")["rows"]
    assert {row["model"] for row in rows} == names
    assert all(row["episodes"] == 15 and row["score"] == 100 for row in rows)


def test_reports_keep_steel_and_mujoco_separate(tmp_path, cohorts):
    create, _ = cohorts
    steel = create("steel", "dream-1", seed=0)
    plan = design(["dream-1"], dict(profile="preview", backend="steel", preview_seed=0))
    plan["ready_models"] = ["dream-1"]
    (steel / "design.json").write_text(json.dumps(plan))
    dest = tmp_path / "reports"
    report.publish([steel], dest)
    other = create("mujoco", "dream-1", seed=1)
    with pytest.raises(ValueError, match="different simulation backends"):
        report.publish([other], dest)


def test_ablation_cannot_enter_preview(tmp_path, cohorts):
    create, _ = cohorts
    root = create("ablation", "pi0.5", 0)
    path = root / "design.json"
    plan = load(path)
    plan["ablation"] = {"policy_hz": 30, "speed_rad_s": 4}
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="ablations"):
        report.publish([root], tmp_path / "reports")
    assert not (tmp_path / "reports/current").exists()


def test_recording_export_stays_local_and_preserves_existing_videos(tmp_path, monkeypatch, cohorts):
    from deploybench.reporting.overview import export_recordings

    create, _ = cohorts
    root = create("local", "molmoact2")
    monkeypatch.chdir(tmp_path)
    report_dir = report.publish([root], tmp_path / "runs/reports").parent
    page = export_recordings(report_dir)
    assert page.resolve() == tmp_path / "runs/recordings/overview.html"
    assert not (tmp_path / "docs").exists()
    videos = list(page.parent.glob("replays/*/*.mp4"))
    assert len(videos) == 30
    html = page.read_text()
    assert all(video.relative_to(page.parent).as_posix() in html for video in videos)
    assert export_recordings(report_dir) == page
    videos[0].write_bytes(b"another run")
    with pytest.raises(FileExistsError, match="different recording"):
        export_recordings(report_dir)
    assert videos[0].read_bytes() == b"another run"
