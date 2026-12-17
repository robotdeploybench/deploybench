"""Evidence card (parameter table) of ArtichokeLoading-v0."""

from deploybench.tasks.artichoke import params
from deploybench.tasks.artichoke.config import OFFICIAL_LEVEL, PACE_LEVELS, ArtichokeTaskConfig

LABELS = {"medido", "de fuente", "derivado", "supuesto", "decisión"}
SOURCES = {"V", "TSRP", "CASE", "FES", "PGI", "GOM", "FR3", "R85", "YAM", "-", "MEN", "TSRP photo"}


def test_card_matches_code_defaults():
    assert params.check() == 0


def test_every_row_is_labelled_and_sourced():
    for _group, name, _field, _value, _unit, src, label, _note in params.ROWS:
        assert label in LABELS, (name, label)
        for token in (t.strip() for t in src.split(",")):
            assert token in SOURCES, (name, token)
        if label in {"medido", "de fuente", "derivado"}:
            assert src != "-", f"{name}: a {label} value needs a source"


def test_card_renders_markdown():
    md = params.markdown()
    assert md.startswith("| Group | Parameter |") and len(md.splitlines()) == len(params.ROWS) + 2


def test_config_is_plain_data():
    d = ArtichokeTaskConfig().to_dict()
    assert d["geom"]["n_holes"] == 16 and d["machine"]["index_period_s"] == 2.20
    assert PACE_LEVELS == {"L1": 4.40, "L2": 2.20, "L3": 1.47} and OFFICIAL_LEVEL == "L2"  # D-040
    assert d["artichoke"]["pile_init"] == 10 and d["artichoke"]["pile_target"] == 0  # closed batch (D-039)
    assert "plant" not in d  # one machine, no plant surroundings (D-027, D-031)


def test_closed_batch_records_match_the_physical_seating_audit():
    """Check all six development logs without replaying minutes of previews in unit CI."""
    import json
    from pathlib import Path

    from deploybench.cli import verify_run
    from deploybench.core.results import read_run

    archive = Path(__file__).resolve().parents[2] / "docs/evidence/artichoke-loading"
    for seed in range(6):
        run = archive / f"mujoco-{seed}"
        verified, problems = verify_run(run, archive_fingerprints=archive.parent / "fingerprints.json")
        assert verified, problems
        manifest, events, summary = read_run(run)
        assert manifest["protocol"]["seed"] == seed
        assert summary["window_s"] == [0, 120] and summary["index_period_s"] == 2.2
        counts = summary["counts"]
        assert counts["batch"] == counts["loaded"] == counts["loaded_upright"] == 10
        assert not any(counts[k] for k in ("supplied", "dropped", "spilled", "double", "held_heads"))
        assert min(events[-1]["controller_stats"]["planned_transfers"]) > 0
        audit = json.loads((run / "stats.json").read_text())
        assert audit["steps"] == 24_000 and audit["dt"] == 0.005
        for contact in audit["contacts"]:
            other, robot = contact["pair"]
            assert robot.startswith("robot/") and robot.endswith(("_pad", "_finger"))
            assert other.startswith("art") or (
                other in ("machine/frame", "machine/plate") and contact["depth_mm"] <= 1.2
            )
        seats = audit["seats"]
        loads = [s for s in seats if s["event"] == "hole"]
        exits = [s for s in seats if s["event"] == "processed"]
        assert len(loads) == len(exits) == len({s["art"] for s in exits}) == 10
        assert all(s["tilt_deg"] <= 30 and s["inserted_pct"] > 35 for s in seats)
        for load, exit_ in zip(loads, exits, strict=True):
            assert load["art"] == exit_["art"] and load["hole"] == exit_["hole"]
        assert [(s["art"], s["t"]) for s in exits] == [(e["art"], e["t"]) for e in events if e["type"] == "processed"]
