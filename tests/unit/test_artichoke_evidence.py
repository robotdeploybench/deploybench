"""Evidence card (parameter table) of ArtichokeLoading-v0."""

from deploybench.tasks.artichoke import params
from deploybench.tasks.artichoke.config import OFFICIAL_LEVEL, PACE_LEVELS, ArtichokeTaskConfig

LABELS = {"measured", "sourced", "derived", "assumed", "decision"}
SOURCES = {"V", "TSRP", "CASE", "FES", "PGI", "GOM", "FR3", "R85", "YAM", "-", "MEN", "TSRP photo"}


def test_card_matches_code_defaults():
    assert params.check() == 0


def test_every_row_is_labelled_and_sourced():
    for _group, name, _field, _value, _unit, src, label, _note in params.ROWS:
        assert label in LABELS, (name, label)
        for token in (t.strip() for t in src.split(",")):
            assert token in SOURCES, (name, token)
        if label in {"measured", "sourced", "derived"}:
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
