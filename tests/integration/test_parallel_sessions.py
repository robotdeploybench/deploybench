"""Exercise the spawn path, the normal session writer and the verifier together."""

import pytest

from deploybench.cli import main, verify_run
from deploybench.core.results import read_run
from deploybench.tasks.common.runner import WALL_CLOCK_FIELDS

pytest.importorskip("mujoco")
pytest.importorskip("mink")
pytestmark = [pytest.mark.mujoco, pytest.mark.slow]


def test_parallel_seed_runs_match_serial(tmp_path, capsys):
    args = ["run", "BoxFolding-v0", "--development", "--seconds", "0.5", "--seeds", "3", "1"]
    for workers in ("1", "2"):
        assert main([*args, "--workers", workers, "--out", str(tmp_path / workers)]) == 0
        output = capsys.readouterr().out
        assert output.index("seed00003") < output.index("seed00001")

    for seed in (1, 3):
        results = []
        for workers in ("1", "2"):
            path = tmp_path / workers / f"seed{seed:05d}"
            assert verify_run(path)[0]
            manifest, events, summary = read_run(path)
            assert manifest["protocol"]["seed"] == seed
            for field in WALL_CLOCK_FIELDS:
                events[-1].pop(field, None)
            results.append((events, summary["metrics"]))
        assert results[0] == results[1]
