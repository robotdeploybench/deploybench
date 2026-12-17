"""Batch validation runs before building a simulator or starting workers."""

import pytest

from deploybench.cli import main


@pytest.mark.parametrize(
    "flags",
    [
        "--seeds 1 1",
        "--seeds 0 -1",
        "--seeds 0 --seed 0",
        "--seeds 1 --workers 0",
        "--workers 2",
        "--seeds 0 1 --viewer",
    ],
)
def test_invalid_batch(tmp_path, flags):
    dest = tmp_path / "new"
    with pytest.raises(SystemExit) as exc:
        main(["run", "BoxPacking-v0", "--development", "--out", str(dest), *flags.split()])
    assert exc.value.code == 2
    assert not dest.exists()


def test_batch_refuses_existing_output_before_starting(tmp_path):
    dest = tmp_path / "seed00001"
    dest.mkdir()
    with pytest.raises(SystemExit, match="already exists"):
        main(["run", "BoxPacking-v0", "--development", "--out", str(tmp_path), "--seeds", "0", "1"])
    assert list(tmp_path.iterdir()) == [dest]
