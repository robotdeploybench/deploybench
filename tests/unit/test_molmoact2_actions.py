import numpy as np
import pytest

from deploybench.cli import main
from deploybench.policies import InvalidCommand
from deploybench.policies.molmoact2.controller import unpack_actions


def test_absolute_joints_and_grippers():
    chunk = np.arange(42, dtype=float).reshape(3, 14)
    chunk[:, 6::7] = [[1, 0], [1, 0], [-0.02, 1.02]]
    expected = np.stack([(chunk[0] + chunk[1]) / 2, chunk[2]])
    expected[:, 6::7] = [[-1, 1], [1, -1]]
    np.testing.assert_array_equal(unpack_actions(chunk), expected)
    assert chunk[0, 6] == 1


@pytest.mark.parametrize("chunk", [[], np.zeros((2, 7)), np.zeros((0, 14)), np.full((1, 14), np.nan)])
def test_invalid_chunk(chunk):
    with pytest.raises(InvalidCommand):
        unpack_actions(chunk)


@pytest.mark.parametrize("args", [["--horizon", "0"], ["--horizon", "21"], ["--robot", "aloha_bimanual"]])
def test_invalid_options(args):
    with pytest.raises(SystemExit, match="2"):
        main(["molmoact2", "--prompt", "Pack", "--out", "unused", *args])
