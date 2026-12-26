"""The log waiter sees existing output, partial writes and complete lines."""

import runpy
import subprocess
import sys
import time
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "tools/validation/wait_for_log.py"


def run(path, *args, timeout=2):
    return subprocess.run(
        [sys.executable, SCRIPT, path, "--timeout", str(timeout), *args],
        capture_output=True,
        timeout=10,
    ).returncode


def test_marker_across_read_boundary(tmp_path):
    path = tmp_path / "check.log"
    path.write_bytes(b"x" * 65535 + b"DONE")
    assert run(path, "--contains", "DONE") == 0


def test_count_only_complete_lines(tmp_path):
    path = tmp_path / "sweep.jsonl"
    path.write_bytes(b"{}\n{")
    assert run(path, "--lines", "1") == 0
    assert run(path, "--lines", "2", timeout=0.05) == 124


@pytest.mark.parametrize("args", [("--lines", "0"), ("--contains", ""), ("--contains", "x", "--lines", "1")])
def test_invalid_target(tmp_path, args):
    assert run(tmp_path / "missing", *args) == 2


def test_creation_and_partial_writes(tmp_path, monkeypatch):
    path = tmp_path / "queued.log"
    writes = iter([b"start\nDO", b"NE\n"])

    def append(_delay):
        with path.open("ab") as log:
            log.write(next(writes))

    wait = runpy.run_path(str(SCRIPT))["wait"]
    monkeypatch.setattr(time, "sleep", append)
    assert wait(path, marker=b"DONE", lines=None, timeout=2)
