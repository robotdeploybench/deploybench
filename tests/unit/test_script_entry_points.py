"""The module entry points must use the installed CLI's arguments and exit codes."""

import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    ("command", "args", "status"),
    [
        ("demos", ["collect", "artichoke", "--help"], 0),
        ("demos", ["verify", "artichoke", "--seeds", "0:1"], 2),
        ("eval", ["molmoact2", "pi05", "--dry-run"], 0),
        ("eval", ["unknown"], 2),
    ],
)
def test_script_matches_cli(command, args, status):
    if "--dry-run" in args:
        pytest.importorskip("yaml")

    def run(module, *arguments):
        result = subprocess.run([sys.executable, "-m", module, *arguments], capture_output=True, text=True)
        assert result.returncode == status, result.stderr
        return result.stdout, result.stderr

    assert run(f"deploybench.scripts.{command}", *args) == run("deploybench.cli", command, *args)
