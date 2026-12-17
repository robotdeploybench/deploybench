"""The ``new_task`` scaffold produces a task that passes its own tests, on the shared pieces.

A toy task is generated into a temporary copy of the repository (its registry, assets and manifest are the copy's,
the real ones are never touched), and the generated unit and integration tests run there in a subprocess.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("mujoco")
pytest.importorskip("mink")

from deploybench.scripts import new_task  # noqa: E402

pytestmark = [pytest.mark.mujoco, pytest.mark.slow]

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def copy(tmp_path_factory):
    root = tmp_path_factory.mktemp("repo")
    shutil.copytree(REPO / "deploybench", root / "deploybench", ignore=shutil.ignore_patterns("__pycache__"))
    (root / "tests" / "unit").mkdir(parents=True)
    (root / "tests" / "integration").mkdir(parents=True)
    (root / "docs" / "tasks").mkdir(parents=True)
    shutil.copy(REPO / "pyproject.toml", root / "pyproject.toml")
    return root


def _run(root: Path, *args: str, timeout: int = 900) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONPATH": str(root), "MUJOCO_GL": "egl"}
    return subprocess.run(
        [sys.executable, *args], cwd=root, env=env, capture_output=True, text=True, timeout=timeout, check=False
    )


def test_name_helpers():
    assert new_task.snake("PalletLoading") == "pallet_loading" and new_task.kebab("Box2Packing") == "box2-packing"
    with pytest.raises(SystemExit):
        new_task.scaffold(REPO, "pallet_loading", "x", dry_run=True)


def test_dry_run_lists_files_and_refuses_to_overwrite(copy):
    files = new_task.scaffold(copy, "ToyPlacing", "A toy", dry_run=True)
    assert any(p.name == "process.py" for p in files) and not (copy / "deploybench/tasks/toy_placing").exists()
    with pytest.raises(SystemExit):
        new_task.scaffold(copy, "ArtichokeLoading", "again", dry_run=True)  # registered, files exist


def test_scaffold_generates_a_task_whose_own_tests_pass(copy):
    done = _run(
        copy, "-m", "deploybench.scripts.new_task", "ToyPlacing", "--source", 'A toy "placing" operation (test)'
    )
    assert done.returncode == 0, done.stdout + done.stderr
    for rel in (
        "deploybench/tasks/toy_placing/process.py",
        "deploybench/models/scenes/toy_placing_workcell.py",
        "deploybench/models/assets/scenes/toy_placing/v0/scene.json",
        "docs/tasks/toy-placing.md",
        "tests/unit/test_toy_placing_process.py",
    ):
        assert (copy / rel).is_file(), rel
    assert "ToyPlacing-v0" in (copy / "deploybench/tasks/toy_placing/__init__.py").read_text()
    assert (copy / "deploybench/tasks/toy_placing/spec.py").is_file()  # the registration: discovered, no shared file
    assert "PLACEHOLDER_ENVSPEC" not in (copy / "docs/tasks/toy-placing.md").read_text()
    manifest = json.loads((copy / "deploybench/models/assets/manifest.json").read_text())["files"]
    assert "fixtures/toy_placing_bench/v0/model.xml" in manifest and "objects/toy_placing_item/v0/model.xml" in manifest

    if _run(copy, "-m", "ruff", "--version").returncode == 0:  # generated code is lint- and format-clean
        files = [str(f.relative_to(copy)) for f in copy.rglob("*toy_placing*") if f.suffix == ".py"]
        files += [str(f.relative_to(copy)) for f in (copy / "deploybench/tasks/toy_placing").glob("*.py")]
        for command in (["check"], ["format", "--check"]):
            lint = _run(copy, "-m", "ruff", *command, *sorted(set(files)))
            assert lint.returncode == 0, lint.stdout[-2000:]
    tests = _run(copy, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests", "-x")
    assert tests.returncode == 0, tests.stdout[-3000:] + tests.stderr[-1500:]
    assert "passed" in tests.stdout and "failed" not in tests.stdout


def test_the_scaffolded_task_works_through_the_registry_cli_and_assets(copy):
    fp = _run(copy, "-m", "deploybench.scripts.new_task", "--record-fingerprint", "ToyPlacing-v0")
    assert fp.returncode == 0 and "sha256:" in fp.stdout, fp.stdout + fp.stderr
    again = _run(copy, "-m", "deploybench.scripts.new_task", "--record-fingerprint", "ToyPlacing-v0")
    assert again.returncode != 0  # a recorded version never changes
    check = _run(copy, "-m", "deploybench.cli", "fingerprint", "ToyPlacing-v0")
    assert check.returncode == 0, check.stdout + check.stderr
    out = copy / "rebuilt"
    built = _run(copy, "-m", "deploybench.scripts.build_assets", "--out", str(out))
    assert built.returncode == 0, built.stderr[-1500:]
    # the new task's builder is picked up through TaskSpec.asset_builder: the library equals the packaged one
    shipped = copy / "deploybench/models/assets"
    for rel in ("fixtures/toy_placing_bench/v0/model.xml", "objects/toy_placing_item/v0/physics.json", "manifest.json"):
        assert (out / rel).read_bytes() == (shipped / rel).read_bytes(), rel
    # and the shared random controller, viewer hook and aggregation dispatch work for it
    code = (
        "import json, tempfile; from pathlib import Path; from deploybench.registry import _resolve, spec; "
        "from deploybench.tasks.toy_placing.session import run_session; from deploybench.core.results import read_run; "
        "from deploybench.metrics import aggregate_sessions; d = Path(tempfile.mkdtemp()); "
        "runs = [run_session(d / str(s), 4.0, s, controller='random') for s in (0, 1)]; "
        "agg = aggregate_sessions([read_run(r)[2] for r in runs]); "
        "print(agg['n_sessions'], _resolve(spec('ToyPlacing-v0').viewer).expert)"
    )
    done = _run(copy, "-c", code)
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.split()[0] == "2"
