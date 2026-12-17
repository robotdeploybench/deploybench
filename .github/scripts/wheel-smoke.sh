#!/usr/bin/env bash
# Run from repository root. Use neither the editable package nor its working directory.
set -euo pipefail
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
uv build --out-dir "$tmp/dist"
uv venv "$tmp/env"
uv pip install --python "$tmp/env/bin/python" "$tmp"/dist/*.whl
cd "$tmp"
export PATH="$tmp/env/bin:$PATH"
unset PYTHONPATH
python - <<'PY'
from importlib import metadata, util
from importlib.resources import files
import deploybench

dist = metadata.distribution("deploybench")
assert dist.version == deploybench.__version__
assert not any(" @ " in requirement for requirement in dist.requires)
assert util.find_spec("mujoco") is None
assert len(deploybench.registered_tasks()) == 5
for asset in ("SpaceGrotesk.ttf", "OFL.txt"):
    assert files("deploybench").joinpath("fonts", asset).is_file(), asset
PY
deploybench assets --check
for task in $(deploybench list); do
    deploybench check "$task"
    deploybench fingerprint "$task"
done

# The source distribution must include the test fixtures and omit local research data.
python - <<'PY'
import tarfile
from pathlib import Path

with tarfile.open(next(Path("dist").glob("*.tar.gz"))) as archive:
    paths = {name.split("/", 1)[-1] for name in archive.getnames()}
    assert {"docs/experiment.md", "docs/guide/setup.md", "docs/validation/robots.md",
            "docs/performance/README.md", "docs/tasks/box-folding.md"} <= paths
    assert "docs/evidence/artichoke-loading/mujoco-5/events.jsonl" in paths
    assert {"configs/benchmark.yaml", "examples/development.yaml", "docs/guide/policies/README.md",
            "docs/guide/development.md", "docs/img/cover.webp", "docs/site/main.js"} <= paths
    assert {f"docs/img/expert/{task}.gif" for task in (
        "artichoke-loading", "box-packing", "screw-sorting", "camshaft-tending", "box-folding"
    )} <= paths
    assert "PLAN.md" not in paths
    assert {"CITATION.cff", "CHANGELOG.md", "docs/source_manifest.yaml"} <= paths
    assert not any(p.startswith(("runs/", "datasets/", "paper/", "cad_references/", "tools/trailer/", ".local-notes/", ".env")) for p in paths)
PY
