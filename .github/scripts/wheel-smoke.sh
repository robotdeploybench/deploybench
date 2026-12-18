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
from pathlib import Path

import deploybench
from deploybench.demonstrations import SCENARIOS
from deploybench.policies import CHECKPOINTS, POLICIES, load_policy
from deploybench.runtimes.channel import worker_script
from deploybench.reporting import copy_assets
from deploybench.assets.library import check_assets, export_assets
from deploybench.core.fingerprint import fingerprint, recorded_fingerprints

dist = metadata.distribution("deploybench")
assert dist.version == deploybench.__version__
assert not any(" @ " in requirement for requirement in dist.requires)
assert util.find_spec("mujoco") is None
assert len(deploybench.registered_tasks()) == 5
assert "box_folding_jig" in SCENARIOS
assert POLICIES.keys() <= CHECKPOINTS.keys()
assert type(load_policy("deploybench.policies:Stay").client).__name__ == "Stay"
for worker in ("pi05", "lingbot", "groot", "open_track"):
    assert worker_script(worker).is_file()
for asset in ("SpaceGrotesk.ttf", "OFL.txt"):
    assert files("deploybench").joinpath("fonts", asset).is_file(), asset

assert check_assets(export_assets(Path("library"))) == []
for task, expected in recorded_fingerprints().items():
    assert fingerprint(task) == expected
copy_assets(Path("report"))
assert Path("report/overview.css").is_file()
assert Path("report/logos/openai.png").is_file()
PY
deploybench assets --check
# The v0 export still documents this command.
python -m deploybench.assets.build_assets --help >/dev/null
for task in $(deploybench list); do
    deploybench check "$task"
    deploybench fingerprint "$task"
done

# Ship community guides without generated reports, logs or recordings.
python - <<'PY'
import tarfile
from pathlib import Path

with tarfile.open(next(Path("dist").glob("*.tar.gz"))) as archive:
    paths = {name.split("/", 1)[-1] for name in archive.getnames()}
    assert {"mkdocs.yml", "docs/collection.md", "tools/performance/reproduce.py",
            "tools/validation/yam_control.py", "tools/collection/collect_parallel.sh"} <= paths
    assert {"docs/overrides/main.html", "docs/overrides/partials/nav.html",
            "docs/stylesheets/docs.css", "docs/javascripts/search.js"} <= paths
    assert {"docs/evaluation.md", "docs/simulation.md", "docs/api.md",
            "deploybench/evaluation/PROTOCOL.md", "deploybench/tasks/box_folding/README.md"} <= paths
    assert {"configs/policies/hub.lock.json", "configs/policies/g05.yaml"} <= paths
    assert {"configs/benchmark.yaml", "configs/yam5.yaml", "examples/development.yaml", "docs/inference.md",
            "docs/contributing.md", "docs/assets/cover.webp", "docs/index.md"} <= paths
    assert not any(p.startswith(("docs/media/", "docs/evidence/")) for p in paths)
    assert not any(p.endswith((".gif", ".mp4", ".webm", ".log", ".jsonl", ".csv")) for p in paths if p.startswith("docs/"))
    assert "PLAN.md" not in paths
    assert {"CITATION.cff", "CHANGELOG.md", "docs/source_manifest.yaml"} <= paths
    assert not any(p.startswith(("runs/", "datasets/", "paper/", "cad_references/", "tools/trailer/", ".local-notes/", ".env")) for p in paths)
PY
