"""Stage 1 of a new task: scaffold a task package that mirrors the shared structure.

    python -m deploybench.scripts.new_task PalletLoading --source "Operators stack boxes on pallets (dataset X)"
    python -m deploybench.scripts.new_task PalletLoading --source "..." --repo /tmp/copy-of-the-repo   # elsewhere
    python -m deploybench.scripts.new_task PalletLoading --source "..." --dry-run                      # list only
    python -m deploybench.scripts.new_task --record-fingerprint PalletLoading-v0                       # after review

It writes, under the repository root (``--repo``, default: the checkout this package is imported from):

- ``deploybench/tasks/<snake>/``: ``config``, ``params`` (evidence card), ``protocol``, ``metrics`` (+ ``aggregate_sessions``),
  ``process`` (pool, supply, judging), ``scene``, ``env``, ``envspec`` (observation, action, reward), ``session``,
  ``expert`` (stub), ``controllers``, ``view`` (viewer hook), ``assets`` (asset builder);
- ``deploybench/models/{scenes,fixtures,objects}/``: the blueprint loader, the work cell, a bench fixture and an item
  object generator, plus the packaged assets and the scene blueprint under ``models/assets`` (manifest updated);
- ``docs/tasks/<kebab>.md`` and ``tests/{unit,integration}/test_<snake>_*.py``;
- ``spec.py`` in the task package: the registration (``task_spec(...)``, status ``in-development``), discovered by
  ``deploybench.tasks``; no shared file is edited.

The scaffold is a small working placeholder task (blocks carried from a source spot to a target zone); it passes its own
tests on the shared pieces (``_control_utils``, ``_card``, ``_metrics_common``, ``_pool``, ``_runner``, ``_envspec``,
``workcell_common``). Replace every ``TODO``; ``docs/guide/development.md#add-a-task`` lists the steps. It never overwrites a file.
The fingerprint is recorded by the separate ``--record-fingerprint`` command, once the definition is reviewed.
Needs the ``mujoco`` extra (the item generator derives MuJoCo's sleep length).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

TEMPLATES = Path(__file__).resolve().parent / "new_task_templates"
NAME_RE = re.compile(r"^[A-Z][a-z0-9]*(?:[A-Z][a-z0-9]*)*$")

# template -> destination relative to the repository root ({snake}, {kebab} filled in)
FILES = {
    "init.py.tmpl": "deploybench/tasks/{snake}/__init__.py",
    "spec.py.tmpl": "deploybench/tasks/{snake}/spec.py",
    "config.py.tmpl": "deploybench/tasks/{snake}/config.py",
    "params.py.tmpl": "deploybench/tasks/{snake}/params.py",
    "protocol.py.tmpl": "deploybench/tasks/{snake}/protocol.py",
    "metrics.py.tmpl": "deploybench/tasks/{snake}/metrics.py",
    "process.py.tmpl": "deploybench/tasks/{snake}/process.py",
    "scene.py.tmpl": "deploybench/tasks/{snake}/scene.py",
    "env.py.tmpl": "deploybench/tasks/{snake}/env.py",
    "envspec.py.tmpl": "deploybench/tasks/{snake}/envspec.py",
    "session.py.tmpl": "deploybench/tasks/{snake}/session.py",
    "expert.py.tmpl": "deploybench/tasks/{snake}/expert.py",
    "controllers.py.tmpl": "deploybench/tasks/{snake}/controllers.py",
    "view.py.tmpl": "deploybench/tasks/{snake}/view.py",
    "assets.py.tmpl": "deploybench/tasks/{snake}/assets.py",
    "blueprint.py.tmpl": "deploybench/models/scenes/{snake}.py",
    "workcell.py.tmpl": "deploybench/models/scenes/{snake}_workcell.py",
    "fixture.py.tmpl": "deploybench/models/fixtures/{snake}_fixture.py",
    "item.py.tmpl": "deploybench/models/objects/{snake}_item.py",
    "page.md.tmpl": "docs/tasks/{kebab}.md",
    "test_definition.py.tmpl": "tests/unit/test_{snake}_definition.py",
    "test_process.py.tmpl": "tests/unit/test_{snake}_process.py",
    "test_env.py.tmpl": "tests/integration/test_{snake}_env.py",
}

# geometry of the placeholder cell (metres, station frame); the bench sits where the box-packing bench does
LAYOUT = {
    "table_h": 0.9, "table_w": 0.92, "table_d": 0.36, "table_t": 0.04, "table_front": 0.3,
    "bench_front": 0.33, "bench_depth": 0.7, "bench_width": 1.3, "bench_t": 0.04,
    "source_x": 0.55, "source_y": 0.20, "target_x": 0.55, "target_y": -0.20,
}  # fmt: skip


def snake(name: str) -> str:
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name).lower()


def kebab(name: str) -> str:
    return snake(name).replace("_", "-")


def tokens(name: str, source: str) -> dict[str, str]:
    clean = " ".join(source.split()).replace("\\", "/").replace('"', "'").replace("`", "'")
    return {
        "@@NAME@@": name,
        "@@ID@@": f"{name}-v0",
        "@@SNAKE@@": snake(name),
        "@@CFG@@": f"{name}Config",
        "@@ENV@@": f"{name}Env",
        "@@PROCESS@@": f"{name}Process",
        "@@SOURCE@@": clean,
        "@@DESCRIPTION@@": clean[:300],
    }


def render(text: str, subs: dict[str, str]) -> str:
    for key, value in subs.items():
        text = text.replace(key, value)
    return text


def repo_root(arg: Path | None) -> Path:
    if arg is not None:
        return arg.resolve()
    import deploybench

    return Path(deploybench.__file__).resolve().parents[1]


def blueprint(root: Path, name: str) -> dict:
    """The scene blueprint: layout above, the box-packing cameras and rest poses (known to be collision-free here)."""
    reference = json.loads((root / "deploybench/models/assets/scenes/box_packing/v0/scene.json").read_text())
    cameras = {k: v for k, v in reference["cameras"].items() if k in ("ego", "top", "overview")}
    snake_ = snake(name)
    return {
        "schema": "deploybench.scene/1",
        "task_id": f"{name}-v0",
        "units": "m",
        "frame": "world origin at the robot station (top surface of the table); +x toward the bench; +z up; floor at "
        "z = -table_h; the bench top is flush with the station top (z = 0); a robot card's root at station + "
        "Embodiment.mount",
        "fixtures": {"bench": f"fixtures/{snake_}_bench/v0", "station": "fixtures/robot_table/v0"},
        "objects": {"item": f"objects/{snake_}_item/v0"},
        "layout": LAYOUT,
        "cameras": cameras,
        "robot_rest_poses": reference["robot_rest_poses"],
    }


_ASSET_SCRIPT = """
import json, sys
from pathlib import Path
from deploybench.models.library import ASSET_ROOT, write_manifest, write_metadata
spec = json.loads(sys.argv[1])
snake = spec["snake"]
fix = __import__(f"deploybench.models.fixtures.{snake}_fixture", fromlist=["x"])
obj = __import__(f"deploybench.models.objects.{snake}_item", fromlist=["x"])
lay, it = spec["layout"], spec["item"]
zones = spec["zones"]
for rel, parameters, build in (
    (f"fixtures/{snake}_bench/v0",
     fix.fixture_parameters(lay["bench_front"], lay["bench_depth"], lay["bench_width"], lay["bench_t"], zones),
     fix.build_fixture_asset),
    (f"objects/{snake}_item/v0",
     obj.item_parameters(it["width"], it["length"], it["height"], it["mass"], it["friction"]),
     obj.build_item_asset),
):
    directory = ASSET_ROOT / rel
    directory.mkdir(parents=True, exist_ok=True)
    build(parameters, directory)
    write_metadata(directory, parameters)
write_manifest(ASSET_ROOT)
"""


def run_in(root: Path, code: str, *args: str) -> subprocess.CompletedProcess:
    env = {"PYTHONPATH": str(root), "MUJOCO_GL": "egl"}
    import os

    return subprocess.run(
        [sys.executable, "-c", code, *args],
        cwd=root,
        env={**os.environ, **env},
        capture_output=True,
        text=True,
        check=False,
    )


def scaffold(root: Path, name: str, source: str, *, dry_run: bool = False) -> list[Path]:
    """Write the task; returns the files written (or that would be)."""
    if not NAME_RE.match(name):
        raise SystemExit(f"{name!r} must be CamelCase letters and digits, e.g. PalletLoading")
    subs = tokens(name, source)
    sn, kb = snake(name), kebab(name)
    targets = {tmpl: root / rel.format(snake=sn, kebab=kb) for tmpl, rel in FILES.items()}
    targets["scene.json"] = root / f"deploybench/models/assets/scenes/{sn}/v0/scene.json"
    for path in targets.values():
        if path.exists():
            raise SystemExit(f"{path} exists: the scaffold never overwrites a file")
    for init in (root / "deploybench/tasks").glob("*/__init__.py"):
        if f'TASK_ID = "{name}-v0"' in init.read_text():
            raise SystemExit(f"{name}-v0 is already registered ({init.parent.name})")
    if dry_run:
        return sorted(targets.values())
    for tmpl, path in targets.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        if tmpl == "scene.json":
            path.write_text(json.dumps(blueprint(root, name), indent=2) + "\n")
        else:
            path.write_text(render((TEMPLATES / tmpl).read_text(), subs))
    # packaged assets: the bench and the item (the blueprint validator needs their directories), then the manifest
    lay = LAYOUT
    zones = {
        "source": [lay["source_x"], lay["source_y"], 0.07, 0.07],
        "target": [lay["target_x"], lay["target_y"], 0.10, 0.10],
    }
    spec = {
        "snake": sn,
        "layout": lay,
        "zones": zones,
        "item": {"width": 0.04, "length": 0.06, "height": 0.03, "mass": 0.05, "friction": 0.5},
    }
    done = run_in(root, _ASSET_SCRIPT, json.dumps(spec))
    if done.returncode:
        raise SystemExit("building the assets failed (needs the mujoco extra):\n" + done.stderr[-1500:])
    doc = targets["page.md.tmpl"]
    shown = run_in(
        root,
        "import sys; from deploybench.tasks._envspec import main; raise SystemExit(main([sys.argv[1]]))",
        f"{name}-v0",
    )
    if shown.returncode == 0:
        doc.write_text(doc.read_text().replace("PLACEHOLDER_ENVSPEC", shown.stdout.strip()))
    tidy(root, list(targets.values()))
    return sorted(targets.values())


def tidy(root: Path, paths: list[Path]) -> None:
    """Format and sort the imports of the generated Python with ruff, when it is installed (best effort)."""
    py = [str(x) for x in paths if x.suffix == ".py"]
    for command in (["check", "--fix", "--select", "I,F,E,W,UP,B", "--ignore", "E501", "-q"], ["format", "-q"]):
        subprocess.run([sys.executable, "-m", "ruff", *command, *py], cwd=root, capture_output=True, check=False)


def record_fingerprint(root: Path, task_id: str) -> str:
    """Write the task's current fingerprint into ``tasks/fingerprints.json`` (unreleased versions only)."""
    code = (
        "import json, sys; from pathlib import Path; from deploybench.fingerprint import fingerprint; "
        "p = Path('deploybench/tasks/fingerprints.json'); rec = json.loads(p.read_text()); tid = sys.argv[1]; "
        "assert tid not in rec, f'{tid} already has a recorded fingerprint: a released version never changes'; "
        "rec[tid] = fingerprint(tid); p.write_text(json.dumps(dict(sorted(rec.items())), indent=2) + '\\n'); print(rec[tid])"
    )
    done = run_in(root, code, task_id)
    if done.returncode:
        raise SystemExit(done.stderr[-1500:])
    return done.stdout.strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", nargs="?", help="CamelCase task name, e.g. PalletLoading (the id is <Name>-v0)")
    parser.add_argument("--source", help="one line: the real operation and where it comes from")
    parser.add_argument("--repo", type=Path, help="repository root to write into (default: this checkout)")
    parser.add_argument("--dry-run", action="store_true", help="list the files and write nothing")
    parser.add_argument("--record-fingerprint", metavar="TASK_ID", help="record the fingerprint of a reviewed task")
    args = parser.parse_args(argv)
    root = repo_root(args.repo)
    if args.record_fingerprint:
        print(f"{args.record_fingerprint}: {record_fingerprint(root, args.record_fingerprint)}")
        return 0
    if not args.name or not args.source:
        parser.error("name and --source are required")
    written = scaffold(root, args.name, args.source, dry_run=args.dry_run)
    for path in written:
        print(("would write " if args.dry_run else "wrote ") + str(path.relative_to(root)))
    if args.dry_run:
        return 0
    task_id = f"{args.name}-v0"
    print(
        f"""
Next:
  1. python -m pytest tests -k {snake(args.name)}                   # the scaffold's own tests pass as generated
  2. replace every TODO (docs/guide/development.md#add-a-task), then: python -m deploybench.tasks.{snake(args.name)}.params --check
  3. python -m deploybench.scripts.watch --task {task_id}
  4. python -m deploybench.scripts.new_task --record-fingerprint {task_id}   # once the definition is reviewed
  5. python -m deploybench.scripts.build_assets --out <new dir>  # must equal deploybench/models/assets
  6. Document the checks and limitations in docs/tasks/{kebab(args.name)}.md"""
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
