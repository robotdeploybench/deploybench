"""Reproduce the default portable asset library (requires the mujoco extra).

python -m deploybench.tasks.common.assets.build_assets --out <new-or-empty-dir>
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory

from deploybench.core.assets import write_manifest, write_metadata


def _build_provider(root: Path, build: Callable[[Path], object]) -> None:
    """Merge whole version directories. A builder cannot overwrite another provider."""
    with TemporaryDirectory(dir=root) as tmp:
        staging = Path(tmp)
        build(staging)
        for source in sorted(staging.glob("*/*/*")):
            logical = source.relative_to(staging)
            target = root / logical
            if target.exists():
                raise ValueError(f"duplicate asset directory {logical}")
            target.parent.mkdir(parents=True, exist_ok=True)
            source.rename(target)
        if any(p.is_file() for p in staging.rglob("*")):
            raise ValueError("expected assets in <category>/<name>/<version>/ directories")


def build_assets(root: Path) -> None:
    from deploybench.tasks.common.assets.fixtures.robot_table import build_table_asset, table_parameters

    # Reference station in metres. Other sizes are cached procedural variants.
    table = root / "fixtures/robot_table/v0"
    table.mkdir(parents=True, exist_ok=True)
    parameters = table_parameters(0.92, 0.36, 0.90, 0.04, 0.30)
    build_table_asset(parameters, table)
    write_metadata(table, parameters)
    (root / "README.md").write_bytes((Path(__file__).parent / "data/README.md").read_bytes())

    # every task's models: TaskSpec.asset_builder ("module:callable(root)")
    from deploybench.core.registry import _resolve, registered_tasks, spec

    for task_id in registered_tasks():
        if builder := spec(task_id).asset_builder:
            _build_provider(root, _resolve(builder))
    manifest = write_manifest(root)
    print(f"Built the asset library: {len(manifest['files'])} files in {root}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("--out must be a new or empty directory; existing assets are never overwritten")
    args.out.mkdir(parents=True, exist_ok=True)
    build_assets(args.out)


if __name__ == "__main__":
    main()
