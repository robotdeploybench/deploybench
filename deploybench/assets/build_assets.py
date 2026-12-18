"""Reproduce the default portable asset library (requires the mujoco extra).

python -m deploybench.assets.build_assets --out <new-or-empty-dir>
"""

from __future__ import annotations

import argparse
from pathlib import Path

from deploybench.assets.library import ASSET_ROOT, write_manifest
from deploybench.core.registry import _resolve, registered_tasks, spec


def build_assets(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "README.md").write_bytes((ASSET_ROOT / "README.md").read_bytes())

    for task_id in registered_tasks():
        if spec(task_id).asset_builder:
            _resolve(spec(task_id).asset_builder)(root)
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
