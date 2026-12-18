"""Offline HTML reports and public site rendering."""

import shutil
from pathlib import Path


def copy_assets(destination: Path) -> None:
    """Use the bundled site assets in wheels and docs/site in a source checkout."""
    source = Path(__file__).parent / "assets"
    if not source.is_dir():
        source = Path(__file__).resolve().parents[2] / "docs" / "site"
    if source.resolve() == destination.resolve():
        return
    shutil.copytree(source / "logos", destination / "logos", dirs_exist_ok=True)
    shutil.copyfile(source / "overview.css", destination / "overview.css")
