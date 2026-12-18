"""Offline HTML reports and replay assets."""

import shutil
from pathlib import Path


def copy_assets(destination: Path) -> None:
    """Copy the same packaged resources in a checkout and an installed wheel."""
    source = Path(__file__).parent / "assets"
    shutil.copytree(source / "logos", destination / "logos", dirs_exist_ok=True)
    shutil.copyfile(source / "overview.css", destination / "overview.css")
