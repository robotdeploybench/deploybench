"""The packaged asset library is exactly what the committed generators build.

A generator edit that changes bytes without a parameter change would leave the packaged defaults (and
any cached variant) stale; this test is the alarm. Rebuild with
``python -m deploybench.scripts.build_assets --out <dir>`` and copy the result over
``deploybench/models/assets`` when the change is deliberate.
"""

import filecmp
from pathlib import Path

import pytest

pytest.importorskip("mujoco")

from deploybench.models.library import ASSET_ROOT  # noqa: E402
from deploybench.scripts.build_assets import build_assets  # noqa: E402

pytestmark = [pytest.mark.mujoco, pytest.mark.slow]


def _files(root: Path) -> set[str]:
    return {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}


def test_packaged_assets_are_what_the_generators_build(tmp_path):
    build_assets(tmp_path)
    built, packaged = _files(tmp_path), _files(ASSET_ROOT)
    assert built == packaged, (sorted(built ^ packaged)[:10], "files differ between build and package")
    stale = [name for name in sorted(built) if not filecmp.cmp(tmp_path / name, ASSET_ROOT / name, shallow=False)]
    assert not stale, f"generators and packaged assets disagree (stale package?): {stale[:10]}"
