"""The packaged asset library is exactly what the committed generators build.

A generator edit that changes bytes without a parameter change would leave the packaged defaults (and
any cached variant) stale; this test is the alarm. Rebuild with
``python -m deploybench.tasks.common.assets.build_assets --out <dir>`` and update the matching task data and manifest when the change is deliberate.
"""

import filecmp
from pathlib import Path

import pytest

pytest.importorskip("mujoco")

from deploybench.core.assets import export_assets  # noqa: E402
from deploybench.tasks.common.assets.build_assets import build_assets  # noqa: E402

pytestmark = [pytest.mark.mujoco, pytest.mark.slow]


def _files(root: Path) -> set[str]:
    return {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}


def test_packaged_assets_are_what_the_generators_build(tmp_path):
    packaged_root = export_assets(tmp_path / "packaged")
    tmp_path = tmp_path / "rebuilt"
    build_assets(tmp_path)
    built, packaged = _files(tmp_path), _files(packaged_root)
    assert built == packaged, (sorted(built ^ packaged)[:10], "files differ between build and package")
    stale = [name for name in sorted(built) if not filecmp.cmp(tmp_path / name, packaged_root / name, shallow=False)]
    assert not stale, f"generators and packaged assets disagree (stale package?): {stale[:10]}"
