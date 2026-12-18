"""The packaged asset library is exactly what the committed generators build.

A generator edit that changes bytes without a parameter change would leave the packaged defaults (and
any cached variant) stale; this test is the alarm. Rebuild with
``python -m deploybench.assets.build_assets --out <dir>`` and copy the result over
``deploybench/assets`` when the change is deliberate.
"""

import filecmp
from pathlib import Path

import pytest

pytest.importorskip("mujoco")

from deploybench.assets.build_assets import build_assets  # noqa: E402
from deploybench.assets.library import export_assets  # noqa: E402

pytestmark = [pytest.mark.mujoco, pytest.mark.slow]


def _files(root: Path) -> set[str]:
    return {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}


def test_packaged_assets_are_what_the_generators_build(tmp_path):
    built_root = tmp_path / "built"
    build_assets(built_root)
    exported = export_assets(tmp_path / "packaged")
    built, packaged = _files(built_root), _files(exported)
    assert built == packaged, (sorted(built ^ packaged)[:10], "files differ between build and package")
    stale = [name for name in sorted(built) if not filecmp.cmp(built_root / name, exported / name, shallow=False)]
    assert not stale, f"generators and packaged assets disagree (stale package?): {stale[:10]}"
