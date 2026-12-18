"""Write BoxFolding-v0's models into an asset library root (called by ``tasks.common.assets.build_assets`` through ``TaskSpec.asset_builder``).

The robot station table is the same asset for every task (same layout numbers), so it is written by the shared part of
the build, not here. The folding box model is the box generator's (``assets/folding_box.py``) with its default
parameters.
"""

from __future__ import annotations

from pathlib import Path


def build_assets(root: Path) -> None:
    """Scene blueprint, bench, jig with feeder (the tool-assisted setup) and blank model under ``root``."""
    from deploybench.core.assets import write_metadata
    from deploybench.tasks.box_folding.assets.blueprint import SCENE_PATH
    from deploybench.tasks.box_folding.assets.box_folding_fixture import build_fixture_asset, fixture_parameters
    from deploybench.tasks.box_folding.assets.box_folding_jig import build_jig_asset
    from deploybench.tasks.box_folding.assets.box_folding_workshop import build_workshop_asset, workshop_parameters
    from deploybench.tasks.box_folding.assets.folding_box import box_parameters, build_box_asset
    from deploybench.tasks.box_folding.config import BoxFoldingConfig

    cfg = BoxFoldingConfig()
    lay = cfg.layout
    scene = root / "scenes/box_folding/v0/scene.json"
    scene.parent.mkdir(parents=True, exist_ok=True)
    if scene.resolve() != SCENE_PATH.resolve():
        scene.write_bytes(SCENE_PATH.read_bytes())
    for rel, parameters, build in (
        (
            "fixtures/box_folding_bench/v0",
            fixture_parameters(lay.bench_length, lay.bench_width, lay.bench_t, lay.table_h),
            build_fixture_asset,
        ),
        (
            "fixtures/box_folding_workshop/v0",
            workshop_parameters(floor_z=cfg.floor_z),
            build_workshop_asset,
        ),
        ("fixtures/box_folding_jig/v0", cfg.jig_parameters(), build_jig_asset),
        ("objects/folding_box/v0", box_parameters(cfg.box), build_box_asset),
    ):
        directory = root / rel
        directory.mkdir(parents=True, exist_ok=True)
        build(parameters, directory)
        write_metadata(directory, parameters)
