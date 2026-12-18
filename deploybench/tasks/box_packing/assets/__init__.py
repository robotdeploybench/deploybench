"""Write BoxPacking-v0's models into an asset library root (called by ``tasks.common.assets.build_assets``)."""

from __future__ import annotations

from pathlib import Path

from deploybench.core.assets import write_metadata


def build_assets(root: Path) -> None:
    """BoxPacking-v0: bench, carton, product box and the scene blueprint (the robot table is shared)."""
    from deploybench.tasks.box_packing.assets.bench import bench_parameters, build_bench_asset
    from deploybench.tasks.box_packing.assets.blueprint import SCENE_PATH
    from deploybench.tasks.box_packing.assets.packing_hall import build_hall_asset, hall_parameters
    from deploybench.tasks.box_packing.assets.product_box import box_parameters, build_box_asset
    from deploybench.tasks.box_packing.assets.shipping_carton import build_carton_asset, carton_parameters
    from deploybench.tasks.box_packing.config import BoxPackingTaskConfig

    cfg = BoxPackingTaskConfig()
    lay, cc, bc = cfg.layout, cfg.carton, cfg.box
    scene = root / "scenes/box_packing/v0/scene.json"
    scene.parent.mkdir(parents=True, exist_ok=True)
    if scene.resolve() != SCENE_PATH.resolve():
        scene.write_bytes(SCENE_PATH.read_bytes())
    for rel, parameters, build in (
        (
            "fixtures/packing_bench/v0",
            bench_parameters(
                lay.bench_front, lay.bench_depth, lay.bench_width, lay.bench_t, lay.table_h, cfg.bench_zones()
            ),
            build_bench_asset,
        ),
        ("fixtures/packing_hall/v0", hall_parameters(), build_hall_asset),
        (
            "fixtures/shipping_carton/v0",
            carton_parameters(cc.inner_x, cc.inner_y, cc.wall_h, cc.wall_t, cc.floor_t, cc.flap_m),
            build_carton_asset,
        ),
        (
            "objects/product_box/v0",
            box_parameters(bc.width, bc.length, bc.thickness, bc.mass_kg, bc.friction),
            build_box_asset,
        ),
    ):
        directory = root / rel
        directory.mkdir(parents=True, exist_ok=True)
        build(parameters, directory)
        write_metadata(directory, parameters)
