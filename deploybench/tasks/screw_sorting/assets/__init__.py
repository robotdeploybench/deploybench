"""Reproduce the screw-sorting part of the asset library (called by ``build_assets``; needs Pillow).

python -m deploybench.tasks.common.assets.build_assets --out <new-or-empty-dir>
"""

from __future__ import annotations

import json
from pathlib import Path


def build_assets(root: Path) -> None:
    from deploybench.core.assets import parameter_key, write_metadata
    from deploybench.tasks.screw_sorting.assets.blueprint import SCENE_PATH
    from deploybench.tasks.screw_sorting.assets.carton import build_carton_asset, carton_parameters
    from deploybench.tasks.screw_sorting.assets.room import PARAMETERS as room
    from deploybench.tasks.screw_sorting.assets.room import build_room_asset
    from deploybench.tasks.screw_sorting.assets.screws import build_screw_asset, screw_parameters
    from deploybench.tasks.screw_sorting.assets.sorting_bin import bin_parameters, build_bin_asset
    from deploybench.tasks.screw_sorting.assets.workbench import bench_parameters, build_bench_asset
    from deploybench.tasks.screw_sorting.config import ScrewSortingConfig

    cfg = ScrewSortingConfig()
    scene = root / "scenes/screw_sorting/v0/scene.json"
    scene.parent.mkdir(parents=True, exist_ok=True)
    if scene.resolve() != SCENE_PATH.resolve():
        scene.write_bytes(SCENE_PATH.read_bytes())
    for relative, parameters, build in (
        ("fixtures/sorting_bin/v0", bin_parameters(cfg.bin), lambda d: build_bin_asset(cfg.bin, d)),
        ("fixtures/carton/v0", carton_parameters(cfg.box), lambda d: build_carton_asset(cfg.box, d)),
        ("fixtures/workbench/v0", bench_parameters(cfg.bench), lambda d: build_bench_asset(cfg.bench, d)),
        (
            "fixtures/room_workshop/v0",
            room,
            lambda d: build_room_asset(room, d),
        ),
    ):  # fmt: skip
        directory = root / relative
        directory.mkdir(parents=True, exist_ok=True)
        build(directory)
        write_metadata(directory, parameters)
    objects = root / "objects/screws/v0"
    catalog = {"objects": []}
    for t in cfg.screws.types:
        parameters = screw_parameters(t, cfg.screws.friction)
        key = parameter_key(parameters)
        directory = objects / key
        directory.mkdir(parents=True, exist_ok=True)
        build_screw_asset(t, cfg.screws.friction, directory)
        write_metadata(directory, parameters)
        catalog["objects"].append({"name": t.name, "kind": t.kind, "model": f"{key}/model.xml", "mass_kg": t.mass})
    (objects / "catalog.json").write_text(json.dumps(catalog, indent=2) + "\n")
