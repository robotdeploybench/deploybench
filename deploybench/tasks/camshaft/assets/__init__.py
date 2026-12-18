"""Write the camshaft task's models into an asset library root (called by ``tasks.common.assets.build_assets``).

The robot station table is the same asset as the artichoke task's (same layout numbers), so it is
written by the shared part of the build, not here.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path


def build_assets(root: Path) -> int:
    """Scene blueprint, conveyor, rack and the part pool under ``root``; returns the pool size."""
    from deploybench.core.assets import parameter_key, write_metadata
    from deploybench.tasks.camshaft.assets.blueprint import SCENE_PATH
    from deploybench.tasks.camshaft.assets.camshaft import build_camshaft_asset, camshaft_parameters
    from deploybench.tasks.camshaft.assets.camshaft_conveyor import build_conveyor_asset, conveyor_parameters
    from deploybench.tasks.camshaft.assets.camshaft_rack import build_rack_asset, rack_parameters
    from deploybench.tasks.camshaft.assets.plant_surround import SurroundGeom, build_surround_asset, surround_parameters
    from deploybench.tasks.camshaft.assets.workcell import mass_of, part_shapes
    from deploybench.tasks.camshaft.config import CamshaftTaskConfig

    cfg = CamshaftTaskConfig()
    scene = root / "scenes/camshaft_tending/v0/scene.json"
    scene.parent.mkdir(parents=True, exist_ok=True)
    if scene.resolve() != SCENE_PATH.resolve():
        scene.write_bytes(SCENE_PATH.read_bytes())
    for name, geom, build, parameters in (
        ("camshaft_conveyor", cfg.conveyor, build_conveyor_asset, conveyor_parameters(cfg.conveyor)),
        ("camshaft_rack", cfg.rack, build_rack_asset, rack_parameters(cfg.rack)),
    ):
        directory = root / f"fixtures/{name}/v0"
        directory.mkdir(parents=True, exist_ok=True)
        build(geom, directory)
        write_metadata(directory, parameters)
    surround = root / "fixtures/camshaft_surround/v0"
    surround.mkdir(parents=True, exist_ok=True)
    build_surround_asset(SurroundGeom(), surround)
    write_metadata(surround, surround_parameters(SurroundGeom()))
    objects = root / "objects/camshaft/v0"
    catalog = {"shape_seed": cfg.part.shape_seed, "objects": []}
    shapes = part_shapes(cfg)
    for i, shape in enumerate(shapes):
        mass = mass_of(cfg, shape)
        parameters = camshaft_parameters(shape, mass, cfg.part.friction)
        key = parameter_key(parameters)
        directory = objects / key
        if not directory.exists():  # parts of one type share their model files
            directory.mkdir(parents=True)
            build_camshaft_asset(shape, mass, cfg.part.friction, directory)
            write_metadata(directory, parameters)
        catalog["objects"].append(
            {"name": f"camshaft_{i:03d}", "model": f"{key}/model.xml", **parameters, "shape": asdict(shape)}
        )
    (objects / "catalog.json").write_text(json.dumps(catalog, indent=2) + "\n")
    return len(shapes)
