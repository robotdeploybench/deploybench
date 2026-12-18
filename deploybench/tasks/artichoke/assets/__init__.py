"""Build the ArtichokeLoading-v0 library."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from deploybench.core.assets import parameter_key, write_metadata


def build_assets(root: Path) -> None:
    from deploybench.tasks.artichoke.assets.artichoke import artichoke_parameters, build_artichoke_asset, sample_shapes
    from deploybench.tasks.artichoke.assets.blueprint import SCENE_PATH
    from deploybench.tasks.artichoke.assets.peeler import build_peeler_asset
    from deploybench.tasks.artichoke.assets.room import PARAMETERS as room
    from deploybench.tasks.artichoke.assets.room import build_room_asset
    from deploybench.tasks.artichoke.config import ArtichokeTaskConfig

    cfg = ArtichokeTaskConfig()
    scene = root / "scenes/artichoke_loading/v0/scene.json"
    scene.parent.mkdir(parents=True, exist_ok=True)
    if scene.resolve() != SCENE_PATH.resolve():
        scene.write_bytes(SCENE_PATH.read_bytes())
    machine = root / "fixtures/artichoke_peeler/v0"
    machine.mkdir(parents=True, exist_ok=True)
    build_peeler_asset(cfg.geom, machine)
    write_metadata(machine, asdict(cfg.geom))

    plant = root / "fixtures/room_plant/v0"
    plant.mkdir(parents=True, exist_ok=True)
    build_room_asset(room, plant)
    write_metadata(plant, room)

    ac = cfg.artichoke
    shapes = sample_shapes(
        ac.n_pool, ac.shape_seed, ac.d_mean, ac.d_sd, ac.d_min, ac.d_max, ac.h_ratio, ac.stem_len, ac.stem_ratio
    )
    objects = root / "objects/artichoke/v0"
    catalog = {"shape_seed": ac.shape_seed, "objects": []}
    for i, shape in enumerate(shapes):
        mass = ac.mass_ref_g / 1000.0 * (shape.diameter / ac.d_ref) ** 3
        parameters = artichoke_parameters(shape, mass, ac.friction)
        key = parameter_key(parameters)
        directory = objects / key
        directory.mkdir(parents=True, exist_ok=True)
        build_artichoke_asset(shape, mass, ac.friction, directory)
        write_metadata(directory, parameters)
        catalog["objects"].append({"name": f"artichoke_{i:03d}", "model": f"{key}/model.xml", **parameters})
    (objects / "catalog.json").write_text(json.dumps(catalog, indent=2) + "\n")
