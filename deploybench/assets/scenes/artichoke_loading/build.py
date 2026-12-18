"""Build the artichoke workcell and shared station table."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from deploybench.assets.library import parameter_key, write_metadata


def build_assets(root: Path) -> None:
    from deploybench.assets.environments.room_asset import build_room_asset, room_parameters
    from deploybench.assets.fixtures.artichoke_peeler.model import build_peeler_asset
    from deploybench.assets.fixtures.robot_table.model import build_table_asset, table_parameters
    from deploybench.assets.objects.artichoke.model import artichoke_parameters, build_artichoke_asset, sample_shapes
    from deploybench.assets.scenes.artichoke_loading.blueprint import SCENE_PATH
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
    build_room_asset(room_parameters("plant"), plant)
    write_metadata(plant, room_parameters("plant"))

    # One robot station for every robot card: the task layout's table.
    lay = cfg.layout
    table = root / "fixtures/robot_table/v0"
    table.mkdir(parents=True, exist_ok=True)
    parameters = table_parameters(lay.table_w, lay.table_d, lay.table_h, lay.table_t, lay.table_front)
    build_table_asset(parameters, table)
    write_metadata(table, parameters)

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
