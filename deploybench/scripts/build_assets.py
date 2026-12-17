"""Reproduce the default portable asset library (requires the mujoco extra).

python -m deploybench.scripts.build_assets --out <new-or-empty-dir>
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from deploybench.models.library import parameter_key, write_manifest, write_metadata


def build_assets(root: Path) -> None:
    from deploybench.models.fixtures.peeler import build_peeler_asset
    from deploybench.models.fixtures.robot_table import build_table_asset, table_parameters
    from deploybench.models.fixtures.room_asset import build_room_asset, room_parameters
    from deploybench.models.objects.artichoke import artichoke_parameters, build_artichoke_asset, sample_shapes
    from deploybench.models.scenes.artichoke_loading import SCENE_PATH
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
    (root / "README.md").write_text(
        "# DeployBench asset library\n\n"
        "Version: deploybench.assets/1. License: MIT (procedurally generated in this repository).\n\n"
        "- `fixtures/`: standalone MJCF machines and the robot station tables.\n"
        "- `objects/`: MJCF objects, separate visual/collision OBJ meshes and PNG textures.\n"
        "  Each head's `physics.json` holds the MuJoCo sleep length pinned by the scene builder.\n"
        "- `scenes/`: JSON layout, cameras and robot rest poses.\n"
        "- `manifest.json`: SHA-256 of every file, including metadata and scene blueprints.\n\n"
        "Appearance (head meshes, every texture) is artistic, not measured: it is drawn by code,\n"
        "judged by eye against plant video, and contains no pixels from it.\n\n"
        "Units are metres; the artichoke body origin is the stem cut, +z toward the head.\n"
        "Each model.xml resolves its own assets with relative paths. Load it directly with\n"
        "MuJoCo (`MjModel.from_xml_path`). These files define\n"
        "models; they do not implement the task's process or judging.\n\n"
        "Robot models remain external: MuJoCo Menagerie at the commit pinned in\n"
        "`deploybench.sim.interface.MENAGERIE_COMMIT`, with its per-model licenses.\n\n"
        "Reproduce into a separate directory:\n\n"
        "```sh\npython -m deploybench.scripts.build_assets --out <new-or-empty-dir>\n```\n"
    )
    # every other task's models: TaskSpec.asset_builder ("module:callable(root)")
    from deploybench.registry import _resolve, registered_tasks, spec

    for task_id in registered_tasks():
        if spec(task_id).asset_builder:
            _resolve(spec(task_id).asset_builder)(root)
    manifest = write_manifest(root)
    print(f"Built the asset library: {len(manifest['files'])} files in {root}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("--out must be a new or empty directory; existing assets are never overwritten")
    args.out.mkdir(parents=True, exist_ok=True)
    build_assets(args.out)


if __name__ == "__main__":
    main()
