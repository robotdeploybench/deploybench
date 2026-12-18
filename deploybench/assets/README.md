# DeployBench asset library

Version: deploybench.assets/1. License: MIT (procedurally generated in this repository).

- `fixtures/`: standalone MJCF machines and the robot station tables.
- `objects/`: MJCF objects, separate visual/collision OBJ meshes and PNG textures.
  Each head's `physics.json` holds the MuJoCo sleep length pinned by the scene builder.
- `scenes/`: JSON layout, cameras and robot rest poses.
- `manifest.json`: SHA-256 of every file, including metadata and scene blueprints.

Appearance (head meshes, every texture) is artistic, not measured: it is drawn by code,
judged by eye against plant video, and contains no pixels from it.

Units are metres; the artichoke body origin is the stem cut, +z toward the head.
Each model.xml resolves its own assets with relative paths. Load it directly with
MuJoCo (`MjModel.from_xml_path`). These files define
models; they do not implement the task's process or judging.

Robot models remain external: MuJoCo Menagerie at the commit pinned in
`deploybench.sim.interface.MENAGERIE_COMMIT`, with its per-model licenses.

In the Python package, each object and machine has its generator in `model.py` beside
its versioned output. Each scene has a blueprint loader, a workcell composer and a build
module. Shared robot assembly lives in `robots/`, room generators in `environments/`,
mesh helpers in `geometry/`, and surface generators and cardboard masters in `materials/`.
The v0 room exports retain their original `fixtures/` paths so released blueprints and
task fingerprints continue to resolve. Portable exports contain the generated data.

Reproduce into a separate directory:

```sh
python -m deploybench.assets.build_assets --out <new-or-empty-dir>
```
