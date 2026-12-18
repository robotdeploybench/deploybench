# Contributing

Start with a [development checkout](index.md#quickstart).
Keep runs, recordings and credentials out of Git. Follow the
[review and testing guide](https://github.com/robotdeploybench/deploybench/blob/main/CONTRIBUTING.md)
before opening a pull request.

## Add a simulator

**1. Create the adapter.** To test registration first, save this as
`deploybench/sim/example_backend.py`. It reuses MuJoCo physics.

```python
from deploybench.sim.mujoco_backend import MujocoBackend


class ExampleBackend(MujocoBackend):
    name = "example"
```

**2. Register the factory.** Add this entry inside
[SOLVERS](https://github.com/robotdeploybench/deploybench/blob/main/deploybench/sim/registry.py).
The second argument names the installation extra.

```python
"example": Solver("deploybench.sim.example_backend:ExampleBackend", "mujoco"),
```

**3. Check the integration.** Start a fresh process. Look for `example` in
the physics choices, then run a one-second check.

```bash
deploybench info BoxPacking-v0
deploybench run BoxPacking-v0 --development --backend example \
  --controller hold --seconds 1 --seed 0 --out runs/check-example
deploybench verify runs/check-example
```

**4. Connect your solver.** Replace the example with an implementation of
[SimBackend](https://github.com/robotdeploybench/deploybench/blob/main/deploybench/sim/interface.py).
Accept a compiled MuJoCo model and keyword-only `take_ownership`. Copy mutable
state unless ownership transfers. The [Steel adapter](https://github.com/robotdeploybench/deploybench/blob/main/deploybench/sim/steel_backend.py)
shows how to convert a scene and synchronize state.

- Add the solver extra in `pyproject.toml`, update the registry and run `uv lock`.
- Restrict unsupported tasks using `backends=` on their specs.
- Compare deterministic resets, simulation time, contacts, poses, cameras
  and expert outcomes with MuJoCo. Verification alone checks log consistency.

## Add a task

Use [Box Packing](https://github.com/robotdeploybench/deploybench/tree/main/deploybench/tasks/box_packing)
as the template. Declare `SPEC` in `deploybench/tasks/pallet_loading/__init__.py`.
Discovery imports it automatically.

```python
from deploybench.tasks.common import task_spec

TASK_ID = "PalletLoading-v0"
SPEC = task_spec(
    __name__,
    id=TASK_ID,
    robots=("i2rt_yam_bimanual",),
    description="Place one part in each pallet pocket.",
    config="PalletLoadingConfig",
    assets=("scenes/pallet_loading/v0", "fixtures/robot_table/v0"),
    asset_builder="build_assets",
    backends=("mujoco",),
)
```

| File | Responsibility |
|---|---|
| `config.py`, `params.py` | Configuration, protocol, measurements and assumptions |
| `assets/`, `scene.py` | Build the station with `assets.build_assets(root)` and load it. Put shared components in `deploybench/assets/` |
| `dynamics.py`, `metrics.py` | Emit timestamped events and derive scores, including revoked credit |
| `env.py`, `envspec.py` | Implement the environment and declare observations, actions and rewards |
| `session.py`, `view.py`, `expert.py` | Connect the common runner, cameras and scripted controller |

Record source revisions and licenses in the [manifest](source_manifest.yaml).
Put the generated environment spec in the task package's `README.md`.
Build into a fresh directory and compare against the packaged library.

```bash
python -m deploybench.tasks.common.envspec PalletLoading-v0
python -m deploybench.assets.build_assets --out runs/rebuilt
deploybench assets --export runs/original
diff -qr runs/original runs/rebuilt
```

Install only the new subtrees in the library under `deploybench/assets/` and update
`deploybench/assets/manifest.json`. Check `deploybench assets --check`,
review `deploybench fingerprint PalletLoading-v0` and record `FINGERPRINT`.
Preserve the fingerprints of released tasks.

## Add a robot

Define [Embodiment and ArmSpec](https://github.com/robotdeploybench/deploybench/blob/main/deploybench/sim/interface.py)
with the pinned source, joint order, gripper, TCP frames and actuator targets.
For a mount trial with the same YAM hardware, create a distinct card.

```python
from dataclasses import replace
from deploybench.embodiments.catalog import I2RT_YAM_BIMANUAL

trial = replace(I2RT_YAM_BIMANUAL, id="yam_fixture_trial")
```

Register the card in [the catalog](https://github.com/robotdeploybench/deploybench/blob/main/deploybench/embodiments/catalog.py)
and list its ID in the task's `SPEC.robots`. The first mount is the task default.
Run `deploybench info BoxPacking-v0` to see compatible policies for each mount. Add `robot_rest_poses` in the blueprint and test reach, contacts,
joint limits, camera visibility and deterministic resets.

## Add a policy

Start with the [Python and HTTP examples](api.md#python-policy).
For a native preset, put loading and preprocessing in `deploybench/policies/<name>/`.
Pin weights in `configs/policies/hub.lock.json`, expose arguments in
`cli.add_policy_parsers` and list sweep overrides in `policies.registry.POLICIES`.
Set `PolicySpec.robots` to the supported robot IDs, with the sweep default first.
Provide `run_<name>(args)` in the model's `runner.py` and use `run_episodes`
to share weights across seeds. Document the license, hardware and costs. Check `deploybench eval NAME --dry-run`.

## Add a collection scenario

Declare `demos` next to `robots` in the task's `task_spec(...)`. For example,
Box Folding exposes a bare bench and a jig using one environment.

```python
from deploybench import DemoSpec

demos = (
    DemoSpec("box_folding", "Fold the box.", f"{__name__}.expert:make_expert"),
    DemoSpec(
        "box_folding_jig",
        "Fold the box using the jig.",
        f"{__name__}.expert_jig:make_expert",
        configure=f"{__name__}.config:jig_config",
    ),
)
```

If an expert supports only some mounts, set `DemoSpec.robots` to that subset.
Collection defaults to YAM when available and otherwise uses the first supported mount.
The optional configuration factory receives the task ID. The expert factory
takes no arguments and returns a controller with `reset(env, obs)` and
`act(obs)`. For indexed production, set `event` to the event whose
`result` is `loaded`. Otherwise collection uses the timeout and counts
one attempt per episode. Review custom stopping and scoring logic in
`demonstrations/rollout.py` for tasks with different success criteria.

## Test a change

From a checkout with the development and expert extras installed, run the
contract tests first. The second command uses MuJoCo and records a short
parallel demonstration without downloading policy weights.

```bash
uv run --no-sync pytest -q tests/unit/test_compatibility.py tests/unit/test_chunked_controller.py tests/unit/test_demonstrations.py
MUJOCO_GL=egl uv run --no-sync pytest -q tests/integration/test_demo_roundtrip.py::test_panda_parallel_roundtrip
```
