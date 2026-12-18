# DeployBench changelog

## 0.1.0

- Scored preview runs write verified local model reports and a
  comparative leaderboard. Rebuild offline with `deploybench evaluate --report`.

- The [published YAM-5 lineup](configs/yam5.yaml) pins five local checkpoints
  alongside six API models. Use `--model` to select one. The native development
  settings remain in `configs/benchmark.yaml`.
- The five individual `*-yam.yaml` profiles are now one file.
  Use `deploybench yam check --model pi0.5` to check an Open Track policy.
  The single-order and two-model examples moved to `examples/`.
- The v0 library retains the manifest used by the published runs.
  Its original build command remains available after the task package migration.

### Simulation

- Five development workcells now support ten robot–task pairings across six
  configurations. Box Folding supports YAM on the bare bench and with the
  jig. The BoxFolding-v0 fingerprint includes the jig mount and cameras.
  ALOHA remains the default.
- Packing adds paired UR5e arms alongside YAM and FR3 Duo. Camshaft tending
  adds paired KUKA iiwa 14 arms alongside YAM and opposing Pandas.
  See the [supported robots](docs/simulation.md#tasks-and-robots).
- All five scenes have changed since the original development recordings.
  Verify current task fingerprints before comparing runs.
- Newton Steel is supported on Linux with CUDA for all five YAM work orders.
  New runs audit solved contact loads and penetration. Use fresh references
  for each solver and keep reports separate. Older Steel trajectories can
  differ after changes to friction, jaw drives and the screw integration rate.
  See the [solver comparison](docs/simulation.md#choose-a-solver).
- `deploybench demos` collects many Steel episodes together on one GPU with
  `--backend steel --worlds N|auto`. Trajectories equal the single-world solver.
  Native MuJoCo workers remain the fastest option. See [parallel collection](docs/collection.md#parallel-collection).
- `deploybench demos merge` joins datasets that different machines collected from
  adjacent seed ranges. `--renderers N` runs several render processes per GPU.
- Steel demonstrations of Box Packing, Box Folding and Camshaft Tending use their own
  expert settings. MuJoCo demonstrations and the evaluation experts are unchanged.

### Evaluation

- The [preview](docs/evaluation.md) schedules eleven systems on five YAM tasks
  with three shared seeds. It adds finite work orders, a separate calibration
  schedule, bounded technical retries and verified three-view recordings.
  Reports separate full success, retained units and normalized throughput.
- `deploybench.yam/5` clarifies the five work orders and compares physical
  parameters and mechanism state at reset.
- `deploybench.yam/6` added explicit acceptance tolerances to all five orders
  and a progress timeout for extended calibration.
- `deploybench.yam/7` standardizes language models on two previous
  text turns with three current views. Start a fresh batch for this protocol.
- `deploybench.yam/8` uses the median expert time per task across seeds 0, 1
  and 3. The preview stops after 3× without progress or 10× in total.
- `deploybench.yam/9` requires centred, stem-down funnel contact at exit for
  Artichoke Loading and records secondary Box Folding milestones for all
  systems. Earlier loading scores use a different instruction and judge.
- [GitHub Actions](.github/workflows/ci.yml) checks the expert and idle controls
  on preview and calibration seeds. It also exercises all registered interfaces
  offline and verifies short recordings, replays and exports.
- Dry runs now read [one configuration](configs/benchmark.yaml) for the full
  cohort and filtered selections. Development workloads require explicit
  profile selection. Missing default settings stop the command.
- The [policy interface](docs/api.md) supports local and remote
  controllers, synchronized camera observations and action chunks.
- [Batch runs](docs/evaluation.md#native-sweeps) record settings and support verified
  resume. [Result checks](docs/evaluation.md#run-files) reconstruct metrics
  from events. Scripted checks do not establish learned-policy performance.
