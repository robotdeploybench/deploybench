# DeployBench changelog

## 0.1.0rc1 (unreleased)

- Scored preview CLI runs automatically publish verified model reports and a
  comparative leaderboard. Rebuild offline with `deploybench evaluate --report`.

### Simulation

- Five development workcells now support ten robot–task pairings across six
  configurations. Box Folding supports YAM on the bare bench and with the
  jig. The jig mount and camera update the unreleased BoxFolding-v0 fingerprint.
  ALOHA remains the default.
- Packing adds paired UR5e arms alongside YAM and FR3 Duo. Camshaft tending
  adds paired KUKA iiwa 14 arms alongside YAM and opposing Pandas.
  See the [mount and solver checks](docs/validation/robots.md).
- All five scenes have changed since the [development archive](docs/validation/demos.md).
  Verify current task fingerprints before comparing runs.
- Newton Steel is supported on Linux with CUDA for all five YAM work orders.
  New runs audit solved contact loads and penetration. Use fresh references
  for each solver and keep reports separate. Older Steel trajectories can
  differ after changes to friction, jaw drives and the screw integration rate.
  See the [validation results and limits](docs/validation/robots.md#steel-development-results).
- `deploybench demos` collects many Steel episodes together on one GPU with
  `--backend steel --worlds N|auto`. Trajectories equal the single-world solver.
  Native MuJoCo workers remain the fastest option. See the [measurements](docs/performance/steel-worlds.md).
- `deploybench demos merge` joins datasets that different machines collected from
  adjacent seed ranges. `--renderers N` runs several render processes per GPU.
- Steel demonstrations of Box Packing, Box Folding and Camshaft Tending use their own
  expert settings. MuJoCo demonstrations and the evaluation experts are unchanged.

### Evaluation

- The [preview](docs/experiment.md) schedules eleven systems on five YAM tasks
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
- The [policy interface](docs/guide/policies/README.md) supports local and remote
  controllers, synchronized camera observations and action chunks.
- [Batch runs](docs/guide/setup.md) record settings and support verified
  resume. [Result checks](docs/guide/development.md) reconstruct metrics
  from events. Scripted checks do not establish learned-policy performance.
