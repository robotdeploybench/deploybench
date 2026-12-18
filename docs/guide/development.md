# Develop tasks and inspect results

[Add a task](#add-a-task) · [Run format](#results-format-deploybenchrun1) · [Analysis](#inspect-sessions-and-compare-predictions)

## Add a task

Use the [development environment](setup.md) and an existing workcell such as
[Box Packing](../tasks/box-packing.md) as a reference.

### 0. Source intake

Record the operation, license, pinned source revision and judging rule.
Label each dimension as measured, standardized or assumed. Keep footage,
datasets and derived pixels out of Git. Avoid identifying people and sites in
the reconstruction. For a public LeRobot v3 dataset, install the `datasets` extra
and inspect the metadata with `python -m deploybench.analysis.intake_dataset OWNER/DATASET --list`.
The tool records the revision in `datasets/`. Optional `--sheets --episodes 0,1`
uses FFmpeg to create contact sheets outside the repository.

### 1. Implement the workcell

Create a package under `deploybench/tasks/` and add a task page and tests.
Keep the task in development during validation.

| Component | Implementation |
|---|---|
| Registration | Declare `SPEC` in `deploybench/tasks/<name>/__init__.py`. [Discovery](../../deploybench/tasks/common/__init__.py) uses package conventions. |
| Definition | Keep `config.py`, evidence in `params.py`, frozen seeds and durations in `config.PROTOCOL`, and the RL contract in `envspec.py` importable without a simulator. |
| Geometry | Generate fixtures, objects and the scene blueprint from source. Reuse [workcell components](../../deploybench/models/scenes/workcell_common.py). Visual changes must preserve physics. |
| Judging | Implement task rules in `dynamics.py` using [shared processes](../../deploybench/tasks/common/process.py). Derive summaries and aggregation from events in `metrics.py`. Keep training reward independent of scoring. |
| Control | Subclass [TaskEnv](../../deploybench/tasks/common/env.py) and implement `_obs()` in `env.py`. Use the [shared session runner](../../deploybench/tasks/common/runner.py) and test each compatible robot. |
| Expert | A scripted expert may inspect privileged state but must act through the action space. Disclose tuning seeds and report independent checks separately. |

Shared modules live in `deploybench.tasks.common`. Use `control` for pose math,
`controllers` for the built-in policies, `runner` for sessions and `demos` for
recording and replay. Both `ViewSpec` and `EnvSpec` live in `common.envspec`.
Use the English evidence labels `measured`, `sourced`, `derived`, `assumed` and
`decision` directly in `params.py`.

Choose a base class from `deploybench.tasks.common.process`. Use `TaskProcess` for a
custom mechanism, `PoolProcess` for reusable objects, or `BatchProcess` for orders
that need a final check after the last action. Implement `_before_step()` for drives
and `_after_step()` for solved contacts. Batch tasks implement `_checks()` instead.

Imports from older task packages now use `<task>.dynamics` for the concrete process,
`<task>.config.PROTOCOL` for evaluation settings and `<task>.SPEC` for registration.
Frozen evidence rows may still name the original `protocol.py`.

### 2. Verify the task

Regenerate the task page's environment block and compare rebuilt assets with
the packaged library. Use a new build path. Review fingerprint changes for
unreleased tasks. Store the reviewed digest as `FINGERPRINT` next to `TASK_ID` in the task package. Published definitions require a new version.

```bash
python -m deploybench.tasks.pallet_loading.params --check
python -m deploybench.tasks.common.envspec PalletLoading-v0
python -m deploybench.models.build_assets --out runs/assets-check
diff -qr deploybench/models/assets runs/assets-check
python -m deploybench.sim.watch --task PalletLoading-v0
deploybench fingerprint PalletLoading-v0
```

Exercise hold, random and expert actions. Verify repeated seeds, checksums,
contacts, negative controls and visual independence. For shared code changes,
compare action and event traces before and after, excluding wall-clock fields.
Follow the [contribution checks](../../CONTRIBUTING.md) and update the task list.

### Gymnasium

```python
from deploybench.gym import make

env = make("BoxPacking-v0", observation="proprio", episode_s="protocol", allow_development=True)
try:
    observation, info = env.reset(seed=0)
    observation, reward, terminated, truncated, info = env.step(env.action_space.sample())
finally:
    env.close()
```

`proprio` excludes privileged object state. Closed batches can terminate early.
Set `episode_s` to seconds or `"protocol"` to truncate at a time limit.
The default `None` leaves truncation disabled.

## Results format (`deploybench.run/1`)

Each native run writes `manifest.json`, chronological `events.jsonl` and
`summary.json`. Optional video is stored in `video.mp4`. The manifest includes
the run ID, task fingerprint, controller and weights identity, resolved
configuration, seed, budget, timing, robot, backend, software and hardware.
The task summarizer recomputes counts, clocks and rates from the event log.

| Native task | Useful units | Assistance proxy |
|---|---|---|
| [Artichoke Loading](../tasks/artichoke-loading.md) | Loaded heads at sector exit | Spilled + dropped |
| [Box Packing](../tasks/box-packing.md) | Packed minus unpacked boxes | Rework + spilled + dropped |
| [Box Folding](../tasks/box-folding.md) | Folds still credited | Timeout + strayed + dropped |
| [Camshaft Tending](../tasks/camshaft-tending.md) | Loaded slats after warm-up | Spilled + dropped + misseated |
| [Screw Sorting](../tasks/screw-sorting.md) | Correctly sorted screws retained at the endpoint | Dropped + wrong |

Assists are counted events. Human labor time is unknown. Inspect the event
sequence for revoked credit. For example, a `removed` event can cancel a
previous `sorted` judgment. The `session_end` event records simulation and
wall times separately. See the [archive](../validation/demos.md) for raw examples.

Run `deploybench verify RUN_DIRECTORY` to check identity, installed fingerprints
and recomputed summaries. This cannot authenticate an archive or replay
physics. Reserve `--archive-fingerprints FILE` for historical verification.
`deploybench aggregate` uses installed fingerprints and rejects duplicate IDs
and incompatible configurations. Audit the original schedule separately.

## Inspect sessions and compare predictions

Use the [batch example](setup.md#schedule-development-and-evaluation-sessions)
to generate a report. Pass the original design with `--design` and a new output
path. The reporter checks receipts, hashes and summaries without simulation.

- `sessions.csv` and optional Parquet contain one row per scheduled session.
  `report.json` adds condition means, bootstrap settings and paired differences.
  `throughput.svg` and `throughput.tex` summarize verified production.
- `task_units_per_min` uses each task's scoring window. A missing window gives
  a null rate. `session_units_per_min` divides 60 times useful units by
  `operational_s = sim_s + charged_s`, including warm-up and idle time.
  Keep [timing modes](policies/README.md#clocks-and-action-delivery) separate.
  The [YAM preview](../experiment.md) defines its own charged-time rule.
- Missing sessions, duplicate IDs and corrupt receipts block export. An indexed
  worker failure produces a row, suppresses affected estimates and returns exit
  code 1. Retain verified zeros and timeouts.
- Use `--pair REFERENCE CANDIDATE` for matched conditions. Differences are
  candidate minus reference. Percentile intervals resample whole paired seeds.
  One seed gives no interval. Predeclare contrasts and multiplicity handling.

For throughput forecasts, the [research API](../../deploybench/analysis/forecast.py)
requires an audited attempt ledger and disjoint calibration and held-out seeds.
Freeze the fitted model before evaluation. The [synthetic tests](../../tests/unit/test_forecast.py)
show the input schema and accounting checks.
