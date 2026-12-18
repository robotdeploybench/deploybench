# Evaluation

Use `deploybench eval` to compare [native presets](inference.md) with each task's
own metrics. Use `deploybench evaluate` for the fixed YAM-5 work orders and a
shared expert baseline. Both commands support offline planning.

## Native sweeps

```bash
deploybench eval molmoact2 --dry-run
```

The default [configuration](https://github.com/robotdeploybench/deploybench/blob/main/configs/benchmark.yaml)
runs five tasks on seeds 0–19 for up to 180 seconds each. To shorten the run,
copy the file, edit `inference.seeds` and `inference.seconds` and pass
`--settings PATH`. Install the model before removing `--dry-run`.
Check `runs/<policy>-<timestamp>/scores.json` for verified sessions.

??? example "Run a development batch without model weights"

    In the [quickstart environment](index.md#quickstart), compare two action delays.
    Remove `--dry-run` to execute. Add `--resume` to reuse verified sessions.

    ```bash
    python -m deploybench.evaluation.experiments examples/development.yaml --out runs/batch --dry-run
    ```

## Offline validation

From the [checkout](index.md#quickstart), inspect the scored preview and
calibration plans without weights or API keys.

```bash
uv sync --locked --python 3.12 --extra evaluation --extra dev
source .venv/bin/activate
deploybench evaluate --settings configs/yam5.yaml --dry-run
deploybench evaluate --calibration --dry-run
```

The [published lineup](https://github.com/robotdeploybench/deploybench/blob/main/configs/yam5.yaml)
uses five local Open Track checkpoints, five language models and Dream-1.
The default development profile uses Praxis instead of G0.5.
Both profiles leave live access disabled until you review settings and costs.

The preview schedules 11 systems on five tasks and seeds 0, 1 and 3, plus
15 shared expert runs. Calibration uses three systems on seeds 8 and 9
and never counts toward the score. These public seeds are exploratory.

Check the adapters with synthetic replies using
`MUJOCO_GL=egl python -m deploybench.evaluation.preflight`.

## Work orders

All systems use the same bimanual YAM, solver and 20 Hz control loop.
The language agent uses 40 ticks per decision (2 simulated seconds)
and the two previous complete turns. Policies receive the instruction,
three RGB views and public robot state. The scripted expert has privileged state.

| Task | Full order |
|---|---|
| `ArtichokeLoading-v0` | Seat 10 distinct heads stem down at exit |
| `BoxFolding-v0` | Fold, extract and release one stable box using the jig |
| `BoxPacking-v0` | Retain 12 boxes in one bottom layer |
| `CamshaftTending-v0` | Seat five shafts from each rack with both journals supported |
| `ScrewSorting-v0` | Retain three screws of each length in the correct bin |

The deadline is ten times the task's median expert completion time.
The [full protocol](https://github.com/robotdeploybench/deploybench/blob/main/deploybench/evaluation/PROTOCOL.md)
specifies acceptance tolerances, stopping rules, model profiles and retries.

## Metrics

The [website](https://robotdeploybench.org/) ranks systems by **mean completion**.
Average the three seeds per task, then give each of the five tasks equal weight.
An order with three of twelve boxes retained counts as 25% complete.

- **Success** counts complete orders. **Completion** measures the fraction of valid units.
- **Productivity** is valid units per charged simulated minute. Incomplete orders
  incur the full deadline. A partial fold earns zero units. Its progress percentage is diagnostic.
- **DeployBench Score** averages the five ratios of mean policy productivity to
  mean expert productivity, multiplied by 100. A score of 100 matches the expert on average.

## Before live inference

**Live runs can spend money and send observations to providers.** Confirm
checkpoint access, provider limits and pricing. Review `excluded_models`,
`unpriced_models` and `budget_warnings` in the dry run. Keep credentials in
a private `.env`. Validate actions and cameras in calibration before scoring.

With a validated settings copy, freeze the code and solver, then run controls
and review the expert replays. Use a fresh output directory.

```bash
deploybench evaluate --settings preview.yaml --controls --out runs/preview
```

Only after approving the budget, run the same cohort with
`deploybench evaluate --settings preview.yaml --live --resume --out runs/preview`.

## Reports

Open `runs/reports/current/index.html` for the local comparison. Keep original
runs in place for replay. Export an existing cohort without making model calls.

```bash
deploybench evaluate --out runs/preview --export runs/preview-export
```

[Published results and videos](https://robotdeploybench.org/) live on the project website.

## Run files

Each native session records the task fingerprint, seed, controller and solver in
`manifest.json`. The task summarizer derives `summary.json` from chronological
`events.jsonl`. Inspect the events for revoked credit, such as a box removed
after packing. Run `deploybench verify DIRECTORY` to check agreement.
