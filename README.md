# [![DeployBench (Factory) — Benchmarking robotic productivity. Overhead view of simulated industrial workcells from the closing shot of the project video.](docs/img/deploybench.webp)](https://robotdeploybench.org)

<p align="center">
  <a href="https://robotdeploybench.org"><strong>robotdeploybench.org</strong></a><br>
  Results, episode videos and evaluation protocol
</p>

<p align="center">
  <a href="docs/guide/setup.md"><img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-3776AB"></a>
  <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/License-MIT-267A60"></a>
</p>

<p align="center">
  <a href="https://robotdeploybench.org">Website</a> ·
  <a href="#results">Results</a> ·
  <a href="docs/experiment.md">Experiment</a> ·
  <a href="#workcells">Tasks</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#generate-expert-demonstrations">Demonstrations</a> ·
  <a href="docs/guide/policies/README.md">Policies</a> ·
  <a href="CONTRIBUTING.md">Contributing</a>
</p>

**How much work can a robot finish within a task-specific deadline?** In DeployBench (Factory), a
dual-arm YAM robot tackles five industrial tasks in MuJoCo or Newton Steel. Each work order
allows ten times the expert's median completion time and a fixed supply of parts. A box that falls out of
the carton loses credit. A missed conveyor pocket costs time.

The [DeployBench Score](docs/experiment.md#metrics) compares valid units per
minute against a scripted expert on each task, then averages the five ratios
with equal weight. A score of 100 matches the expert on average. We report
full-order success and partial completion separately. All YAM-5 models and
the expert use the [same acceptance criteria](docs/experiment.md#shared-acceptance-rules-for-yam-5).
[Box Folding progress](docs/experiment.md#box-folding-task-progress) is a secondary diagnostic.

## Results

We evaluated eleven models on the five tasks, with three starting scenes per
task. No model finished a full order. The expert finished all of them.

| Model | Overall completion |
|---|---:|
| Gemini 4 Neon | 9.3% |
| GPT-6.3 Astra | 7.4% |
| Claude Opus 5.5 | 0.7% |
| Claude Fable 5.2, Dream-1, Grok 4.7, LingBot VLA v2, G0.5, MolmoAct2, GR00T N1.7 and π0.5 | 0% |

Overall completion averages the share of each work order completed, with equal
weight per task. LingBot VLA v2, G0.5, GR00T N1.7 and π0.5 ran as community
versions fine-tuned for YAM arms. Their results may not reflect the original models.
The three scenes are public development seeds, so treat these results as exploratory.
The [website](https://robotdeploybench.org) has results per task, costs, times, checkpoints
and a video of every episode.

## Workcells

These GIFs show sped-up excerpts from **seed 0**. Each task has a
[scripted expert](deploybench/evaluation/orders.py) that serves as a **privileged oracle**.
It can read exact 3D object coordinates, orientations and task-specific data
such as screw types or fold angles directly from the simulator. It still has to
grasp, move and release parts through the robot's controls.

Zero-shot policies receive the instruction, three RGB views (overhead and
both wrists) and non-privileged robot observations. They cannot access the
oracle or its privileged state.

<details>
<summary>Compare camera views across all five workcells</summary>

Each column shows the same instant in MuJoCo from three angles. The top row
shows the workcell for context. The other rows show the overhead and left
wrist views. Policies also receive the right wrist view.

![Workcell, overhead and left wrist views of each YAM task](docs/img/cover.webp)

</details>

| Task | Work order | Privileged expert (oracle) |
|---|---|:---:|
| [Artichoke Loading](docs/tasks/artichoke-loading.md) | Load 10 artichokes into the rotating peeler, one per pocket, touching the funnel at exit within 30 mm of centre and stem down within 30° of vertical. Release each at least 0.25 seconds before its pocket leaves the loading zone. | ![Wrist view of YAM placing an artichoke in a rotating pocket](docs/img/expert/artichoke-loading.gif) |
| [Box Packing](docs/tasks/box-packing.md) | Pack 12 boxes flat in one layer. Align their long edges with the carton and let them settle after release. | ![Both arms placing boxes side by side in a carton](docs/img/expert/box-packing.gif) |
| [Screw Sorting](docs/tasks/screw-sorting.md) | Sort 9 M3 screws by length. Place three in each bin, from 10 mm on the left to 20 mm in the middle and 40 mm on the right. | ![YAM picking a screw from the supply box and dropping it into a bin](docs/img/expert/screw-sorting.gif) |
| [Camshaft Tending](docs/tasks/camshaft-tending.md) | Load 10 camshafts, five from each rack. Seat one per moving pocket with both end journals supported. | ![YAM transferring camshafts from the racks to the moving line](docs/img/expert/camshaft-tending.gif) |
| [Box Folding](docs/tasks/box-folding.md) | Form one open box in the jig. Lock the walls, tuck the flaps, then lift the box out and release it upright on the bench. | ![YAM folding a cardboard blank in the jig and placing the box on the bench](docs/img/expert/box-folding.gif) |

The [YAM-5 experiment](docs/experiment.md#work-orders) uses the same robot
for every task. Development runs also support [other robot mounts](docs/validation/robots.md#current-mounts)
and [different workloads](docs/validation/demos.md). MuJoCo is the reference
simulator. [Newton Steel](docs/validation/robots.md#newton-steel-on-cuda)
is a supported CUDA backend for all five YAM work orders on Linux. Keep
results and expert references separate for each solver.

## Quick start

Use Linux with Python 3.12 and [uv](https://docs.astral.sh/uv/).
Run these commands from a checkout of the repository.

```bash
uv sync --locked --python 3.12 --extra mujoco --extra experiments
source .venv/bin/activate
deploybench list
deploybench info BoxPacking-v0
```

Run a short headless simulation with the scripted controller. The first run
downloads the selected robot from a pinned MuJoCo Menagerie revision.
No API key is required.

```bash
deploybench run BoxPacking-v0 --development --controller expert \
  --seed 0 --seconds 5 --out runs/packing
deploybench verify runs/packing
```

Verification checks the recorded events and summary. Use a fresh output
directory for each run. Five seconds exercises the interface without
requiring the controller to finish the order.

## Generate expert demonstrations

Record two three-second Artichoke Loading episodes and verify the local LeRobot v3 dataset.
Use a fresh output directory. For CPU rendering, see [setup](docs/guide/setup.md).

```bash
uv sync --locked --inexact --python 3.12 --extra expert
source .venv/bin/activate
export MUJOCO_GL=egl
deploybench demos collect artichoke --seconds 3 --seeds 100:102 --out runs/sample
deploybench demos verify artichoke --out runs/sample
```

The [demo generator](deploybench/scripts/demos.py) also runs as `python -m deploybench.scripts.demos`
with the same arguments.

See [Expert Dataset v1](docs/guide/expert-dataset.md) for validation, all six configurations
and full collection runs. To keep demonstrations and inference available together, include
`--extra expert` in the policy installation commands below.

## Evaluate policies across all five YAM tasks

### MolmoAct2

From the repository root, install [MolmoAct2](docs/guide/policies/molmoact2.md) and activate
the environment on a machine with a CUDA GPU.

```bash
uv sync --locked --python 3.12 --extra molmoact2
source .venv/bin/activate
```

Preview the tasks, prompts and seeds without loading the model or writing files.

```bash
deploybench eval molmoact2 --dry-run
```

The [evaluation runner](deploybench/scripts/eval.py) also runs as `python -m deploybench.scripts.eval`
with the same arguments.

Run all 100 episodes with the default settings.

```bash
deploybench eval molmoact2
```

### Multiple policies

After installing each policy's dependencies, pass their names together to run them
sequentially. This example requires the [OpenPI setup](docs/guide/policies/pi05.md#install).

```bash
deploybench eval molmoact2 pi05
```

For all five local policies, set up the separate [OpenPI](docs/guide/policies/pi05.md)
and [GR00T](docs/guide/policies/groot.md) environments first. DeployBench prepares
the [LingBot](docs/guide/policies/lingbot.md) and [Praxis](docs/guide/policies/praxis.md)
environments on first use. Praxis requires access to the gated weights and a
supported NVFP4 GPU.

```bash
uv sync --locked --python 3.12 --extra molmoact2 --extra pi05 --extra groot --extra lingbot --extra praxis
.venv/bin/deploybench eval molmoact2 pi05 groot lingbot praxis --dry-run
.venv/bin/deploybench eval molmoact2 pi05 groot lingbot praxis
```

[Checkpoint sources](deploybench/policies/checkpoints.toml) specify the default
Hub revisions and OpenPI's public Cloud Storage path. Each runner downloads
missing files on first use and reuses its cache. The dry run prints the
selected sources without contacting providers. The `inspect` entries belong
to the separate server-based `evaluate` protocol.

The optional `dream1` policy calls a remote service and may
incur charges. The separate `evaluate` preview and its API budgets do not apply to `eval`.

### Settings and results

Edit `inference` in [configs/benchmark.yaml](configs/benchmark.yaml) or pass
`--settings PATH`. Each policy runs one episode per listed seed in each environment.
Defaults are seeds 0–19 and up to 180 simulated seconds per episode, for 100 episodes
per policy. The local model loads once. Each episode starts a fresh simulation with
the environment's prompt. Set `local.device` and `local.horizon` for all local models
or override them under e.g. `policies.molmoact2`. Set `save_video` to `top` or `all`
to record each episode.

Each `runs/<policy>-<UTC timestamp>/` contains the resolved `config.json` and a
`scores.json` updated after every verified episode. Check `n_sessions` for progress.
Each task also has its own `scores.json` and one `seed-<n>/` directory per episode
with `manifest.json`, `events.jsonl`, `summary.json` and optional `video.mp4`.
Use the native metrics for each task, including fill rate for artichokes and camshafts,
fold rate for folding, packing yield and boxes per minute for packing, and placed
fraction for sorting. An undefined rate appears as `null` in the aggregate.

## Local inference on YAM

Follow the [OpenPI setup](docs/guide/policies/pi05.md#install) once to install the
separate OpenPI environment. Then run the base π0.5 checkpoint on a CUDA GPU.

```bash
uv sync --locked --python 3.12 --extra pi05
.venv/bin/deploybench pi05 --task BoxPacking-v0 --seconds 15 --save-video all \
  --prompt "Pack the boxes into the open carton." --out runs/pi05
```

The first run caches the [base weights](https://github.com/Physical-Intelligence/openpi#base-models)
and Trossen statistics under `~/.cache/openpi`. The YAM adapter uses OpenPI's
ALOHA interface. Task performance may require fine-tuning. Each episode saves
`video.mp4` and its logs in a new subdirectory. [MolmoAct2](docs/guide/policies/molmoact2.md)
uses the same recording options and the Hugging Face cache.

For [NVIDIA GR00T N1.7-3B](docs/guide/policies/groot.md#install), set up the separate
Isaac-GR00T environment once, then run the base checkpoint with three cameras.

```bash
.venv/bin/deploybench groot --seconds 15 --save-video all \
  --prompt "Pack the boxes into the open carton." --out runs/groot
```

Add `--viewer --camera-preview` on a desktop to watch the simulation and inputs.

For [LingBot-VLA v2 6B](docs/guide/policies/lingbot.md), the first run prepares the
upstream environment and downloads the RobbyAnt base weights. The native command
uses a third-party YAM mapping and statistics.

```bash
.venv/bin/deploybench lingbot --task BoxPacking-v0 --seconds 15 --save-video all \
  --prompt "Pack the green boxes into the open carton." --out runs/lingbot
```

For [Runway Praxis-1 YAM NVFP4](docs/guide/policies/praxis.md), obtain Hub access
before running inference. The first run prepares the isolated environment and
downloads the weights.

```bash
.venv/bin/deploybench praxis --task BoxPacking-v0 --seconds 15 --save-video all \
  --prompt "Pack the boxes into the open carton" --out runs/praxis
```

## Plan an evaluation

**Status · 0.1.0rc1** — All five workcells support development runs.
[YAM-5 checks](docs/experiment.md#offline-validation) run on each push to
`main`. They cover five seeds per workcell with a scripted expert and a
stationary robot, plus all eleven system interfaces with synthetic replies.
Live inference is disabled in the supplied configuration. Enable a model only after
checking its access and budget. The [published results](#results) include G0.5, which
runs through a separate worker profile, and do not include Praxis-1.

From the repository root, inspect the [configuration](configs/benchmark.yaml)
and preview the schedule without contacting providers or loading checkpoints.

```bash
deploybench evaluate --dry-run
deploybench evaluate --calibration --dry-run
```

For [local YAM Open Track inference](docs/guide/yam-open.md), use `deploybench yam download molmoact2`
and `deploybench yam check` with the evaluation and molmoact2 extras. The local
profile uses Inspect in process and needs no policy server. For π0.5, GR00T N1.7,
LingBot-VLA v2 and G0.5 use the [isolated worker profiles](docs/guide/yam-open.md#isolated-workers).
These profiles keep the default cohort unchanged.

Run the [offline adapter check](docs/guide/policies/README.md#yam-adapter-check) first.
Live calibration uses 30 unranked episodes on seeds 8 and 9. The scored
preview uses seeds 0, 1 and 3 for 165 model episodes and 15 shared expert episodes.
Check [readiness and budgets](docs/experiment.md#before-live-inference)
before sending any requests.

Every successful scored preview CLI run [builds a local report](docs/experiment.md#reports)
at `runs/reports/current/index.html` with the comparative leaderboard,
per-model charts, video links, costs and CSV and JSON exports. Run
`deploybench evaluate --report` to rebuild from registered evidence offline.

## Documentation

- [Setup and simulation](docs/guide/setup.md) covers installation, containers and batch runs.
- [Expert Dataset v1](docs/guide/expert-dataset.md) covers 30 Hz YAM demonstrations, expert validation and LeRobot v3 export.
- [Policies](docs/guide/policies/README.md) covers controller interfaces, Inspect Robots, Dream-1, [MolmoAct2](docs/guide/policies/molmoact2.md), [OpenPI π0.5](docs/guide/policies/pi05.md), [GR00T](docs/guide/policies/groot.md), [LingBot](docs/guide/policies/lingbot.md) and [Praxis-1](docs/guide/policies/praxis.md).
- [Development](docs/guide/development.md) covers task creation, results and verification.
- [Website](https://robotdeploybench.org) shows the results, task videos and [evaluation protocol](https://robotdeploybench.org/protocol.html). Its source is in [docs](docs/index.html). Videos are distributed separately.
- [Robot checks](docs/validation/robots.md) and [performance measurements](docs/performance/README.md) document limitations and reproducibility.

## Citation and license

Cite the [software version](CITATION.cff) and report the commit, task fingerprint,
controller, solver, seeds and clock used for each result.
See the [changelog](CHANGELOG.md) for version-specific changes.

The code is [MIT licensed](LICENSE). The [source manifest](docs/source_manifest.yaml)
lists third-party assets and dependencies. Robot models retain their upstream licenses.
Plant footage is excluded.
