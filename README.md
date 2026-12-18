# [![DeployBench (Factory) — Benchmarking robotic productivity. Overhead view of simulated industrial workcells from the closing shot of the project video.](docs/assets/deploybench.webp)](https://robotdeploybench.org)

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <a href="https://robotdeploybench.github.io/deploybench/simulation/"><img src="https://img.shields.io/badge/Sim-MuJoCo_%26_Steel-4c8bf5.svg" alt="Simulators: MuJoCo and Newton Steel"></a>
  <a href="https://robotdeploybench.github.io/deploybench/"><img src="https://img.shields.io/badge/Docs-GitHub_Pages-AF0000.svg" alt="DeployBench documentation on GitHub Pages"></a>
  <a href="https://huggingface.co/collections/murobotics/deploybench-expert-dataset-v1-6b22dada06fe4207fd9f5344"><img src="https://img.shields.io/badge/%F0%9F%A4%97-Datasets-FFD21E.svg" alt="Expert datasets on Hugging Face"></a>
</p>

**How much work can a robot finish within a task-specific deadline?** In DeployBench (Factory), a
dual-arm YAM robot tackles five industrial tasks in MuJoCo or Newton Steel. Each work order
allows ten times the expert's median completion time and a fixed supply of parts. A box that falls out of
the carton loses credit. A missed conveyor pocket costs time.

The [published comparison](https://robotdeploybench.org) ranks models by
**completion**, the average share of each order they finish. The
[DeployBench Score](docs/evaluation.md#metrics) measures productivity
relative to the scripted expert. A score of 100 matches the expert on average.

<h2 align="center"><a href="https://robotdeploybench.org/">Leaderboard</a></h2>

[![DeployBench — Benchmarking robotic productivity. Overall order completion across 11 models and five factory tasks.](docs/assets/deploybench-overall.png)](https://robotdeploybench.org/)

Across **165 attempts**, none of the 11 models finished a full order. Three models
earned partial credit in box packing or screw sorting. Each task contributes
equally to the overall average.

| Model | Overall completion | Box packing | Screw sorting |
|---|---:|---:|---:|
| Gemini 4 Neon | **9.3%** | 38.9% | 7.4% |
| GPT-6.3 Astra | **7.4%** | 33.3% | 3.7% |
| Opus 5.5 | **0.7%** | 0% | 3.7% |
| Remaining 8 models | **0%** | 0% | 0% |

[Explore all five tasks, timing and costs on the interactive leaderboard](https://robotdeploybench.org/).

## Factory tasks

These animations show the scripted expert in simulation. Each task links to its
setup and scoring rules for the [YAM-5 work orders](deploybench/evaluation/PROTOCOL.md#work-orders).

| Scripted expert | Task | Work order |
|:---:|---|---|
| ![Arms feeding a rotary peeler](docs/assets/expert/artichoke-loading.webp) | [Artichoke loading](deploybench/tasks/artichoke/README.md) | Seat 10 artichokes stem down in the rotating peeler. |
| ![Arms packing retail boxes](docs/assets/expert/box-packing.webp) | [Box packing](deploybench/tasks/box_packing/README.md) | Pack 12 boxes in a single stable layer inside the carton. |
| ![Arms sorting loose screws](docs/assets/expert/screw-sorting.webp) | [Screw sorting](deploybench/tasks/screw_sorting/README.md) | Sort nine screws by length into three bins. |
| ![Arms transferring camshafts to a conveyor](docs/assets/expert/camshaft-tending.webp) | [Camshaft tending](deploybench/tasks/camshaft/README.md) | Place five camshafts from each rack into pockets on a moving conveyor. |
| ![Arms folding a cardboard mailer](docs/assets/expert/box-folding.webp) | [Box folding](deploybench/tasks/box_folding/README.md) | Fold one mailer in the jig and release it on the bench so it holds its shape. |

## Quick start

On Linux, install [uv](https://docs.astral.sh/uv/) and Git. The first run
downloads a pinned robot model. No GPU or API key is required.

```bash
git clone https://github.com/robotdeploybench/deploybench.git
cd deploybench
uv sync --locked --python 3.12 --extra mujoco --extra experiments
source .venv/bin/activate
deploybench run BoxPacking-v0 --development --controller expert \
  --seed 0 --seconds 5 --out runs/packing
deploybench verify runs/packing
```

Expect `verified: summary matches the event log`. Five seconds exercises the
controller. The robot may need longer to pack a box. Use a fresh output directory
when repeating the example.

## Next steps

- [Collect and load two LeRobot v3 episodes](docs/collection.md#collect-a-lerobot-v3-sample).
- [Run a native policy or connect an HTTP endpoint](docs/inference.md).
- [Choose a simulator](docs/simulation.md#choose-a-solver) or [plan a YAM-5 evaluation](docs/evaluation.md#offline-validation).
- [Add a simulator](docs/contributing.md#add-a-simulator) or [build a task](docs/contributing.md#add-a-task).
- [Contribute to DeployBench](CONTRIBUTING.md).

Session logs, recordings and reports stay under `runs/` locally.

## Citation and license

Cite the [software version](CITATION.cff) and report the commit, task fingerprint,
controller, solver, seeds and clock used for each result.
See the [changelog](CHANGELOG.md) for version-specific changes.

The code is [MIT licensed](LICENSE). The [source manifest](docs/source_manifest.yaml)
lists third-party assets and dependencies. Robot models retain their upstream licenses.
The simulated Expert Dataset v1 has a separate [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) license.
Plant footage is excluded.
