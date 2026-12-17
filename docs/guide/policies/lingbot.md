# LingBot-VLA v2 6B on bimanual YAM

The native runner downloads [RobbyAnt's base weights](https://huggingface.co/robbyant/lingbot-vla-v2-6b).
Its flat checkpoint lacks the deployment YAML, robot mapping and normalization
statistics. DeployBench fetches just these three files from the
[YAM adaptation](https://huggingface.co/helen9975/lingbot-vla-v2-6b-molmoact2-yam)
and the processor files from [Qwen3-VL](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct).
The base model has no demonstrated performance with this normalization. Treat
this as a transfer experiment. The separate Inspect Robots WebSocket profile
uses the third-party fine-tuned weights.

## Install

Use Linux x86-64 with a CUDA 12.8-compatible driver, a GPU that supports
BF16, Git, uv, and enough disk for the environment and about 25.5 GB of weights.
From the DeployBench root, install the simulator and run the evaluation.

```bash
uv sync --locked --python 3.12 --extra lingbot
.venv/bin/deploybench eval lingbot
```

On first use, DeployBench prepares the pinned upstream checkout and Python
environment under `~/.cache/deploybench/runtimes`.
The location follows `DEPLOYBENCH_CACHE` or `XDG_CACHE_HOME` when configured.
The worker then resolves the weights and metadata through the Hugging Face
cache. To use an existing checkout and environment, set `LINGBOT_ROOT` and
`LINGBOT_PYTHON`, pass `--lingbot-root` and `--lingbot-python` to the single-task
command, or configure `lingbot_root` and `lingbot_python` under
`inference.policies.lingbot`.

## Run

```bash
.venv/bin/deploybench lingbot --task BoxPacking-v0 --seconds 15 --save-video all \
  --prompt "Pack the green boxes into the open carton." --out runs/lingbot
.venv/bin/deploybench eval lingbot --dry-run
```

After the first run, use `--offline` for the single-task command or set
`HF_HUB_OFFLINE=1` for evaluation. The worker creates temporary links to the cached files
and loads the weights once. Each episode resets the seed and policy state.
The controller sends the overhead and both wrist views with 14 joint and
gripper values. It resamples 30 absolute targets at 30 Hz to 20 simulation
ticks and replans after 10 ticks by default.

## Run LingBot and Praxis in Colab

In a GPU runtime with the DeployBench checkout, run this cell. Select a GPU
with sufficient memory and check that it supports [Praxis NVFP4](praxis.md)
before running both policies. Access to the Praxis checkpoint requires an
authorized Hugging Face account. Provide its token through the environment
as `HF_TOKEN`.

```bash
%%bash
set -e
cd /content/deploybench
python -m pip install uv
uv sync --locked --python 3.12 --extra lingbot --extra praxis
.venv/bin/deploybench eval lingbot praxis --settings configs/benchmark.yaml
```

The default settings run 100 sessions per policy and write scores under
`runs/`. For a shorter test, use a settings file with fewer `inference.seeds`
and shorter `inference.seconds`.
