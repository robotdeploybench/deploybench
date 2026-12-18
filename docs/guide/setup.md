# Setup and simulation

[Linux](#reproduce-a-linux-installation) · [Docker](#docker) · [Batches](#schedule-development-and-evaluation-sessions) · [Study checks](#before-running-a-study)

## Reproduce a Linux installation

From a checkout with [uv](https://docs.astral.sh/uv/) installed, use the pinned
dependencies. This setup covers MuJoCo, Gymnasium, video, tests and batch exports.

```bash
uv sync --locked --python 3.12 --extra mujoco --extra gym --extra viz --extra experiments --extra dev
source .venv/bin/activate
deploybench versions
deploybench assets --check
deploybench list
deploybench info BoxPacking-v0
```

The first scene build downloads the selected robot from GitHub into
`~/.cache/deploybench`. Set `MUJOCO_GL=egl` for headless rendering on a host
with EGL. Use a fresh output path for every new run.

```bash
deploybench run BoxPacking-v0 --development --controller hold --seed 0 --seconds 1 --out runs/box
deploybench verify runs/box
```

Expect zero boxes from this stationary controller. To see the scripted expert
in a desktop window, run `python -m deploybench.sim.watch --task BoxPacking-v0`.
See [policies](policies/README.md) for external controllers and model integrations.
The [preview protocol](../experiment.md) uses separate workloads and settings.

For the simulator-free registry, metrics and verification tools, use
`uv sync --locked` with Python 3.11–3.13.

## Newton Steel on Linux

Use a CUDA GPU, the pinned Newton fork and the same MuJoCo scene, camera
and IK dependencies. The `steel` extra includes the MuJoCo stack.

```bash
uv sync --locked --python 3.12 --extra steel --extra gym --extra viz --extra experiments --extra dev
MUJOCO_GL=egl uv run --no-sync deploybench run BoxPacking-v0 --development \
  --backend steel --controller hold --seed 0 --seconds 1 --out runs/steel-box
uv run --no-sync deploybench verify runs/steel-box
```

The default Warp wheel needs an NVIDIA driver with CUDA 13 support. Check the version in
the `nvidia-smi` header. On a CUDA 12 driver, replace it with the matching CUDA 12 build.

```bash
uv pip install --no-deps "https://github.com/NVIDIA/warp/releases/download/v1.20.0/warp_lang-1.20.0%2Bcu12-py3-none-manylinux_2_28_x86_64.whl"
python -c "import warp as wp; wp.init(); print(wp.get_device())"
```

The second command must print `cuda:0`. Repeat the replacement after every `uv sync`.

For `deploybench evaluate`, use the top-level YAML setting `backend: steel`.
See [solver checks and limitations](../validation/robots.md#newton-steel-on-cuda).

## Docker

The CPU image includes MuJoCo, Gymnasium and visualization tools. Run
`deploybench evaluate --dry-run` from the [checkout](../../README.md#quick-start)
with the experiment dependencies and YAML configuration. These are separate
from the simulation image.

The commands below require access to the Docker daemon. On Linux, prefix
each `docker` command with `sudo` if required. Mount a persistent robot cache
and a writable output directory.

```bash
docker build -t deploybench-local .
docker run --rm deploybench-local assets --check
mkdir -p runs/container
docker run --rm -v deploybench-models:/cache -v "$PWD/runs/container:/work" \
  deploybench-local run BoxPacking-v0 --development --seconds 1 --out smoke
docker run --rm -v "$PWD/runs/container:/work:ro" deploybench-local verify smoke
```

## Schedule development and evaluation sessions

The [development example](../../examples/development.yaml) pairs immediate and
delayed hold commands on two seeds. Preview the four jobs before running them.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m deploybench.experiments examples/development.yaml --out runs/batch --dry-run
python -m deploybench.experiments examples/development.yaml --out runs/batch
python -m deploybench.experiments examples/development.yaml --out runs/batch --resume
python -m deploybench.report runs/batch --design examples/development.yaml \
  --pair immediate delayed --parquet --out runs/report
```

Resume verifies the design and receipts and keeps all four successful attempts.
Check the clocks in `runs/report/sessions.csv`. Both conditions should yield
zero boxes. See [report interpretation](development.md#inspect-sessions-and-compare-predictions).

- Give each condition a name and versioned `task`. Select `robot`, `level`,
  `backend` and either a trusted `controller` or a detached `policy`.
  For policies, declare the [inputs and timing](policies/README.md#clocks-and-action-delivery).
- Set `workers`, `threads` per worker, optional `gpus` and a wall-clock
  `timeout_s` per process. Measure controller latency on a dedicated worker.
- Keep all receipts, attempts and failure reasons. Only incomplete development
  jobs can retry automatically. A low score is a completed attempt.

### Check all five workcells

The [workcell example](../../examples/workcells.json) runs six one-second
development sessions, including both folding setups. Expect zero accepted
products and a missing camshaft rate because the line is still warming up.

```bash
python -m deploybench.experiments examples/workcells.json --out runs/cells
python -m deploybench.report runs/cells --design examples/workcells.json --out runs/cells-report
```

## Before running a study

For YAM-5, follow the [preview checklist](../experiment.md#before-live-inference).
The contract commands below apply to the separate development scheduler.

Use one clean commit. Verify [robot placement and scoring](../validation/robots.md)
and inspect [replays](../validation/demos.md). Freeze a private design before
calibration, then check the same contract before each stage. To rehearse locally:

```bash
python -m deploybench.evaluation.freeze --design examples/development.yaml --write runs/contract.json
python -m deploybench.evaluation.freeze --design examples/development.yaml --check runs/contract.json
```

For an independent study, use disjoint `development`, `calibration` and `held_out`
seed lists with separate outputs. Audit tuning history. The [scheduler](../../deploybench/experiments.py)
rejects known public and tuning seeds outside development and requires full
durations there. The public preview seeds are exploratory. Keep private seeds
and digests outside Git. Archive weights, hardware, drivers and external
controller revisions separately. Freeze fitted predictors before held-out trials.
