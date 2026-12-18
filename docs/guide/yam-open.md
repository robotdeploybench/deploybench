# Reproduce the YAM calibration protocol

For everyday inference and custom checkpoints, use [native inference](policies/README.md#native-model-inference).
This guide covers the fixed RoboColosseum YAM calibration cases used for published comparisons.
The name `open-track` comes from RoboColosseum’s evaluation track. A value such as
`calibration/pi05` selects a built-in preset for that protocol.

DeployBench runs [RoboColosseum's MolmoAct2 YAM checkpoint](https://huggingface.co/RoboColosseum/yam-molmoact2)
directly on the simulation host. It follows the [reference YAM interface](https://github.com/RoboColosseum/robocolosseum-policy-server/blob/4b583dab20b227b271a93a17028f723f679fbbc0/docs/yam.md).
The task definitions, clocks, expert references, stopping rules, scoring and
reports come from DeployBench. No RoboColosseum router, account, running service
or sibling checkout is needed. Results describe transfer to DeployBench tasks.

## Prepare one machine

Use a Linux checkout with Git, uv, NVIDIA CUDA and EGL. The reference machine
has a 48 GB RTX A6000. The extra installs PyTorch and Transformers in the same
Python 3.12 environment as the evaluator. From the repository root run

```bash
uv sync --locked --python 3.12 --extra evaluation --extra molmoact2
source .venv/bin/activate
export MUJOCO_GL=egl
export DEPLOYBENCH_CHECKPOINTS="$HOME/.cache/deploybench/checkpoints"
deploybench yam download molmoact2
python -m deploybench.evaluation.preflight --settings calibration/molmoact2
```

The first command for simulation fetches the pinned MuJoCo Menagerie robot
assets on first use. For a disconnected host prepopulate them or point
`DEPLOYBENCH_MENAGERIE` at the [pinned checkout](../../deploybench/sim/interface.py).
The preflight uses synthetic replies on all five tasks with seeds 8 and 9.
It loads neither the weights nor a provider client.

For a single command that prepares the runtime, downloads weights and runs ten
calibration chunks, choose `molmoact2`, `pi05`, `groot`, `lingbot` or `g05`.

```bash
uv run --locked --python 3.12 --extra evaluation deploybench open-track infer pi05
```

For `open-track infer molmoact2`, include `--extra molmoact2` in the uv command.

The [benchmark lock](../../configs/policies/hub.lock.json) records the reference weights.
The following commands also support staging and offline verification separately.

## Weights and integrity

Set `DEPLOYBENCH_CHECKPOINTS` to the same private directory for downloading
and running. On shared storage, mount this directory on every host and keep
each Python environment local. The [file manifests](../../deploybench/policies/open_track/manifests)
record relative paths, sizes and per-file checksums.
Verification reads all bytes and rejects missing, extra or altered files.
Large files use SHA-256 and ordinary files use Git blob IDs. Network storage
can make verification slow. Model Python code runs via Transformers
`trust_remote_code=True` after verification. Only use a trusted cache.

| CLI name | Pinned source | GB | Local Open Track inference |
|---|---|---:|---|
| molmoact2 | [MolmoAct2](https://huggingface.co/RoboColosseum/yam-molmoact2/tree/db2c2c8be18b50fdb9bf3135671284ed9b67ef16) | 21.78 | Supported |
| pi05 | [π0.5](https://huggingface.co/RoboColosseum/yam-pi0.5/tree/ffa15ff8fafc77e03d462eb9f6fcb5196437a54c) | 9.35 | Isolated worker |
| groot | [GR00T N1.7](https://huggingface.co/RoboColosseum/yam-gr00t-n1.7/tree/59bd2a3e13d1aa9c6290781a0d60a51753f138dd) | 12.58 | Isolated worker |
| lingbot | [LingBot-VLA v2](https://huggingface.co/RoboColosseum/yam-lingbot-vla-v2/tree/70dfa1bb2bd4f55017c8532fd271f097dfa14e4a) | 25.52 | Isolated worker |
| g05 | [G0.5](https://huggingface.co/RoboColosseum/yam-g0.5/tree/52d438f2bb42c25ad9d91ac68120fe68d7999b1a) | 11.95 | Isolated worker |

To stage all five snapshots allow 81.18 GB plus temporary space. Each
command accepts one name or `all`. Repeating the download reuses the Hub
cache. The verify command is offline and prints one JSON record per model.
Review each source's terms before use or redistribution.

```bash
deploybench yam download all
deploybench yam verify all
```

## Isolated workers

Use the evaluator environment above. Run one profile at a time on Linux
x86-64 with Python 3.12 and a CUDA 12.8 compatible NVIDIA driver. Ubuntu
24.04 supplies a recent enough glibc for the pinned FlashAttention wheel.
Keep the worker environments on local disk and the checkpoint directory
private. Review the upstream terms before downloading. π0.5 requires
[Google PaliGemma tokenizer access](https://huggingface.co/google/paligemma-3b-pt-224)
and a signed-in Hugging Face CLI during preparation.

Choose `pi05`, `groot`, `lingbot` or `g05` for `model`. Run the following
from the repository root. The first three commands after configuration
need network access on a new machine.

```bash
model=pi05
profile="calibration/$model"
export DEPLOYBENCH_YAM_ENV="$HOME/.cache/deploybench/yam"
unset HF_HUB_OFFLINE
deploybench yam install "$model"
deploybench yam download "$model"
deploybench yam assets "$model"
export HF_HUB_OFFLINE=1
deploybench evaluate --settings "$profile" --dry-run
python -m deploybench.evaluation.preflight --settings "$profile" > "$model-echo.jsonl"
deploybench yam check --settings "$profile" > "$model-real.jsonl"
```

`install` uses Git and uv with [pinned worker dependencies](../../pyproject.toml).
The worker imports the local runtime classes from the
[pinned reference package](https://github.com/RoboColosseum/robocolosseum-policy-server/tree/4b583dab20b227b271a93a17028f723f679fbbc0).
It communicates through a private pipe. No router, server, open port, or
manually prepared sibling repository is needed. Only install trusted code.
The simulator runs in its original environment. The worker loads once
per model, resets random seeds per episode and returns one fresh chunk
per observation. Set `CUDA_VISIBLE_DEVICES` to choose the physical GPU.

| Profile | Model ID | Preprocessing | Native rows at 30 Hz | Simulator ticks at 20 Hz |
|---|---|---|---:|---:|
| pi05 | pi0.5 | LeRobot saved quantiles and PaliGemma tokenizer | 30 | 20 |
| groot | gr00t-n1.7 | LeRobot saved new_embodiment processors and camera order, NVIDIA base and Qwen3-VL-2B | 16 | 11 |
| lingbot | lingbot-vla-v2-6b | LingBot molmoact2_yam_abs statistics and Qwen3-VL-4B | 30 | 20 |
| g05 | g0.5 | Galaxea continuous output with relative arm postprocessing and Qwen3.5-2B-Base | 32 | 21 |

The [benchmark lock](../../configs/policies/hub.lock.json) pins the base model and processors separately. The seven public Qwen3.5-2B-Base files
match the corresponding hashes in OpenGalaxea/G05 at
`e312be81e90c56a55bcb26b57429bd39a335b449`. The separate ModelScope
configuration file is unused. GR00T needs about 6.9 GB of additional weights.
The worker verifies the model and auxiliary files before loading.

Each full chunk is interpolated to the nearest whole number of simulator ticks
while retaining the endpoint. GR00T therefore runs for 0.55 s and G0.5 for
1.05 s per decision, a rounding difference of 1/60 s in opposite directions.
Check that echo and real outputs each contain ten distinct task/seed pairs
and matching scene hashes. Keep both files and the dry run with the run
record. The profiles ship with scoring disabled. These checks have no
leaderboard score and never start a full evaluation.

### Hardware validation

On 2026-12-15 (local time), each of the four workers passed ten synthetic
checks and ten real predictions on an RTX A6000 with MuJoCo 4.0.1 and EGL.
For every task and seed, the scene hash, camera names and measured starting
state matched the MolmoAct2 calibration record. Each real check also compared
all three input arrays against the matching rendered views, verified the
native action dimensions and applied every resampled target. These checks
establish interface compatibility only. They do not measure task completion.
Hardware checks used local source builds of the pinned revisions. The CLI
installer was tested separately in empty environments with import checks.
Hosts sharing NFS should budget for cold weight reads and avoid loading
multiple large checkpoints simultaneously.

## Validate the robot interface

```bash
export HF_HUB_OFFLINE=1
deploybench evaluate --settings calibration/molmoact2 --dry-run
deploybench yam check > yam-check.jsonl
```

The check loads the verified checkpoint once on CUDA device 0 and runs one
unscored action chunk per task on each calibration seed. Check the exit code
and expect ten JSON lines. Each records the model revision, scene hash,
instruction-independent state, first predicted target, inference time and
simulated time. A failed check can leave a partial file. Keep this evidence
separate from scored cohorts.

- Three distinct RGB frames at 224 × 224 follow Inspect YAM's top, left
  wrist, right wrist order. The check compares each frame to its named render.
- The 14 inputs are six measured joint angles in radians and one measured
  opening per arm, left first. Openings range from 0 closed to 1 open.
- The MolmoAct2 checkpoint handles state normalization and action denormalization with
  `yam_dual_molmoact2` and the 1st and 99th percentiles. Grippers bypass
  percentile normalization. Continuous flow matching uses ten sampling steps,
  FP32, no depth reasoning and no CUDA graph. Each episode resets its generator.
- Each MolmoAct2 prediction contains 30 absolute 14-D targets at 30 Hz. The local adapter
  bounds the two continuous openings. Inspect passes the chunk to DeployBench,
  which interpolates to 20 ticks per simulated second. The check independently
  verifies the midpoint samples, endpoint, gripper signs (−1 open, +1 closed),
  finite joints and elapsed simulation time. Inference pauses the world.

## Score later

The built-in calibration preset keeps scoring disabled.
The model card does not specify a weight license. In a run-specific copy record
the applicable terms under `models.molmoact2.license` and set `validated: true`
only after confirming access and passing the checks. Keep the copy outside
tracked source files. The zero GPU rate records zero direct API cost. Enter
a measured hourly rate and adjust the reservation and spend ceilings if billing
GPU time. Run the dry run again and resolve any remaining blockers.

```bash
deploybench evaluate --settings runs/molmo-ready.yaml --dry-run
deploybench evaluate --settings runs/molmo-ready.yaml --live --out runs/molmo-013
```

Live evaluation requires a clean checkout. It runs integrity controls,
expert references and the 15 model episodes on seeds 0, 1 and 3. The model
loads once per batch. Videos and telemetry stay with the episodes. The report
appears under `runs/reports/current/index.html`. The [native sweep](policies/molmoact2.md)
uses different weights and task settings. Keep its scores separate.
