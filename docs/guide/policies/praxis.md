# Praxis-1 YAM NVFP4 in DeployBench

DeployBench runs [runwayml/praxis-1-yam-nvfp4](https://huggingface.co/runwayml/praxis-1-yam-nvfp4)
on all five bimanual YAM tasks. Use `praxis` for local inference and
`praxis-1-yam-nvfp4` as the evaluation model ID.

## Evaluate without model weights

From the DeployBench repository root on Linux with EGL, generate the evaluation plan
and check the cameras, prompt and first step of each task.

```bash
uv sync --locked --python 3.12 --extra praxis --extra evaluation --extra dev
source .venv/bin/activate
export MUJOCO_GL=egl
deploybench evaluate --model praxis-1-yam-nvfp4 --dry-run
python -m deploybench.evaluation.preflight
python -m pytest -q tests/unit/test_praxis.py tests/integration/test_evaluation_offline.py -k praxis
```

The plan includes 15 Praxis episodes and 15 shared expert episodes using seeds 0, 1 and 2.
The interface check uses synthetic responses and seeds 8 and 9. The integration tests
record and replay short episodes. These checks do not measure model performance.

## Set up inference

Request access to the [checkpoint](https://huggingface.co/runwayml/praxis-1-yam-nvfp4).
Use Linux with Git, uv, CUDA 13 with its compiler, and a supported GPU with
sufficient memory. For access to gated weights, set `HF_TOKEN` or sign in with
the Hugging Face CLI before launching evaluation.

```bash
uv sync --locked --python 3.12 --extra praxis
.venv/bin/deploybench eval praxis --settings configs/benchmark.yaml
```

The native command prepares the isolated runtime under
`~/.cache/deploybench/runtimes` on first use, honoring `DEPLOYBENCH_CACHE` and `XDG_CACHE_HOME`. It
downloads the pinned weights on demand through the Hugging Face cache.
Set `PRAXIS_PYTHON` to use an existing environment.

The following manual setup also supports the budgeted `deploybench evaluate`
workflow. It assumes Python 3.12, CUDA 13 with its compiler, and an SM100, SM103
or SM120 GPU. For SM110 (Thor), follow [Runway’s platform instructions](https://github.com/runwayml/praxis-1-oss/tree/2042edf6f5512294f9242636ee1ce235153b96f0).


```bash
mkdir -p ../frameworks
git clone https://github.com/runwayml/praxis-1-oss ../frameworks/praxis-1-oss
(
  set -e
  cd ../frameworks/praxis-1-oss
  git checkout 2042edf6f5512294f9242636ee1ce235153b96f0
  uv venv --python 3.12 .venv
  source .venv/bin/activate
  uv pip install torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cu130
  uv pip install packaging ninja wheel
  CAUSAL_CONV1D_FORCE_BUILD=TRUE MAX_JOBS=16 uv pip install --no-build-isolation --no-cache causal-conv1d==1.6.1
  uv pip install -e '.[kernels,nvfp4]' 'flash-attn-4[cu13]==4.0.0b36'
  uv pip install --no-deps nvidia-cudnn-cu13==9.24.0.43
  hf auth login
)
export PRAXIS_PYTHON="$PWD/../frameworks/praxis-1-oss/.venv/bin/python"
export PRAXIS_NVFP4_CACHE="$HOME/.cache/praxis/nvfp4"
```

The first inference run automatically downloads the checkpoint pinned in
[`__init__.py`](../../../deploybench/policies/praxis/__init__.py), the `Wan2.2_VAE.pth` file
from [Wan](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) and
[Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B). The NVFP4 repository distributes
about 54 GB of BF16 weights trained with quantization. The
[inference worker](../../../deploybench/policies/praxis/worker.py) sets
`routed_precision="nvfp4"` to pack the experts at load time.
Allow extra space for the auxiliary models and about 14.4 GB for the packed
expert cache. DeployBench defaults to `~/.cache/deploybench/praxis/nvfp4`,
honoring `DEPLOYBENCH_CACHE` and `XDG_CACHE_HOME`. Set `PRAXIS_NVFP4_CACHE` to choose another directory.
The first compilation may take several minutes. Once the Hugging Face cache is complete,
use `--offline` for local inference or export `HF_HUB_OFFLINE=1` for evaluation.

## Run inference on a single task

```bash
deploybench praxis --task BoxPacking-v0 --seconds 15 --episodes 2 --seed 0 \
  --device cuda:0 --horizon 20 --save-video all --out runs/praxis \
  --prompt "Pack the boxes into the open carton"
```

The worker shares weights across episodes. Each episode directory contains
`video.mp4`, `manifest.json`, `events.jsonl` and `summary.json`.
Run the following check to confirm that the events match the summary.

```bash
for episode in runs/praxis/*/; do
  deploybench verify "$episode"
done
```

Use `--viewer --camera-preview` to see the simulation and all three camera inputs.
Select a different Python interpreter with `--praxis-python`, choose another revision
of the same checkpoint with `--revision` or change the Hub cache location with `HF_HOME`.

Change `--task` and `--prompt` to try the other tasks. The following prompts are for
development. The evaluator uses the instructions in `agent.goals`.

| Task | Example prompt |
|---|---|
| `ArtichokeLoading-v0` | Load one artichoke into each empty hole of the rotating peeler |
| `BoxPacking-v0` | Pack the boxes flat inside the carton |
| `ScrewSorting-v0` | Sort screws by length into the three compartments, shortest on the left |
| `CamshaftTending-v0` | Place one camshaft into each moving pocket |
| `BoxFolding-v0` | Fold the blank into an open box and release it upright on the bench |

The [controller](../../../deploybench/policies/praxis/controller.py) transforms the tool center
points (TCPs) into Runway’s mounting frame. It compensates for a 1.5 mm offset and a 180°
rotation about the local Z axis between each TCP and `grasp_site`. The controller uses three
416 × 260 RGB views and the measured gripper closure. Each query starts without video history
so the controller can replan over a short horizon.

Linear interpolation and SLERP convert 21 poses at 15 Hz into 28 control steps at 20 Hz.
The local command executes 10 steps per query by default and accepts values from 1 to 28.
Evaluation executes 20 steps per query. The seed for each query is
`1000 * episode_seed + query_index`.

## Evaluate with model weights

Validate local inference first. Copy [benchmark.yaml](../../../configs/benchmark.yaml)
to `runs/praxis.yaml` and keep only the Praxis model entry. After checking access,
the checkpoint revision and the actions, set `validated: true`. Set `max_calls` and
`max_usd` both globally and in the model entry. In that entry, also specify the
per-call `reserve_usd`, the GPU hourly rate `gpu_usd_hour` and the measured latency
`latency_s`.

At 20 steps per query, the five tasks on seeds 0, 1 and 3 require up to 10,350 calls before retries. Cost accounting covers query time
and excludes initial loading. Evaluation uses the first visible GPU.

Once the code is frozen and the plan shows no blockers or budget warnings, run the
[YAM-5 protocol](../../experiment.md).

```bash
deploybench evaluate --settings runs/praxis.yaml --model praxis-1-yam-nvfp4 --dry-run
deploybench evaluate --settings runs/praxis.yaml --model praxis-1-yam-nvfp4 --live --out runs/praxis-eval
deploybench evaluate --out runs/praxis-eval --export runs/praxis-results
```
