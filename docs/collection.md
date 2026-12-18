# Data Collection

Record two three-second demonstrations and read the first frame in
[LeRobot v3](https://huggingface.co/docs/lerobot/en/lerobot-dataset-v3).
Start in the [repository root](index.md#quickstart) on Linux.

## Expert Dataset v1

The [six LeRobot datasets](https://huggingface.co/collections/murobotics/deploybench-expert-dataset-v1-6b22dada06fe4207fd9f5344)
contain 1,435 simulated episodes across five tasks, including both Box Folding setups.
They include failed attempts and recoveries. Cite the dataset card under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). To collect your own episodes, follow the steps below.

## Installation

Use a separate environment for the collector. This example uses MuJoCo
with headless EGL rendering. Add `--extra steel` for GPU physics.

```bash
UV_PROJECT_ENVIRONMENT=.venv-expert uv sync --locked \
  --python 3.12 --extra expert
source .venv-expert/bin/activate
export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
```

## Collect a LeRobot v3 sample

Validate the expert without rendering, then collect and verify seeds 100 and 101.
Seeds 0–19 are reserved for evaluation.

```bash
deploybench demos validate box_packing --timeout 3 \
  --backend mujoco --seeds 100:102 --out runs/pilot-check
deploybench demos collect box_packing --backend mujoco --renderer mujoco \
  --timeout 3 --seeds 100:102 --out runs/pilot
deploybench demos verify box_packing --out runs/pilot
```

Expect **180 frames across two episodes** at 30 Hz, with three cameras.
A `timeout` ends each short clip. The verifier prints `target_met=False`
because the default collection target is ten hours.

## Read the first frame

```python
from pathlib import Path
from lerobot.datasets.lerobot_dataset import LeRobotDataset

data = LeRobotDataset(
    "deploybench/box_packing",
    root=Path("runs/pilot/box_packing/lerobot"),
    video_backend="pyav",
)
assert data.num_episodes == 2
print(len(data), data[0]["action"].shape)
```

Train from `lerobot/`. Check outcomes and seeds in the adjacent `episodes.jsonl`.
Keep `privileged/` out of policy inputs.

## Collect full episodes

| Collection name | Short sample limit |
|---|---|
| `artichoke`, `camshaft` | `--seconds 3` |
| `box_packing`, `screw_sorting` | `--timeout 3` |
| `box_folding`, `box_folding_jig` | `--timeout 3` |

Omit the short limit and choose a new output directory. This example requests
one hour. The final episode stays intact, including failures and recoveries.

```bash
deploybench demos collect box_packing --hours 1 --out runs/packing
deploybench demos verify box_packing --out runs/packing
```

To resume an interruption, repeat the exact command with unchanged code and settings.
The collector keeps finished episodes and restarts the incomplete seed.

## Parallel collection

- **MuJoCo** uses `--workers 2 --renderer mujoco` to separate physics and rendering.
  Add `--trajectories runs/poses` to reuse poses across matching runs.
- **Steel** uses `--backend steel --worlds auto --workers 16 --renderer mujoco`
  to batch independent episodes on CUDA.
- **Multiple machines** need adjacent, non-overlapping seed ranges and
  identical settings. Copy each output root locally, then merge.

```bash
deploybench demos merge box_packing --inputs runs/node-a runs/node-b \
  --out runs/merged
deploybench demos verify box_packing --out runs/merged
```

The [parallel launcher](https://github.com/robotdeploybench/deploybench/blob/main/tools/collection/collect_parallel.sh)
defaults to ten hours per configuration. Set `HOURS` and `OUT` before starting a shorter run.
