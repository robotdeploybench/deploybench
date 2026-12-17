# DeployBench · Expert Dataset v1

Each configuration produces a separate local [LeRobot v3.0](https://huggingface.co/docs/lerobot/en/lerobot-dataset-v3) dataset.
The target is **10 hours per configuration**, or about 1,080,000 transitions at 30 Hz.
Across all six configurations, that adds up to roughly 6,480,000 transitions.
Collection keeps the last episode intact even if it exceeds the target. Failures and recoveries count toward the total.

## Installation

Use a dedicated persistent environment for LeRobot, MuJoCo and Newton Steel.
The repository lockfile pins the versions. From the repository root on Linux, run

```bash
UV_PROJECT_ENVIRONMENT=.venv-expert uv sync --locked --python 3.12 --extra expert --extra steel --extra dev
source .venv-expert/bin/activate
export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
```

For simulation without a GPU, see the [setup guide](setup.md). Use the activated environment for the remaining steps.

## Validate the experts without rendering

```bash
tasks=(artichoke box_folding box_folding_jig box_packing camshaft screw_sorting)
for task in "${tasks[@]}"; do
  deploybench demos validate "$task" --seeds 100:300 || break
done
```

The range `100:300` includes seeds 100 through 299. Seeds 0–19 are reserved for evaluation.
Review `runs/validation/<task>/summary.json` and `episodes.jsonl` before starting a production run.
Each line in the episode log records the seed, duration, termination reason, simulator events
and the frame index of each expert phase change.

Use the same `--fps`, `--backend`, `--motion` and probability settings for validation and collection.
Defaults are 30 Hz, MuJoCo and seeded OCBench-style motion. To compare with the
unmodified demonstration commands, repeat validation with the same seeds and
`--motion raw --out runs/validation-raw`. Keep the collector metrics separate from YAM-5 scores.
Use a different output directory when changing any collection setting.

## Resume a run

Repeat the same validation or collection command after an interruption. The CLI
locks each task and checks the saved configuration before opening the simulator.
It reuses every finalized episode in `<out>/.<task>.inprogress/`, discards any
unfinished episode and starts again from that seed. Check the rolling
`summary.json` in this directory for progress. Each episode includes its own
closed Parquet files and videos. At the end the collector rebuilds global
indices, statistics and metadata, links the original videos and private arrays
and renames the completed dataset into `<out>/<task>/`. A repeated command
against that completed output returns immediately. Use the verifier below to
check integrity. Keep the source code and environment unchanged across restarts.

## Expert metrics

| Configuration | Episode ends when | How the collector calculates `success_rate` |
|---|---|---|
| ArtichokeLoading-v0 | Closed batch completes, can no longer progress or reaches 180 s | Correctly loaded holes / judged holes |
| BoxFolding-v0 | The station removes a box after success or failure | Boxes removed as `folded` or `closed` / episodes |
| BoxFolding-v0 with jig | The station removes a box after success or failure | Boxes removed as `folded` or `closed` / episodes |
| BoxPacking-v0 | The carton is full and stable (`terminated`) | Completed cartons / episodes |
| CamshaftTending-v0 | 180 seconds elapse | Correctly loaded slots / judged slots |
| ScrewSorting-v0 | The batch ends (`terminated`) | Batches completed without sorting errors or drops / episodes |

Artichoke Loading starts with exactly ten heads and no replenishment. It uses the
YAM-5 seating and release checks and the closed-batch expert. Inspect `loaded`,
`batch_size` and `end` in each episode to assess batch completion. The hole rate
includes empty pockets that pass during a transfer. A complete batch can score
below 100% on this metric. Use `--seconds` to set the batch time limit or the
Camshaft horizon. The success rate is `null` until a hole or slot is judged.

Box Folding automatically supplies the next blank, so the collector ends each episode at `blank_removed`.
For both folding variants, packing and sorting, the default `--timeout 600` stops stalled episodes after 10 minutes and records them as failures.
For OCBench Box Packing and Screw Sorting, 12 consecutive seconds with both arms idle and no
simulator events end the episode as a `stalled` failure. This leaves time for
rework, restocking and settling. Activity and pending screw retries restart the timer.
Use the following command to inspect unsuccessful Box Packing episodes.

```bash
jq -c 'select(.successes == 0) | {seed,end,seconds,events}' runs/validation/box_packing/episodes.jsonl
```

## Collect demonstrations

Start with two three-second episodes to check the export.

```bash
deploybench demos collect artichoke --seconds 3 --seeds 100:102 --out runs/sample
deploybench demos verify artichoke --out runs/sample
```

For folding, packing or sorting, use `--timeout 3` to impose the same limit. These short samples test the export
pipeline and are too short to assess expert performance.

Run each production command independently.

```bash
deploybench demos collect artichoke       --hours 10
deploybench demos collect box_folding     --hours 10
deploybench demos collect box_folding_jig --hours 10
deploybench demos collect box_packing     --hours 10
deploybench demos collect camshaft        --hours 10
deploybench demos collect screw_sorting   --hours 10
```

Collection starts at seed 100 and continues past 299 if needed. Camshaft requires 200 seeds at 180 seconds per episode. Shorter batches need more seeds. To restrict collection to the initial 200 seeds, add `--seeds 100:300`.
If the range runs out before the target, the summary reports `target_met: false`.
To validate more seeds, run validation with a wider range and a new output directory.

## Parallel collection

After reviewing expert validation, run the following from the checkout root with
the expert environment installed. The launcher uses two independent CPU workers
per station, one EGL renderer on visible GPU 0 and asynchronous H.264 encoding.
It processes the six configurations in sequence, verifies each dataset and
checks that it reached ten hours before moving on.

```bash
bash docs/guide/collect_parallel.sh
```

The default destination is `runs/expert-v1-parallel`. Repeat the command to
resume. To run individual tasks or assign different hosts, pass task names,
use a separate output root per host and give each task one owner. For example,
`OUT=runs/node-a WORKERS=2 bash docs/guide/collect_parallel.sh box_packing camshaft`.
Keep the clock, seeds and source tree fixed across restarts. The launcher
accepts `HOURS` for short pilots and `PYTHON` for another expert interpreter.
Use a fresh `OUT` when changing the target. For the [local comparison](../performance/collection.md),
EGL gave the highest warm rendering throughput with the closest match to
the reference images.

### Reusing trajectories

To save the simulation once, including the expert decisions and IK, use the
same trajectory directory during validation and collection. This is optional.
These commands exercise two short episodes, including a partial final batch.

```bash
deploybench demos validate box_packing --workers 2 --seeds 100:102 --timeout 3 \
    --trajectories runs/poses --out runs/poses-validation
deploybench demos collect box_packing --workers 2 --seeds 100:102 --timeout 3 \
    --trajectories runs/poses --renderer mujoco --out runs/poses-egl
deploybench demos verify box_packing --out runs/poses-egl
```

The simulation workers capture pre-action joint and mocap poses, body visibility,
state, actions and private observations. Rendering reconstructs geometry,
lights and cameras by forward kinematics. The renderer runs in a separate
spawned process and never advances the solver. Each H.264 stream must have the
expected frame count before the episode is checkpointed. Collection takes
the shortest complete prefix in seed order reaching the target. A bounded
number of extra seeds may be simulated ahead. Without `--trajectories`, the
collector removes temporary poses after export. A persistent cache keeps
uncompressed numeric NPZ files per seed and checks the source digest, versions
and simulation settings. Keep it outside the output and staging directories.

Use `--devices 0 1` for one renderer per visible GPU on a multi-GPU host.
The GPU indices are relative to `CUDA_VISIBLE_DEVICES`. Omit the parallel
options to retain the original online collector. On CPU-only hosts use the
existing offscreen setup with the CLI directly.

Add `--renderers 4` to run four render and encode processes per GPU. With encoding, this
raised Box Packing from 247 to 452 frames per second on an RTX 4090. Use two if host
memory is short. Each process loads LeRobot and PyTorch.

### Batched Steel physics

Add `--worlds` to run many independent episodes on one GPU with the Steel solver.
The experts, judges, IK, renderers, checkpoints and resume stay the same.

```bash
deploybench demos collect box_packing --backend steel --worlds auto --workers 16 \
    --renderer mujoco --seeds 100:104 --timeout 4 --hours 0.004 --out runs/steel-sample
deploybench demos verify box_packing --out runs/steel-sample
```

- `--worlds` is the number of episodes simulated together on each GPU. With `auto`
  the collector picks the largest power of two up to 128 that fits the free
  device memory and 60% of the available host memory. A fixed count is refused
  if it could exhaust either memory.
- `--workers` is the number of CPU processes that host the Python experts and IK.
  The default is half of the logical CPUs. Rendering uses its own process and batch size.
- `--devices 0 1` starts one solver and one renderer per GPU. Seeds alternate
  between the GPUs. This path has been tested with one physical GPU only.
- Each episode records `steel_worlds` and `steel_gpu`. The run settings pin the Newton
  revision and Warp version. The world count may change on resume because it does not
  change the trajectories. A different GPU model does change them.
- A world that drops a contact or a constraint row fails its episode and stops the run.
- Artichoke Loading uses a second world per lane to plan. Allow about 1 GiB of host memory per world.

Check the [measured throughput](../performance/steel-worlds.md) before choosing a
solver. On the tested 32-thread hosts, native MuJoCo workers are faster. Use Steel
when you need demonstrations under Steel contact physics.

### Collecting on several machines

Give each machine its own adjacent seed range and output directory. Use the same
commit, solver and settings. Then copy the finished datasets to one place and merge them.

```bash
# machine A, then machine B
deploybench demos collect box_packing --workers 16 --renderer mujoco --seeds 100:200 --hours 1000 --out runs/node-a
deploybench demos collect box_packing --workers 16 --renderer mujoco --seeds 200:300 --hours 1000 --out runs/node-b
# either machine
deploybench demos merge box_packing --inputs runs/node-a runs/node-b --out runs/merged
deploybench demos verify box_packing --out runs/merged
```

The large `--hours` value makes each machine finish its entire range. The merge keeps
the encoded videos and renumbers the episodes. It refuses gaps, repeated seeds
and any difference in source, versions or settings. The merged summary adds the
two targets, so `target_met` is false in this example.

### Optional MJWarp rendering

Install the extra alongside the existing environment. Use a separate output
root for each renderer. MJWarp processes successive instants of the same
trajectory in batches. The 4.0.1 renderer differs in texture filtering,
shading and shadow edges. Do not mix its frames into a reference EGL run.

```bash
UV_PROJECT_ENVIRONMENT=.venv-expert uv sync --locked --python 3.12 --extra expert --extra steel --extra mjwarp --extra dev
deploybench demos collect box_packing --workers 2 --seeds 100:102 --timeout 3 \
    --trajectories runs/poses --renderer mjwarp --batch-size 8 --out runs/poses-warp
deploybench demos verify box_packing --out runs/poses-warp
```

## Control timing and motion

The YAM expert, IK, actions and RGB streams share one configurable integer frequency
(`--fps 30` by default). Cumulative deadlines round to the nearest physics step.
Each task retains its native judge. Standard benchmark evaluation stays at 20 Hz.
The verifier reads the recorded frequency from `summary.json` and checks it against LeRobot.

For Newton Steel on Linux with CUDA, select the solver explicitly.
Use different output roots for different solvers, rates and motion settings.

```bash
deploybench demos validate box_folding_jig --backend steel --fps 30 --seeds 100:102 --out runs/steel-check
deploybench demos collect box_folding_jig --backend steel --fps 30 --hours 10 --out runs/steel-demos
deploybench demos verify box_folding_jig --out runs/steel-demos
```

### Seeded OCBench demonstrations

The default `--motion ocbench` adapts the [motion primitives](https://github.com/seohongpark/ocbench/blob/ab6a2c2602b9ac2196e786aea7b7fab2fe779d98/ocbench/oracles/primitives/primitive.py#L164-L217)
and [subtask annotations](https://github.com/seohongpark/ocbench/blob/ab6a2c2602b9ac2196e786aea7b7fab2fe779d98/ocbench/oracles/controllers/controller.py#L64-L84)
from OCBench for the two YAM arms. It runs locally with the existing DeployBench
experts. The OCBench checkout is a reference only. These choices introduce
structured variation. A statistical comparison with human demonstrations remains open.

| Configuration | Seeded strategy | Approach and timing | Deliberate error and correction |
|---|---|---|---|
| Artichoke Loading | Highest head first or alternate tray sides | Vary pitch, yaw, contact depth, aim, speed and window entry. Preview a 2–6 mm arch. | Approach too far outboard and return to the gate. |
| Box Folding | Fold the left or right wall first and swap the holding hand | Vary wall pinch, pitch, approach height, speed, flap hover and fold time. | Approach off-centre with open jaws and realign before descent. |
| Box Folding with jig | Stage the left or right hand first | Vary the two leaf pinches together, feeder height, slide speed, lift and carry. | Shift both hands laterally and realign over the feeder. |
| Box Packing | Pick from the inner or outer supply column first per arm | Vary tilt, contact point, transfer height and speeds. Compensate for the shifted grasp at placement. | Approach the wrong hover point and recenter above the box. |
| Camshaft Tending | Start near the conveyor or at the outside of the rack | Vary pitch, depth, standoff distance and approach rate. | Close early above the part, then reopen before insertion. |
| Screw Sorting | Prefer nearby or longer screws after clearance checks | Vary yaw, contact along the shank, height and rate. Check IK and reduce jitter on retries. | Pinch empty space and reopen above the supply box. |

After 5 cm of sustained horizontal travel, the online controller samples two
interior offsets. Three cubic Hermite spans share tangents at their joins. The
offset returns toward zero on stops, vertical approaches and gripper changes.
The expert controls orientation and grip. Artichoke applies its motion inside
the private solver and executes the approved commands unchanged. Only executed
steps appear in the timeline. The planner can reject the sampled grasp and
fall back to the calibrated search.

- `--mistake-probability 0.1` samples at most one intentional error per episode
  at the first eligible approach. A short episode may end before that point.
- `--pause-probability 0.4` samples a dwell of 80–240 ms per eligible approach,
  rounded to whole control frames. This is a physical hold while simulation continues.
- Both probabilities accept values from 0 to 1. Set them to zero to isolate the
  other variations. Setting both to one exercises the error and pause paths.
  The defaults are demonstration settings, not measured human error rates.
- `--motion raw` keeps the original demonstration experts. `--motion curved`
  applies the earlier Bézier offsets. Both bypass the new controller decisions.
  The standard evaluation commands do not enable demonstration sampling.

## Dataset layout

Each task writes its output to `runs/expert-v1/<task>/`.

- `lerobot/` contains v3.0 metadata, Parquet tables and H.264 videos. Each row pairs images
  and proprioception captured **before** the step with the action applied during that step.
- `observation.images.overhead`, `observation.images.wrist_l` and `observation.images.wrist_r`
  store 320 × 240 RGB frames from the overhead camera and available wrist cameras.
- `observation.state` contains 12 joint positions in radians followed by two measured gripper
  openings in the range [0, 1].
- `action` contains 16 values, left arm first. Each arm uses world-frame XYZ in meters,
  a quaternion in wxyz order and a gripper command from −1 (open) to +1 (closed).
- `privileged/000000.npz` and subsequent files store each episode’s full simulator observation,
  physics time, `frame_index` and `expert_action` after expert decisions and before
  the optional transfer offset.
  In raw mode, the training action matches the original action cast to float32.
- `episodes.jsonl` and `summary.json` provide an audit trail while keeping privileged data out of model inputs.

### Subtask timeline

For OCBench motion, `summary.json` records the annotation version and the two
probabilities. Each entry of `episodes.jsonl` contains an `ocbench` object.

- `decisions` lists the executed choices at zero-based action frames, including
  strategy, grasp, waypoint, dwell, intentional mistake and recovery details.
  A recovery marks the controller's correction. Check the measured `reached`
  flag where available and the simulator outcome to assess physical success.
- `segments` partitions the episode whenever the controller phase, target or
  decision changes. Each `[start, end)` interval contains the joint phase name,
  per-arm targets, mistake flag, sum of simulator rewards and the corresponding
  range `[event_start, event_end)` in the episode's `events` list. Index 0 is
  left and 1 is right. A target of −1 is inactive. Folding uses panel indices.
- `subtask_success` is null until a relevant judgment occurs in that interval.
  Multiple relevant judgments must all pass. Unrelated moving pockets and
  asynchronous events stay in the event log. Use the collector's episode
  metrics for task performance.

## Verify and load the datasets

```bash
for task in artichoke box_folding box_folding_jig box_packing camshaft screw_sorting; do
  deploybench demos verify "$task" || break
done
```

Verification decodes every video, checks timestamps and episode boundaries, compares joint
positions against the NPZ files and reconstructs actions from recorded expert
commands and the episode seed. It checks subtask coverage, event boundaries,
mistake and recovery ordering, and judgment labels. Earlier unversioned
exports retain their original single-waypoint replay.
For production runs, confirm that the report shows `target_met=True`.

Use the LeRobot reader to inspect the first frame of a local dataset.

```python
from lerobot.datasets.lerobot_dataset import LeRobotDataset

dataset = LeRobotDataset("deploybench/artichoke", root="runs/expert-v1/artichoke/lerobot", video_backend="pyav")
print(len(dataset), dataset[0].keys())
```

The dataset does not depend on DeployBench or the simulator. Any framework that reads
LeRobot v3 can train on it. Do not feed `privileged/` to a policy.
