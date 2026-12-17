# Parallel YAM collection on one RTX 5060 Laptop GPU

Use native MuJoCo physics, two simulation workers and one EGL renderer for
the [expert dataset](../guide/expert-dataset.md#parallel-collection) on this
machine. MJWarp remains available for experiments. All measurements here
use 30 Hz and three 320 × 240 RGB cameras. The local environment used MuJoCo
and MJWarp 4.0.1, Warp 1.20.0 and LeRobot 0.4.4.

See [batched Steel collection](steel-worlds.md) for Newton Steel on larger GPUs.

## End to end

For four full Box Folding with jig episodes, seeds 100 through 103, the two
paths produced the same 4,018 actions, states, private arrays and episode
records. The mean absolute difference between decoded videos was 0.0027 on
a 0–255 scale. The target of 20× real time remains unproven.

| Method | Collect (s) | Decode and verify (s) | Verified hours per hour | Peak summed RSS (GiB) | Device memory (MiB) |
|---|---:|---:|---:|---:|---:|
| Online EGL | 31.83 | 1.64 | 4.00 | 1.25 | 857 |
| Parallel EGL | 24.59 | 1.66 | 5.10 | 2.12 | 857 |

Each command ran once, online first. Timings include process startup, simulator
construction, H.264 and assembly. The monitor sampled every 250 ms plus the
cost of querying the driver. Summed RSS double counts shared pages and device
memory includes other GPU clients. These measurements describe one host.
Only one physical GPU was available for testing.

The parallel EGL pilot also verified one complete episode on seed 100 of
each remaining configuration. The nine episodes contained 22,784 transitions.
All episode fields matched the existing headless validation records. This
checks the export pipeline independently of aggregate expert success rates.

### Short runs

Each cell gives wall seconds for two three-second episodes, seeds 100 and
101, including verification. All 18 datasets passed. Both parallel paths
matched the online Parquet rows, private arrays and event logs exactly. The
last column compares decoded MJWarp video to the online EGL reference. Parallel
EGL mean absolute errors were below 0.01 for all six tasks.

| Task | Online EGL | Parallel EGL | Parallel MJWarp, batch 8 | MJWarp RGB MAE |
|---|---:|---:|---:|---:|
| Artichoke | 10.8 | 9.3 | 12.5 | 11.24 |
| Folding | 4.4 | 6.1 | 8.8 | 5.70 |
| Folding with jig | 4.7 | 6.4 | 9.4 | 7.16 |
| Packing | 5.2 | 6.9 | 9.5 | 12.69 |
| Camshaft | 5.5 | 7.2 | 11.6 | 10.15 |
| Sorting | 5.0 | 7.2 | 12.6 | 6.47 |

For short exports, worker startup can outweigh parallelism. The largest
observed peak summed RSS for two simulation workers and a renderer was
6.0 GiB on Artichoke with MJWarp. The laptop was shared during testing.

## Where time goes

The online profile below shows milliseconds per transition. Expert time
includes reset and internal planning. Physics measures stepping the live
environment. Encoder time includes time spent in LeRobot's streaming API
and finalization. Background work overlaps rendering. These columns exclude
some setup and process work and should not be added to estimate wall time.

| Task | Expert | IK | Physics | RGB | Encoder API | Assembly |
|---|---:|---:|---:|---:|---:|---:|
| Artichoke | 25.35 | 0.53 | 3.68 | 8.44 | 0.84 | 0.12 |
| Folding | 0.05 | 0.48 | 1.07 | 5.21 | 0.74 | 0.08 |
| Folding with jig | 0.04 | 0.45 | 0.44 | 5.59 | 0.66 | 0.08 |
| Packing | 0.75 | 1.00 | 1.14 | 9.28 | 0.62 | 0.09 |
| Camshaft | 0.62 | 0.34 | 2.15 | 7.33 | 0.61 | 0.08 |
| Sorting | 0.40 | 0.59 | 1.47 | 5.04 | 0.70 | 0.07 |

## Warm rendering

The following rates count complete three-camera observations per second.
Each run replayed the same 256 pre-action poses per task from the seed-100
scripted expert, outside the encoder. MJWarp used textures and shadows.
Its batch-8 runs took 0.013–0.020 ms per step to upload poses and
0.67–0.89 ms to download and unpack RGB. The rendering kernels and BVH
updates accounted for 7.04–15.25 ms per step. EGL replay had mean absolute
error below 0.00002 per camera before encoding. Small raster differences
remain possible even when all poses match.

| Task | EGL | Warp 1 | 8 | 32 | 64 | 128 | 256 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Artichoke | 182 | 90 | 93 | 94 | 93 | 92 | 92 |
| Folding | 243 | 121 | 129 | 129 | 124 | 125 | 121 |
| Folding with jig | 221 | 94 | 97 | 72 | 96 | 95 | 97 |
| Packing | 128 | 90 | 95 | 95 | 93 | 92 | 92 |
| Camshaft | 157 | 60 | 63 | 63 | 61 | 61 | 61 |
| Sorting | 284 | 85 | 92 | 93 | 90 | 89 | 89 |

## Solver decision

Live physics was never the largest measured stage in this profile. A separate
feasibility probe used eight expert-driven Folding with jig states after 90
control ticks. It advanced each solver for five physics steps with fixed
controls and checked MJWarp's overflow flags. With a warm CUDA graph the
maximum absolute difference in joint coordinates was 0.000044 on one run.
The CPU took 3.4 ms and the GPU 21.2 ms while the laptop was shared. This
small probe does not measure large-batch scaling or closed-loop equivalence.
Keep the native solver and existing Python experts for this collection.
A GPU-native expert implementation would require a separate closed-loop study.

## Reproduce

Use the expert environment with the MJWarp extra and the thread limits in
the guide. The end-to-end monitor uses psutil and nvidia-smi. Use fresh paths.

```bash
python docs/performance/profile_demos.py runs/profile
python docs/performance/render_batches.py runs/render.jsonl
python docs/performance/bench_collect.py runs/compare
python docs/performance/bench_collect.py runs/long --seeds 100:104 --seconds 600 \
    --tasks box_folding_jig --modes online mujoco
python docs/performance/warp_physics.py
```
