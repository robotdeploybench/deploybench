# Simulator performance

## Finite YAM orders

We ran all five [orders](../experiment.md) with the scripted experts on seed 0,
comparing `5a78c33` with seven focused changes. All 6,857 control ticks
matched across both pairs. We checked SHA-256 over actions, commanded joints,
positions, velocities, actuator controls, rewards, termination flags and events.
The same 10 heads, 12 boxes, 9 screws, 10 shafts and 1 folded box were accepted.

| Pass | Build (s) | Reset (s) | Expert loop (s) |
|---|---:|---:|---:|
| Original first | 4.70 | 0.62 | 130.95 |
| Optimized second | 8.82 | 0.45 | 99.06 |
| Optimized first | 3.36 | 0.43 | 75.91 |
| Original second | 4.83 | 0.60 | 157.11 |

Including build and reset, the two passes totalled 298.80 s before and
188.04 s after (37.1% less). Loop time alone fell from 288.06 to 174.97 s
(39.3%). The individual
reductions were 24.3% and 51.7%. Host load varied substantially, including
a 5.74 s packing build in the second pass. These samples do not establish
a 50% reduction across the project. The loop includes controller reset,
planning, physics, judging and trace hashing. It excludes rendering, video,
provider calls and model inference. MuJoCo stepping dominated the profiles.
Physics, camera settings, clocks and scoring thresholds stayed fixed.

To repeat, use the current script for both source trees with cached assets
and the [simulator dependencies](../guide/setup.md). We used Python 3.12.3,
NumPy 2.2.6 and MuJoCo 4.0.1 on a Core Ultra 9 275HX. Pick an idle core.
The final three fields are build, reset and loop seconds per task.

```bash
set -euo pipefail
tmp=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl
for rev in 5a78c33 HEAD; do
  mkdir "$tmp/$rev"
  git archive "$rev" deploybench | tar -x -C "$tmp/$rev"
done
for pair in 1 2; do
  order="5a78c33 HEAD"
  if [ "$pair" = 2 ]; then order="HEAD 5a78c33"; fi
  for rev in $order; do
    PYTHONPATH="$tmp/$rev" taskset -c 5 python docs/performance/reproduce.py orders \
      | tee "$tmp/$rev-$pair.txt"
    cut -d' ' -f1-4 "$tmp/$rev-$pair.txt" > "$tmp/$rev-$pair.trace"
  done
  diff "$tmp/5a78c33-$pair.trace" "$tmp/HEAD-$pair.trace"
done
```

## Other measured paths

Each row compares a focused change with `5a78c33` on the same host. These
workloads overlap and their savings cannot be added. Revisions named on this page
predate the public repository.

| Workload | Before | After |
|---|---:|---:|
| YAM IK construction | 32.65 ms | 16.04 ms |
| Verify 72 saved controls | 78.41 ms | 6.15 ms |
| Generate 80 artichoke visuals | 29.67 s | 14.88 s |
| Five integrity probes including setup | 9.24 s | 8.45 s |
| 1536 × 1536 surface noise | 55.12 ms | 12.93 ms |
| 2,000 pile classifications | 170.2 ms | 62.9 ms |
| 2,000 private planner observations | 219 ms | 14 ms |
| Packing bench texture | 4.50 s | 2.95 s |
| CLI list, fresh process | 75.9 ms | 26.4 ms |
| Four-session report | 30.75 ms | 24.02 ms |
| Five warm task fingerprints | 20.24 ms | 5.31 ms |

On top of `92a6020`, restricting maple knots to the pixels they can affect
reduced the median CPU time of three default `maple_butcher_block()` calls
from 749 ms to 378 ms per call. SHA-256 of the full float RGB array matched
in all six calls. This measures texture generation separately from PNG encoding.

## Earlier CPU and solver measurements

These measurements describe wall time on a shared Linux machine with an
Intel Core Ultra 9 275HX, Python 3.12, MuJoCo 4.0.1 and Mink 1.4.0.
The two CPU tests compare `1ecccd4` with eleven changes applied together
([reconstruction](#reproduce)). Their times reflect the entire change set.
The [experiment](../experiment.md) counts accepted units per simulated
minute, independently of wall time.

## Four independent sessions per task

We compared the original serial runner with four worker processes using
the same four CPU cores. Each task used its default robot, a stationary
controller, MuJoCo and seeds 0–3 for 60 simulated seconds each. Timing
included worker startup, setup, reset, stepping and writing results.
We reversed execution order for the second pair. All 80 sessions verified.
Events and metrics matched after removing wall-clock fields.

| Task | Serial first (s) | Parallel second (s) | Parallel first (s) | Serial second (s) | Reduction over both pairs |
|---|---:|---:|---:|---:|---:|
| ArtichokeLoading | 20.28 | 10.59 | 9.98 | 20.94 | 50.1% |
| BoxFolding | 5.19 | 3.37 | 2.84 | 5.97 | 44.4% |
| BoxPacking | 10.35 | 3.94 | 3.30 | 12.10 | 67.8% |
| CamshaftTending | 24.92 | 7.50 | 8.63 | 26.77 | 68.8% |
| ScrewSorting | 18.58 | 5.48 | 6.58 | 15.00 | 64.1% |
| All tasks | 79.33 | 30.89 | 31.32 | 80.78 | 61.1% |

Reduction equals one minus total parallel time divided by total serial
time. Use one worker to measure latency or limit memory use.

## One scripted expert at a time

On seed 0 we timed controller reset, action computation and environment
stepping. We excluded environment creation and reset, rendering and
hashing. Actions, commanded positions, states, actuator controls, rewards,
termination flags and events had matching SHA-256 digests across revisions.

| Task | Ticks | Original (s) | Combined (s) |
|---|---:|---:|---:|
| ArtichokeLoading | 2,400 | 246.06 | 177.64 |
| BoxFolding | 800 | 5.14 | 1.44 |
| BoxPacking | 2,787 | 23.07 | 7.64 |
| CamshaftTending | 1,300 | 22.70 | 5.34 |
| ScrewSorting | 3,600 | 46.63 | 18.17 |
| All tasks | 10,887 | 343.60 | 210.24 |

The observed reduction was 38.8% in a single pass with different CPU
cores and overlapping jobs. Repeat on the same idle core before drawing
conclusions about individual tasks. The batch and expert tests use
different workloads.

## Single-environment comparison

At revision `249a14a` we replayed the same 150 seed 0 expert commands
per task three times per backend, MuJoCo first. Each repeat reset the
environment and warmed up for 30 ticks before timing 120 ticks at 20 Hz.
The [raw timings](solver-comparison.csv) report setup, reset and p95 step
latency separately. The medians below include IK, physics, task logic,
observations and final synchronization. They exclude setup, reset,
rendering and expert computation.

| Task | Robot | MuJoCo wall s | Steel wall s | Steel time / MuJoCo time |
|---|---|---:|---:|---:|
| ArtichokeLoading-v0 | YAM | 0.362 | 2.431 | 6.7× |
| BoxFolding-v0 | ALOHA | 0.107 | 7.323 | 68.5× |
| BoxPacking-v0 | YAM | 0.214 | 3.815 | 17.9× |
| CamshaftTending-v0 | YAM | 0.330 | 3.330 | 10.1× |
| ScrewSorting-v0 | YAM | 0.213 | 1.847 | 8.7× |

The five medians sum to 1.225 s for MuJoCo and 18.745 s for Steel.
Another CUDA workload shared the RTX 5060 Laptop GPU running Warp 1.20.0.
The six-second excerpts cannot establish multi-environment scaling,
solver equivalence or task success. See [contact and replay checks](../validation/demos.md)
for the limitations of each backend.

## Reproduce

For current measurements, run `python -m deploybench.analysis.timing_table`
with the desired task and robot on an idle host. The [CPU comparison script](reproduce.py)
also supports `serial DIR`, `parallel DIR`, `compare BEFORE AFTER` and
`expert TASK`. Use separate output paths.

<details>
<summary>Reconstruct the two historical CPU revisions</summary>

Run in Bash at the repository root with the [MuJoCo dependencies](../guide/setup.md)
and cached robot models. This recipe requires the original Git history and
uses a temporary index. Adjust the CPU IDs to the machine.

```bash
set -euo pipefail
tmp=$(mktemp -d)
base=1ecccd4
mkdir "$tmp/before" "$tmp/after"
git archive "$base" deploybench | tar x -C "$tmp/before"
(
  export GIT_INDEX_FILE="$tmp/index"
  git read-tree "$base"
  for rev in e49cbd8 27d6e5f 8066351 ad187b0 e6c84cf b0c8e1e fef6801 c70cf68 5d47f0a ba23f55 eee65d4; do
    git diff --binary "$base" "$rev" | git apply --cached --3way
  done
  git archive "$(git write-tree)" deploybench | tar x -C "$tmp/after"
)

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl
script=docs/performance/reproduce.py
for order in "before after" "after before"; do
  pair=$(mktemp -d)
  for version in $order; do
    mode=serial
    if [ "$version" = after ]; then mode=parallel; fi
    PYTHONPATH="$tmp/$version" taskset -c 0-3 python "$script" "$mode" "$pair/$version"
  done
  PYTHONPATH="$tmp/after" python "$script" compare "$pair/before" "$pair/after"
done

for version in before after; do
  for task in ArtichokeLoading BoxFolding BoxPacking CamshaftTending ScrewSorting; do
    PYTHONPATH="$tmp/$version" taskset -c 5 python "$script" expert "$task-v0" >> "$tmp/$version.txt"
  done
done
# Compare task, control count and digest, leaving elapsed time out.
diff <(cut -d' ' -f1,2,4 "$tmp/before.txt") <(cut -d' ' -f1,2,4 "$tmp/after.txt")
```

</details>
