# Robots and physics

Use this page to check mounts, reproduce a scripted cycle and audit scoring.
The measurements use development seeds and privileged controllers.
The [preview](../experiment.md) has separate workloads and acceptance criteria.

## Robot and solver checks

### Current mounts

| Task | Default robot | Other supported mounts |
|---|---|---|
| Artichoke loading | YAM | — |
| Box packing | YAM | FR3 Duo, UR5e pair |
| Screw sorting | YAM | — |
| Camshaft tending | YAM | Panda pair, KUKA iiwa 14 pair |
| Box folding | ALOHA | YAM on the bare bench and with the jig |

Run `deploybench info BoxPacking-v0` to see available robot IDs. The
[catalog](../../deploybench/embodiments/catalog.py) defines the mounts and
the [source manifest](../source_manifest.yaml) pins the Menagerie models.
Only ALOHA supports the video expert. The [YAM folding expert](../tasks/box-folding.md#yam-bare-bench)
hands over the blank on the bare bench between bases 0.90 m apart. The
[jig setup](../tasks/box-folding.md#tool-assisted-setup-level-jig) places the YAM bases 1.02 m apart.

### Two additional mounts

The UR5e bases sit 610 mm apart on a shared plate. The iiwa bases face
each other across 1.08 m. Both pairs use Robotiq 2F-85 grippers. The iiwa
expert applies 3 mm of preload per pad. The UR5e approach speed varies by solver.

| Seed 0 development run | MuJoCo | Steel |
|---|---|---|
| UR5e packing, 210 s cap | 48/48 at 157.35 s, 48 picks | 48/48 at 185.65 s, 50 picks, one spill and one replenishment |
| KUKA tending, 65 s | 4/5 judged carriers loaded | 4/5 judged carriers loaded |

Both line runs missed the carrier at 45.07 s. All four summaries matched the
logs. In MuJoCo, only pad-to-workpiece pairs involved a robot over 31,480
packing and 13,000 tending steps. The archived Steel runs lack the same full contact audit.

### Backend checks

Install the relevant extras from the [setup guide](../guide/setup.md). Run
the [matrix](../../tests/integration/test_backend_matrix.py) on Linux.
The second command requires the Steel extra and a CUDA host.

```bash
MUJOCO_GL=egl python -m pytest -q tests/integration/test_robot_cards_hold_matrix.py tests/integration/test_backend_matrix.py
MUJOCO_GL=egl DEPLOYBENCH_TEST_STEEL=1 python -m pytest -q tests/integration/test_backend_matrix.py -k steel
```

The matrix checks seeded resets, finite states during holds, camera output,
recording, same-backend replay and Gymnasium spaces. MuJoCo renders both
backends. Short holds cannot establish cycle success. The [earlier IK and
hold records](../evidence/compatibility.json) cover different mounts.

## Franka development cycles

The FR3 Duo uses the Spine at a fixed height. The opposing Panda bases
are 0.92 m apart. The [MuJoCo records](../evidence/franka-development.json)
use the development windows below and pause during controller computation.

| Controller | Development seeds | Session | Result |
|---|---|---|---|
| FR3 Duo packing 0.7 | 0–9 | 200 s cap | 48/48 boxes on each seed, 140.6–144.7 s |
| Panda pair tending 2.4 | 0–9 | 65 s | 5/5 judged carriers on each seed |
| Panda pair tending 2.4 | 0 | 600 s | 65/72 judged carriers, 12 refills |

All 21 logs verified. Across 534,840 steps, the only robot contacts
were between pads and workpieces. The 600 s window includes the short seed 0 run.
Only the 600 s run was replayed. Its peak pad force reached 109.56 N. The smallest joint margin on the
short line checks was 0.145% of joint range. These values lack hardware calibration.

On Steel, seed 0 checks covered only two boxes in 8 s and the first
judged carrier in 31 s. The [earlier paired audits](../evidence/franka-cycles.json)
used different controllers and local edits. Reproducing those exact builds
requires more than their commit IDs. See the [demo archive](demos.md) for
solver-specific failures.

## Inspect a development cycle

Use a fresh directory for each task, robot, backend and seed.

```bash
export MUJOCO_GL=egl
out=runs/fr3-packing
python -m deploybench.evaluation.audit_cycle BoxPacking-v0 --robot franka_fr3_duo_robotiq2f85 \
  --backend mujoco --seed 0 --seconds 200 --out "$out"
deploybench verify "$out"
python -m deploybench.evaluation.review_contacts --strict "$out"
```

The recorder saves exact actions in `demo.npz` and compares replay arrays
and events in a fresh session. A failed grasp can replay exactly. Check
the task events separately. Use `--hold` for a stationary control or
`--poses` for 10 Hz poses and visibility.

### Review a saved cycle

Contact counts in `stats.json` give the number of physics steps with a body
pair after reset. First and last times can span gaps. Strict review flags
replay discrepancies, inter-arm contacts and contacts outside fingers or
pads. It leaves scores unchanged. Check force and overlap on both solvers even
when contacts pass. New Steel audits report per-point resultant force from solved
impulses divided by the timestep and penetration from pre-step contact witnesses
including collision margins. These are solver estimates, not calibrated loads.
Older archives contain pairs only. A negative joint margin
indicates a soft-limit excursion.

### Negative controls and thin surfaces

The [YAM-5 checks](../experiment.md#offline-validation) use finite orders and
the YAM mount throughout. The audit below uses native tasks and reference mounts.

```bash
python -m deploybench.evaluation.audit_integrity --seed 100 --seconds 30 \
  --probes idle random random_task sweep collide thrash hold hold_tilt hold_edge hold_high tunnel \
  --json runs/integrity.json
```

On the reference mounts, [34 applicable controls](../evidence/integrity.json)
earned zero accidental credits. Sixteen combinations did not apply. The
separate free-part probe found crossings of the 3 mm sorting bin wall at
1 m/s and 4 mm carton base at 4 m/s. It cannot distinguish numerical
tunnelling from compliant penetration. Review high-speed contacts manually.

Add `--backend steel` to audit Newton on CUDA. The JSON records the solver
for both the session controls and the thin-surface probes. These probes
read integrated free-joint positions at every substep. On Steel at 2.5 ms,
seed 100, the sorting screw first crossed the 3 mm bin back wall at 2 m/s.
It did not cross the other three sampled fixtures up to 16 m/s. This
diagnostic launches isolated parts and does not measure policy performance.

## Development sensitivity checks

```bash
MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m deploybench.analysis.sensitivity --out runs/sensitivity-dev
```

MuJoCo 4.0.1, seed 0, default mounts, bare folding bench and 20 Hz control.
Each cell gives **useful units / peak single-contact normal force (N)**.
The friction variants scale sliding friction globally before settling.
The half-step variant changes integration from 5 to 2.5 ms.

| Task and useful unit | Time (s) | Reference | Friction ×0.8 | Friction ×1.2 | Half step |
|---|---:|---:|---:|---:|---:|
| ArtichokeLoading-v0 · loaded holes | 14 | 1 / 37.25 | 1 / 316.63 | 1 / 22.55 | 1 / 27.46 |
| BoxFolding-v0 · retained open cartons | 36 | 1 / 14.23 | 1 / 14.08 | 1 / 15.93 | 1 / 16.41 |
| BoxPacking-v0 · net packed boxes | 16 | 5 / 20.01 | 5 / 9.54 | 5 / 39.41 | 5 / 6.26 |
| CamshaftTending-v0 · loaded slats | 42 | 2 / 21.63 | 2 / 16.27 | 2 / 15.85 | 2 / 13.42 |
| ScrewSorting-v0 · correct screws | 22 | 4 / 20.54 | 3 / 20.83 | 4 / 21.87 | 4 / 25.88 |

All 20 runs passed the clock checks. At lower friction the peeler pad
struck the frame at 8.41 s. Its peak repeated with the same event digest
even though unit counts stayed constant. Sorting left one judged screw
in a wrong bin with 11 still unjudged. These short windows cannot establish
full-batch outcomes, convergence or robustness across seeds.

## Newton Steel on CUDA

### Select the evaluation solver

For `deploybench evaluate`, set the top-level YAML field `backend: steel` in
a separate copy of the settings file. The default is `mujoco`. The nested
`inference.backend` only selects the solver for native policy sweeps.
Use a separate output and report directory per solver. The plan pins each
condition, including offline controls and expert sessions, to its solver.
Steel reset checks include the Newton coordinates, collision groups, gravity
flags and joint limits. A scored report requires successful matched references
and rejects mixed solvers. A short replay alone does not validate an expert.

### CUDA regression suite

The Steel workflow (`.github/workflows/steel.yml`) runs nightly or manually
on the default branch when the repository variable `DEPLOYBENCH_STEEL_RUNNER`
is `1`. It requires an isolated Linux x64 runner labeled `cuda` with NVIDIA
drivers and EGL. A skipped workflow provides no CUDA evidence. To run locally,
install the locked `steel`, `gym`, `dev` and `viz` extras and use the same pytest
commands with `MUJOCO_GL=egl` and `DEPLOYBENCH_TEST_STEEL=1`.

### Replicated worlds

`tests/integration/test_steel_batch.py` checks that batched episodes equal the
single-world backend exactly, including staggered resets and different world counts.
It also covers masked resets, row overflow, failed episodes and cancellation. See the
[correctness and throughput results](../performance/steel-worlds.md). Batched worlds
serve demonstration collection only. `deploybench evaluate` keeps one world per session.

### Full Steel orders

The manual workflow has an additional `orders` switch. This runs all five
finite YAM orders with the privileged expert on ten public development seeds
each, followed by an offline evaluation on seed 0. Run both checks locally
with the following command.

```bash
MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DEPLOYBENCH_STEEL_ORDERS=1 \
  uv run --no-sync pytest -q -s --basetemp="$(mktemp -d)" tests/integration/test_steel_orders.py
```

Allow several hours on a single laptop GPU. Each case checks stock, records
the order with substep contact and joint audits, verifies the log and replays
the executed controls in a fresh solver. It requires exact array, event and
order agreement, the entire target, no inter-arm contacts and no through-board
penetration. The jig allows housing contact with the lid and inner leaves.
Zero-force, zero-depth proximity pairs remain visible for review.
Each case leaves a `stats.json` next to the source and replay in the pytest
temporary directory. These runs measure simulation and scripted controls.
They use no model weights, provider calls or reserved evaluation seeds.

Use `-k test_steel_reference_order` to run only the 50 audited orders.
Use `-k test_steel_offline_protocol` for the offline batch alone. It runs
24 negative controls of 60 simulated seconds each, checks their hashes,
records five expert references with three camera views and verifies the
recordings and replay. Resuming the batch must reuse every reference
and leave all model episodes pending.

### Steel development results

The scripted YAM expert completed all 50 finite orders on Linux x86-64
with an RTX 5060 Laptop GPU, Python 3.12.3, MuJoCo 4.0.1, the pinned Newton
1.9.0.dev0 fork and Warp 1.20.0. Each task used seeds 0, 1, 3, 8, 9 and
100–104. These are development cases used to tune and retest the controllers.
The checks ran incrementally during development with local edits. They do
not measure generalization to unseen seeds or the performance of learned policies.

| YAM work order | Accepted units | Exact replays | Simulated seconds per order | Peak depth (mm) | Peak force (N) |
|---|---:|---:|---:|---:|---:|
| Artichoke loading | 100/100 | 10/10 | 80.35–86.95 | 1.501 | 173.10 |
| Box packing | 120/120 | 10/10 | 46.70–46.85 | 0.302 | 4.76 |
| Screw sorting | 90/90 | 10/10 | 49.20–85.65 | 2.899 | 242.40 |
| Camshaft tending | 100/100 | 10/10 | 101.10 | 0.337 | 17.59 |
| Box folding | 10/10 | 10/10 | 32.05–35.10 | 1.156 | 54.60 |

The seed 0 offline batch also verified 3,420 frames across five references,
including exact replay and resume. The 24 negative controls produced zero
success events over 1,440 simulated seconds.

The 50 order audits covered 792,760 physics steps before replay. No two arms
touched and no through-board penetration event occurred. The largest
soft-limit excursion was 0.0465% of joint range.
Depth and force are independent maxima over robot contact points. In sorting,
the peak force came from pad contact with the carton on seed 1. The largest
overlap involved a pad and screw on seed 0. These solver estimates lack
hardware calibration. See the [thin-wall probe](#negative-controls-and-thin-surfaces).

Replay agreement applies to the tested host and software stack. Keep
MuJoCo and Steel results separate. The solver models rolling and torsional
resistance on free parts. Articulated contacts use sliding friction on
these mounts. The other mounts have [short compatibility checks](#backend-checks)
with separate evidence for selected cycles.
