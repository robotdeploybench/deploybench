# Batched Steel collection

One Steel solver can run up to 128 independent stations per GPU with the same
experts and judges. This is 29 to 59 times faster than one Steel world on the
tested RTX 4090. Native MuJoCo workers are still 3 to 6 times faster on
the same host. One renderer is slower than either simulator.

**Recommendation.** Use MuJoCo workers for the fastest collection. Use batched
Steel when the demonstrations must come from Steel contact physics.

## How it works

Each episode runs in a lane with its own MuJoCo mirror, task clock, judge, expert
and IK. Physics steps accumulate until the task reads or writes simulator state.
When every active lane waits, the engine advances all worlds by the shortest
request. One process owns the GPU and worker processes host the lanes.

A lane resets its world with a masked state write and a masked solver reset. An
idle world loses its contacts and gravity. The engine checks the constraint flags
after every batch of steps and once more before it accepts an episode.

## Correctness

The comparison uses exact equality, so it needs no tolerances.

| Check | Result |
|---|---|
| Batched worlds against the single-world backend | Equal positions, velocities, actions and events for six configurations, with unequal episode lengths and repeated seeds on different lanes |
| 32, 64 and 128 worlds | Equal digests for 128 episodes of 20 s per configuration on each lab GPU |
| 32 and 64 worlds over full orders | Equal digests for 64 Box Packing orders, 370,502 transitions |
| Masked reset beside a world in contact | Neighbors unchanged. The reset world matches a fresh one |
| CUDA graphs against eager steps | Equal |
| Forced row overflow | Reported for the affected world only |
| Dropped contacts or rows, non-finite states | None in any benchmark |

Box Folding without the jig needs one clarification. Newton selects a different
narrow-phase kernel when a scene has few shape pairs. A single folding world falls
below that limit, and its contacts differ by about 2e-7 from those of two or more
worlds. Later contacts amplify the difference. The test selects the same kernel on
both sides and then finds exact equality. The collector always allocates at least
two worlds, so `--worlds` never changes a trajectory.

Trajectories differ between GPU models. MuJoCo trajectories also differ between
the tested CPUs. Each Steel episode records its GPU.

### Artichoke Loading

This expert predicts each transfer in a private world. The engine keeps a second batch
for those worlds. When a lane starts to plan, the engine parks a copy of its live world
and restores it for the next live step, so its neighbors continue. Newton's public state
omits static friction anchors, so copies also merge that history for the selected world.
Actions, states and events equal the single-world planner over 12 s, with replanning.

On the A6000, 16 worlds and 12 processes ran 64 episodes of 10 s at 20.4 transitions per
second. One world reached 6.5 on four of those episodes. Each case ran once. Planning
overlapped ten times, but live steps only twice, since each lane resumes at a different
moment. Summed host memory peaked at 24 GiB, so fewer worlds fit than in other tasks.

## Closed-loop throughput

Transitions per second at 30 Hz, with experts, IK and judges but without cameras.
Each MuJoCo and batched value is the median of three runs over 128 episodes of
20 s, seeds 100 to 227. The single world ran four of those episodes once. The
range of the three runs stayed within 4%, except 16 MuJoCo workers on Screw Sorting
with the A6000 host (2,773 to 3,888). Both hosts have 32 CPU threads.

| RTX 4090 host | Steel, 1 world | 32 | 64 | 128 | MuJoCo, 16 workers | 32 workers |
|---|---:|---:|---:|---:|---:|---:|
| Box Packing | 45 | 1,096 | 1,763 | 2,607 | 11,244 | 13,007 |
| Screw Sorting | 24 | 427 | 656 | 956 | 5,024 | 4,154 |
| Camshaft Tending | 44 | 818 | 1,111 | 1,262 | 6,606 | 7,953 |
| Box Folding with jig | 49 | 1,168 | 1,858 | 2,726 | 8,868 | 10,863 |
| Box Folding | 47 | 1,157 | 1,857 | 2,776 | 7,107 | 8,662 |

| RTX A6000 host | Steel, 1 world | 32 | 64 | 128 | MuJoCo, 16 workers | 32 workers |
|---|---:|---:|---:|---:|---:|---:|
| Box Packing | 32 | 737 | 1,161 | 1,740 | 7,670 | 11,265 |
| Screw Sorting | 17 | 326 | 493 | 686 | 2,780 | 3,339 |
| Camshaft Tending | 30 | 419 | 591 | 876 | 4,930 | 6,818 |
| Box Folding with jig | 35 | 851 | 1,412 | 2,035 | 6,390 | 9,431 |
| Box Folding | 33 | 842 | 1,422 | 2,105 | 5,020 | 7,631 |

An RTX 5060 Laptop GPU (8 GiB) ran every configuration with four CPU processes. Other
work shared the machine and each case ran once. Box Packing used 64 episodes of 20 s
and the other tasks 32 episodes of 10 s.

| RTX 5060 Laptop | Steel, 1 world | 16 worlds | 64 worlds | MuJoCo, 4 workers |
|---|---:|---:|---:|---:|
| Box Packing | 44 | 448 | 740 | 2,107 |
| Screw Sorting | 22 | 246 | | |
| Camshaft Tending | 40 | 262 | | |
| Box Folding with jig | 43 | 390 | | |
| Box Folding | 47 | 443 | | 1,378 |

128 worlds used 2.1 to 3.0 GiB of device memory, and 9.2 GiB on Camshaft Tending.
Summed resident host memory stayed at 11 to 24 GiB with 16 processes.

## Where time goes

A Box Packing step costs 2.8 ms with one world and 3.8 ms with 128 on the RTX 4090.
About three quarters of a step on the A6000 is the serial Gauss-Seidel sweep over
the constraint rows of each world. More worlds share that cost, but a single world
cannot run faster. With 512 worlds and no experts, physics alone reached 316 times
real time on Box Packing, 198 on Screw Sorting, 113 on Camshaft Tending, 387 on
Box Folding with jig and 555 on Box Folding. MuJoCo with 32 workers reached 434
on Box Packing with the experts included.

Reading states took at most 1.3% of the time on the RTX 4090. Moving observations to
the device would not help these Python experts. Work outside the physics steps, mostly
waiting for experts and IK, took 31% to 51% of the time with 128 worlds.

These options were tested on Box Packing with 64 worlds over 200 steps.

| Option | Step (ms) | Largest coordinate difference |
|---|---:|---:|
| Default | 3.22 | |
| Double buffer | 3.24 | 0 |
| Parallel streams | 3.21 | 0.00048 |
| Sleeping islands | 2.30 | 0.00056 |
| Colored sweep with propagated contacts | 1.70 | 0.0017 |

On the A6000, smaller row capacities, the parallel tree and reused kinematics gave
no measurable gain and no difference. The last two options in the table are
faster but change the physics. They are not used. Adopting one needs new expert
validation.

## Rendering

One renderer replays saved poses for three 320 × 240 cameras on the RTX 4090.
The simulators ran 128 episodes of 2 s, with 64 worlds or 16 MuJoCo workers.
Nothing was encoded or written.

| Task | Renderer | Frames/s | Frames/s beside Steel | Steel, overlapped (s) | MuJoCo, overlapped (s) |
|---|---|---:|---:|---:|---:|
| Box Packing | EGL | 300 | 274 | 31.3 | 25.8 |
| Box Packing | MJWarp | 442 | 392 | 22.9 | 17.6 |
| Box Folding with jig | EGL | 589 | 516 | 17.3 | 13.2 |
| Box Folding with jig | MJWarp | 497 | 447 | 19.6 | 15.6 |
| Camshaft Tending | EGL | 426 | 346 | 27.5 | 18.4 |
| Camshaft Tending | MJWarp | 286 | 257 | 35.2 | 27.3 |

Overlapping Steel and rendering saved 3% to 6% over two separate passes. They
share the GPU. Collection gains more from rendering capacity than from faster physics.

Two renderer processes double EGL throughput without encoding. With LeRobot's H.264
encoder and image statistics, four processes do better. Pass `--renderers 4` to
`demos collect` if the host has enough memory. Frames per second by process count,
over saved episodes of 2 s. Encoded files were temporary and deleted at once.

| Task, GPU | 1 | 2 | 4 | 1 encoded | 2 encoded | 4 encoded |
|---|---:|---:|---:|---:|---:|---:|
| Box Packing, RTX 4090 | 301 | 454 | 457 | 247 | 410 | 452 |
| Box Packing, A6000 | 122 | 223 | 227 | 112 | 181 | 226 |
| Box Folding with jig, A6000 | 222 | 406 | 405 | 192 | 300 | 395 |
| Camshaft Tending, A6000 | 143 | 274 | 272 | 127 | 194 | 271 |

## Expert results over full orders

The same 64 seeds, 100 to 163, ran to the end of each order on the A6000 host with
64 worlds or 16 MuJoCo workers. Camshaft Tending counts judged slots over 180 s.
Every other row counts episodes.

| Task | Steel before tuning | Steel | MuJoCo |
|---|---:|---:|---:|
| Box Packing | 48/64 | 64/64 | 60/64 |
| Screw Sorting | 57/64 | 57/64 | 58/64 |
| Camshaft Tending | 1,062/1,408 | 1,223/1,408 | 1,201/1,408 |
| Box Folding with jig | 64/64 | 64/64 | 64/64 |
| Box Folding | 48/64 | 64/64 | 64/64 |

Three experts have settings for Steel demonstrations. Each was tuned on ten seeds,
mostly from this range. On the unseen seeds 300 to 309, Box Packing and Box Folding
finished 10 of 10 and Camshaft Tending loaded 195 of 220 slots. The first two slots of
each Camshaft episode pass before an arm can load them. MuJoCo demonstrations and the
evaluation experts keep their previous settings and trajectories.

## Export check

Five temporary Box Packing episodes of 4 s tested the whole path, four on the
RTX 4090 host and one on the A6000 host.

- The first run was killed after one checkpoint. No process or device memory stayed
  behind. The second run kept the encoded episode and finished the rest.
- `demos verify` decoded every frame. `demos merge` joined the two machines.
- LeRobot 0.4.4 read the result in a process that could not import DeployBench,
  MuJoCo, Newton or Warp.

## Readiness

| Configuration | Physics and experts | LeRobot export |
|---|---|---|
| Box Packing | Up to 128 worlds on RTX 4090 and A6000, 64 on RTX 5060 Laptop | Tested |
| Screw Sorting, Camshaft Tending, Box Folding with and without jig | Up to 128 worlds on RTX 4090 and A6000, 16 on RTX 5060 Laptop | Shares the tested path. Check a short sample first |
| Artichoke Loading | Equal to one world in tests with 2 to 4 lanes. Full orders are untested | Check a short sample first |

A 29-minute run of 5,120 Box Packing episodes with 128 worlds kept device memory
constant. Host memory grew from 12.84 to 12.99 GiB. Two solver processes on one GPU
split the seeds and matched a single process.

Still untested: two physical GPUs in a single host, campaigns of several hours,
and more than 128 worlds with experts.

## Reproduce

```bash
export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python docs/performance/steel_batch.py box_packing --mode steel --workers 1 --seeds 100:104
python docs/performance/steel_batch.py box_packing --mode mujoco --workers 16 --seeds 100:228 --repeat 3
python docs/performance/steel_batch.py box_packing --worlds 128 --workers 16 --seeds 100:228 --repeat 3
python docs/performance/steel_render.py box_packing --worlds 64 --workers 16
DEPLOYBENCH_TEST_STEEL=1 pytest -q tests/integration/test_steel_batch.py
```

The scripts need `psutil`. The benchmark refuses a world count that does not fit in
memory and stops itself if the host runs low. Check that nobody else is using a
shared machine first. The lab hosts used driver 580.95.05 (RTX 4090) and
575.57.08 with the CUDA 12 build of Warp 1.20.0 (A6000). The A6000 throughput runs
used an earlier revision that needed more host memory for the same trajectories.
