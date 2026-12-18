# Simulation

Start with the [quickstart](index.md#quickstart). Use `deploybench list` to see
task IDs and `deploybench info BoxPacking-v0` to check available robots and solvers.

## Choose a solver

A **physics solver** advances time, moves the robot and computes contacts.
Both backends load the same workcell.

| Backend | Hardware | Choose it for |
|---|---|---|
| MuJoCo | CPU | First runs, debugging and reference measurements |
| Newton Steel | NVIDIA GPU with CUDA | Testing GPU physics and collecting many episodes in parallel |

A **renderer** turns a simulated state into camera images. During collection,
`--backend` selects physics and `--renderer` selects MuJoCo or batched MJWarp
(with the `mjwarp` extra).
You can run physics on the CPU and render on a GPU.

[Add a simulator](contributing.md#add-a-simulator) · [Collect data](collection.md)

=== "MuJoCo"

    Use the quickstart environment. Override the default robot with `--robot`.

    ```bash
    deploybench run BoxPacking-v0 --development --backend mujoco \
      --robot franka_fr3_duo_robotiq2f85 --controller hold \
      --seconds 1 --seed 0 --out runs/fr3
    deploybench verify runs/fr3
    ```

=== "Newton Steel"

    Use Linux and a driver supporting CUDA 13 for the default Warp wheel.
    The `steel` extra includes MuJoCo. Keep solver outputs separate.

    ```bash
    uv sync --locked --python 3.12 --extra steel --extra gym \
      --extra viz --extra experiments --extra dev
    deploybench run BoxPacking-v0 --development --backend steel \
      --controller hold --seed 0 --seconds 1 --out runs/steel-box
    deploybench verify runs/steel-box
    ```

## Tasks and robots

Select a task name for its technical specification. The first robot is the
development default. [YAM-5](evaluation.md#work-orders) uses bimanual YAM for all five tasks.

| Task | What the robot does | Robots |
|---|---|---|
| [ArtichokeLoading-v0](https://github.com/robotdeploybench/deploybench/blob/main/deploybench/tasks/artichoke/README.md) | Seat heads stem down in a rotating peeler | YAM |
| [BoxFolding-v0](https://github.com/robotdeploybench/deploybench/blob/main/deploybench/tasks/box_folding/README.md) | Fold a mailer on a bench or jig | ALOHA, YAM |
| [BoxPacking-v0](https://github.com/robotdeploybench/deploybench/blob/main/deploybench/tasks/box_packing/README.md) | Pack products into a carton | YAM, FR3 Duo, UR5e pair |
| [CamshaftTending-v0](https://github.com/robotdeploybench/deploybench/blob/main/deploybench/tasks/camshaft/README.md) | Move shafts from racks onto a conveyor | YAM, Panda pair, KUKA pair |
| [ScrewSorting-v0](https://github.com/robotdeploybench/deploybench/blob/main/deploybench/tasks/screw_sorting/README.md) | Sort screws into three bins by length | YAM |

## Cameras and replay

Policies can request the overhead and two wrist cameras. The expert also reads
privileged simulator state. Use [LeRobot collection](collection.md) for training data.

??? example "Compare workcell views"

    [Loading](assets/artichoke-loading.webp) · [Folding](assets/box-folding.webp) ·
    [Packing](assets/box-packing.webp) · [Tending](assets/camshaft-tending.webp) ·
    [Sorting](assets/screw-sorting.webp) · [Before and after reset](assets/asset-look-comparison.webp)

    Reproduce the reset check with `MUJOCO_GL=egl python -m deploybench.analysis.visual_qa --out runs/visual-qa --seed 0`.

Add `--extra viz` to the installation command. On a headless host with EGL, record and replay a five-second demonstration.

```bash
export MUJOCO_GL=egl
python -m deploybench.demonstrations.record_demos BoxPacking-v0 \
  --out runs/demos/packing --seconds 5
deploybench verify runs/demos/packing/seed00000
python -m deploybench.demonstrations.replay_demos \
  runs/demos/packing/seed00000 --out runs/replay/packing
```

Verification recomputes metrics from events. Replay executes the recorded
actions on the same solver. Keep logs, videos and recordings under `runs/`.

## Docker

For a CPU-only MuJoCo environment, mount a persistent robot cache and a
writable output directory. Run from the repository root.

```bash
docker build -t deploybench-local .
docker run --rm deploybench-local assets --check
mkdir -p runs/container
docker run --rm -v deploybench-models:/cache -v "$PWD/runs/container:/work" \
  deploybench-local run BoxPacking-v0 --development \
  --controller hold --seed 0 --seconds 1 --out smoke
docker run --rm -v "$PWD/runs/container:/work:ro" deploybench-local verify smoke
```

## Inspect a development cycle

Check contacts and joint limits at each physics step. For performance comparisons,
match seeds, actions, solver and hardware before comparing timings with the
[reproduction tool](https://github.com/robotdeploybench/deploybench/blob/main/tools/performance/reproduce.py).

```bash
out=runs/audit
python -m deploybench.evaluation.audit_cycle BoxPacking-v0 \
  --robot franka_fr3_duo_robotiq2f85 --backend mujoco \
  --seed 0 --seconds 200 --out "$out"
deploybench verify "$out"
python -m deploybench.evaluation.review_contacts --strict "$out"
```
