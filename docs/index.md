# DeployBench (Factory)

How much work can a dual-arm robot finish before a deadline? DeployBench
compares robot policies with a scripted expert across five simulated factory tasks.

[Collect data](collection.md) · [Run inference](inference.md) ·
[Choose a simulator](simulation.md#choose-a-solver) ·
[Add a simulator](contributing.md#add-a-simulator)

[![Five workcells with overhead and left wrist views](assets/cover.webp)](simulation.md#tasks-and-robots)

## Quickstart

On Linux, install Git and [uv](https://docs.astral.sh/uv/). The first run
downloads the robot into `~/.cache/deploybench`. No GPU or API key is required.

```bash
git clone https://github.com/robotdeploybench/deploybench.git
cd deploybench
uv sync --locked --python 3.12 --extra mujoco --extra experiments
source .venv/bin/activate
deploybench run BoxPacking-v0 --development --controller expert \
  --seed 0 --seconds 5 --out runs/packing
deploybench verify runs/packing
```

Expect `verified: summary matches the event log`. Five seconds exercises the
controller. The robot may need longer to pack a box. Use a fresh output directory
when repeating the example.

To watch the expert in a desktop window, run

```bash
python -m deploybench.sim.watch --task BoxPacking-v0
```

[Evaluation and metrics](evaluation.md) · [Published results and videos](https://robotdeploybench.org/)
