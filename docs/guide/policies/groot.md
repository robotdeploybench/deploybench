# NVIDIA GR00T N1.7-3B on simulated YAM arms

`deploybench groot` runs [NVIDIA's base checkpoint](https://huggingface.co/nvidia/GR00T-N1.7-3B)
through [Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T). DeployBench
starts a local Python worker on one CUDA GPU and reuses the model across
episodes. The standalone command uses the pretrained XDOF interface as an
approximation for bimanual YAM. The evaluation registry has its own fine-tune.

## Install

Use Linux, an NVIDIA GPU and Python 3.12. The tested GPU was an RTX A6000.
Install FFmpeg 4–7 for Isaac's TorchCodec dependency. From the DeployBench
root, create separate environments to keep simulator and model dependencies
isolated. Skip the clone and subshell if you already have Isaac installed.

```bash
uv sync --locked --python 3.12 --extra groot
git clone https://github.com/NVIDIA/Isaac-GR00T.git ../frameworks/Isaac-GR00T
(
  cd ../frameworks/Isaac-GR00T
  git checkout 83485ee431d67abd90f3d7032e917df368bef05f
  uv sync --locked --python 3.12
)
source .venv/bin/activate
deploybench groot --help
```

By default the worker uses `../frameworks/Isaac-GR00T/.venv/bin/python`
relative to the current directory. Set `GROOT_PYTHON` or pass
`--groot-python /path/to/Isaac-GR00T/.venv/bin/python` to override it.
To keep other policies installed include their extras in the same DeployBench
sync command, for example `--extra groot --extra pi05 --extra molmoact2`.

## Record and review

```bash
deploybench groot --task BoxPacking-v0 --robot i2rt_yam_bimanual \
  --device cuda:0 --seed 0 --seconds 15 --episodes 2 --horizon 10 \
  --prompt "Pack the boxes into the open carton." --save-video all --out runs/groot

for episode in runs/groot/*/; do
  deploybench verify "$episode"
  echo "$episode"
  cat "$episode/summary.json"
done
```

Open each `video.mp4` in a video player. Each episode gets a unique
subdirectory with its video, `manifest.json` (prompt, model revision, seed
and controller settings), `events.jsonl` and `summary.json`. Verification
checks that the summary matches the events. Check `counts.picked` and
`counts.packed` separately to measure task performance. In a 15-second
seed 0 test the base model moved both arms and packed zero boxes.

## Watch live

On a desktop, open the MuJoCo viewer and the model's three RGB inputs together.
The command below also records the overhead view. Stop with Ctrl+C.

```bash
deploybench groot --viewer --camera-preview --save-video \
  --prompt "Pick up a green box with the left arm." --out runs/groot-live
```

| Option | Behavior |
|---|---|
| `--prompt`, `--out` | Required instruction and output path. |
| `--task`, `--robot` | Default BoxPacking-v0. Requires i2rt_yam_bimanual and all three cameras. |
| `--backend` | MuJoCo by default. Steel requires the additional `steel` extra. |
| `--seconds`, `--episodes`, `--seed` | Simulated seconds per episode. One episode by default, starting at seed 0. Batches require a duration and increment the seed each time. |
| `--save-video [top\|all]` | Record at 10 fps. Default top view or a single MP4 with top, left and right wrist views. |
| `--video-camera NAME` | Record one named camera, mutually exclusive with `--save-video`. For a single episode without `--save-video`, use a fresh directory as `--out` directly. |
| `--device cuda:N` | Select an inference GPU within `CUDA_VISIBLE_DEVICES`. Default cuda:0. |
| `--nvidia`, `--no-nvidia` | Control NVIDIA PRIME probing for interactive graphics. Without windows the command selects EGL unless `MUJOCO_GL` is set. |
| `--horizon` | Execute 1–27 control ticks per prediction. Default 10 ticks, or half a simulated second. |

## Weights and cache

The first run downloads GR00T and Cosmos-Reason2-2B resources to the Hugging
Face cache. Set `HF_HOME` before launch to change its location. After the first
successful run, `--offline` loads model resources from local files only. The
simulator caches Menagerie assets separately.

The default `--checkpoint nvidia/GR00T-N1.7-3B` uses revision
`373d34e2723d928870157d07dc216a19a624b5bb`. Use `--revision` to select a Hub
commit or tag. Other Hub IDs use their default branch unless pinned. A local
checkpoint directory must contain the model and processor files and uses
revision `local`. Custom checkpoints must support the same XDOF layout.

## Observation and control

The [controller](../../../deploybench/policies/groot/controller.py) supplies
320 × 240 RGB images from the top and both wrists, measured joint positions,
gripper openings, wrist poses and the instruction. It assumes 30 Hz for XDOF.
Video offsets −30 and 0 correspond to one second of history at 20 simulation
ticks per second. The oldest available frame fills missing history at startup.

The checkpoint has empty absolute wrist statistics. The worker recovers
each wrist's nine channels from the relative statistics in memory before
Isaac decodes the actions. Cached weights stay unchanged. The controller
selects the six joint targets and gripper opening per arm, resamples the
40 predicted rows to 27 ticks and replans after the selected horizon.
Simulation pauses during inference. Camera placement, wrist coordinates
and joint conventions can affect transfer to YAM.
