# MolmoAct2 on simulated YAM arms

`deploybench molmoact2` runs [allenai/MolmoAct2](https://huggingface.co/allenai/MolmoAct2)
locally. This post-trained foundation model uses the continuous flow-matching
action expert. Ai2 recommends adapting it to the target setup. A verified
session confirms that the event log agrees with the summary. Check task
metrics separately to assess performance.

## Install and download

From a Linux checkout with an NVIDIA GPU, use Python 3.12 and allow about
22 GB on disk for the model. FP32 inference fits on one 48 GB RTX A6000.
The first run downloads the snapshot automatically. To fetch it ahead of time,
run the following commands.

```bash
uv sync --locked --python 3.12 --extra molmoact2
source .venv/bin/activate
hf download allenai/MolmoAct2 --revision e432d85f6e039edca44afb93c262f3084ab72a9c
```

The [loader](../../../deploybench/policies/molmoact2/model.py) executes the
checkpoint's custom Transformers code at this pinned revision. Hugging Face
stores the snapshot under `~/.cache/huggingface/hub` by default. Set
`HF_HOME` before download and inference to relocate the cache. With the
snapshot cached, set `HF_HUB_OFFLINE=1` to disable Hugging Face network calls.
The simulator also downloads the Menagerie YAM assets on first use.

## Run a session

```bash
MUJOCO_GL=egl deploybench molmoact2 --task BoxPacking-v0 --robot i2rt_yam_bimanual \
  --device cuda:0 --seed 0 --seconds 1 --horizon 10 --no-nvidia \
  --prompt "Pack the boxes into the open carton." --out runs/molmo-pack
deploybench verify runs/molmo-pack
```

Use a fresh output directory for each run. Choose `--device cuda:1` for the
second GPU. `--no-nvidia` skips the PRIME graphics probe and leaves CUDA
inference enabled. On a desktop, omit `MUJOCO_GL=egl` and add
`--viewer --camera-preview`. Add `--video-camera top` to record video.
Without `--seconds`, press Ctrl+C to finish.

All five tasks support `i2rt_yam_bimanual`, the default for this command.
Change the task, prompt and output directory together.

| Task | Example prompt |
|---|---|
| ArtichokeLoading-v0 | Load the artichokes. |
| BoxFolding-v0 | Fold the box. |
| BoxPacking-v0 | Pack the boxes into the open carton. |
| CamshaftTending-v0 | Load the camshaft into the machine. |
| ScrewSorting-v0 | Sort the screws. |

## Record episodes on a headless server

```bash
deploybench molmoact2 --task BoxPacking-v0 --prompt "Pack the boxes into the open carton." \
  --seconds 30 --episodes 3 --seed 0 --save-video --out runs/molmo-recordings
```

`--save-video` records the top camera at 10 fps. Use `--save-video all` for
a single video with the top, left wrist and right wrist views side by side.
With both windows disabled (the default), recording selects offscreen EGL
unless you already set `MUJOCO_GL`. The model loads once. Each episode
gets a fresh simulator and the next seed, starting at `--seed`.

Each recording goes in a unique `<task>-seed-<seed>-<suffix>/` directory
under `--out` alongside its `manifest.json`, `events.jsonl` and `summary.json`.
Open `video.mp4` after the episode finishes. Multiple episodes require
`--seconds` per episode. Ctrl+C ends the batch and closes the current video.
For a single named view directly under `--out`, use `--video-camera top`
with `MUJOCO_GL=egl` on a headless server.

## Observation and timing

Each query includes the prompt, three 640 × 360 RGB views in overhead, left
wrist and right wrist order, and 14 measured values. Each arm contributes
six joint angles in radians and its gripper opening (0 closed, 1 open),
left arm first. The [controller](../../../deploybench/policies/molmoact2/controller.py)
uses `yam_dual_molmoact2` statistics from the checkpoint.

The simulator pauses during inference. The shared [YAM adapter](../../../deploybench/embodiments/yam.py)
interpolates 30 absolute targets at 30 Hz into 20 control ticks at 20 Hz,
preserves the endpoint and converts gripper openings to signed closure.
The default `--horizon 10` executes half a simulated second before requesting
a new prediction. Choose 1–20 ticks. The session prints chunk and executed
row counts and records the prompt, revision and settings in `manifest.json`.

## Newton Steel on CUDA

Include `--extra steel` in the install command and add `--backend steel` to
the session. If Warp reports that it needs a CUDA 13 driver on Linux x86-64
with a CUDA 12.8 driver, install NVIDIA's CUDA 12 build after syncing.

```bash
uv pip install 'https://github.com/NVIDIA/warp/releases/download/v1.20.0/warp_lang-1.20.0%2Bcu12-py3-none-manylinux_2_28_x86_64.whl'
```

Use the activated environment's `deploybench` directly. A fresh sync may
restore the default Warp build.
