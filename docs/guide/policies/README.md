# Connect a policy

[Actions](#action-modes) · [Clocks](#clocks-and-action-delivery) · [Inspect Robots](#inspect-robots) · [YAM](#yam-adapter-check) · [Dream-1](#dream-1) · [MolmoAct2](molmoact2.md) · [OpenPI π0.5](pi05.md) · [GR00T N1.7](groot.md) · [LingBot](lingbot.md)

## Native model inference

Choose one model and run it from the repository root. For example, to test G0.5
for one second of simulation, run

```bash
uv run --locked --python 3.12 --extra g05 deploybench g05 --seconds 1 --prompt "Pack the boxes." --out runs/g05-test
```

For a full sweep, use `uv run --locked --python 3.12 --extra g05 deploybench eval g05`.
Replace both occurrences of `g05` with the desired model name. Add `--dry-run`
to the sweep to inspect the plan without loading weights.

| YAML | Upstream implementation | Checkpoint format |
|---|---|---|
| [g05](../../../configs/policies/g05.yaml) | [GalaxeaVLA](https://github.com/OpenGalaxea/GalaxeaVLA) via the [YAM adapter](https://github.com/RoboColosseum/robocolosseum-policy-server) | YAM continuous actions |
| [pi05](../../../configs/policies/pi05.yaml) | [OpenPI](https://github.com/Physical-Intelligence/openpi) | JAX parameters and Trossen statistics |
| [groot](../../../configs/policies/groot.yaml) | [Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T) | N1.7 with XDOF |
| [lingbot](../../../configs/policies/lingbot.yaml) | [LingBot-VLA v2](https://github.com/robbyant/lingbot-vla-v2) | Base shards with YAM normalization |
| [molmoact2](../../../configs/policies/molmoact2.yaml) | [MolmoAct2](https://github.com/allenai/molmoact2) via Transformers | Continuous actions with YAM statistics |

Edit `checkpoint` to select a compatible Hugging Face repository. The runner downloads
weights and supporting files automatically. Published defaults use known commits for
reproducibility. Other IDs use the repository's main branch. The [Dream-1 file](../../../configs/policies/dream1.yaml)
takes a remote service model ID and uses the [DreamLabs SDK](https://github.com/dreamlabs-co/dreamlabs/tree/main/dream_library).

`num_steps` controls sampling iterations per prediction. `horizon` controls the number
of simulation ticks executed from each prediction at 20 Hz. For example, setting
`horizon: 5` requests a new prediction every 0.25 simulated seconds. A CLI
`--horizon` or sweep override takes precedence over the YAML value.

The root [pyproject.toml](../../../pyproject.toml) declares the extras, GitHub sources
and worker dependencies. OpenPI and Isaac-GR00T install their own locked environments.
LingBot installs its upstream project with model-specific CUDA packages.
G0.5 uses an isolated Galaxea worker. MolmoAct2 loads the checkpoint's Transformers code.

## Custom policy

From a [Linux checkout](../setup.md), test a stationary policy with MuJoCo.
This command makes no model requests.

```bash
deploybench run BoxPacking-v0 --development --seconds 2 --out runs/policy \
  --policy deploybench.policy:Stay --camera top --latency latency_coupled --delay-ms 100
deploybench verify runs/policy
```

Pass a trusted `module:factory` to `--policy`. Its instance receives
`reset(observation)` once per session and `act(observation)` on each query.
Reset episode memory. Return one command, a scheduled chunk or `None` to
hold the servo targets. Observations contain time, robot state and requested
`observation["rgb"][camera]` frames as HWC uint8 arrays. Object state
requires the privileged `--state` option. The [adapter](../../../deploybench/policy.py)
copies inputs but runs in the same process. Keep privileged runs separate.

For a remote client, wrap `Remote(endpoint, timeout=10)` in
`Policy(..., identity="model-revision")`. Give each session a dedicated endpoint.
It receives JSON POSTs with `method` (`reset` or `act`) and `observation`.
Return `{}` for reset and an `action` of null, a vector or a chunk for act.
Transport errors fail the trial. Keep credentials and addresses out of identities.

## Action modes

Use `--control-mode` on a detached policy, or `control_mode` in the environment,
Gymnasium adapter or experiment condition. Rows follow robot card order,
left then right. Append an absolute gripper command per arm, −1 open to +1 closed.

| Mode | Per arm before the gripper |
|---|---|
| `joint_pos` | Six or seven absolute joint targets in radians |
| `eef_delta_pose` | World displacement in metres and world rotation vector in radians, applied to the measured TCP each tick |
| `eef_abs_pose` (default) | World XYZ in metres and a normalized WXYZ quaternion |

Both Cartesian modes solve inverse kinematics. All modes share actuator,
range and speed limits. A zero delta targets the measured pose. Map checkpoint
frames, scales and grip conventions in the adapter. `--normalized` scales
positions for absolute poses only.

## Clocks and action delivery

| Latency mode | Effect of inference |
|---|---|
| `paused_world` (default) | Physics pauses. Record wall time separately. |
| `latency_charged` | Physics pauses. Add inference time to operational time. |
| `latency_coupled` | Advance physics with held targets until delivery. Never charge the wait twice. |

At 20 Hz, a 100 ms delay costs two ticks. `--delay-ms` replaces measured
delay for scheduling. `--period-ticks` sets minimum query spacing and
`--max-age-ticks` discards stale commands. Chunks drain one row per tick.
`--async-inference` requires a detached policy and measured coupled timing.
Inspect delivered, stale, waiting and unapplied counts alongside actual
wall time. A socket timeout limits one request, while the batch scheduler's
`timeout_s` limits a worker.

## Inspect Robots

Install the model integrations from the checkout. The first command checks
interfaces without a trial. The second runs a local hold policy with three
views. Neither requires an API key. Choose a fresh output directory.

```bash
uv sync --locked --python 3.12 --extra evaluation --extra dev
source .venv/bin/activate
python -m deploybench.integrations.inspect_robots --check --vision --task BoxFolding-v0
python -m deploybench.integrations.inspect_robots --offline --vision --task BoxFolding-v0 \
  --seconds 1 --seeds 0 --out runs/inspect-smoke
deploybench verify runs/inspect-smoke/native/0001-seed-0
```

Keep `--robot` and `--level` consistent across checks. Inspect defaults to
state only. With `--vision` it supplies synchronized 512 × 384 RGB frames
at each decision. The agent retains text and tool history. It executes
`set_pose` using absolute poses and a shared apply flag, or holds the targets.
The native runner owns termination and scoring.

| Mount | Overhead | Left wrist | Right wrist |
|---|---|---|---|
| YAM and Robotiq | `top` | `robot/left/wrist_cam` | `robot/right/wrist_cam` |
| ALOHA | `top` | `robot/wrist_cam_left` | `robot/wrist_cam_right` |

**Live inference sends observations to a provider and can incur charges.**
Set provider limits first. For Inspect, copy the [key template](../../../.env.example)
to a private `.env` if needed. Exported values take precedence.
Choose `DEPLOYBENCH_AGENT_PROVIDER=openai` for Responses with `OPENAI_API_KEY`,
`anthropic` for native Messages with `ANTHROPIC_API_KEY` (default `claude-fable-5-2`),
or `openrouter` for Chat Completions with `OPENROUTER_API_KEY`.
Set `DEPLOYBENCH_AGENT_MODEL` to the exact provider model ID.

Only use `--run` in place of `--offline` for an authorized live check.
Use `--seconds 0.05` for one control tick. This standalone interface uses
native development tasks, separate from the [preview](../../experiment.md).
Check `report.json` for attempted and unscored trials, fallback holds, tokens
and latency. Verify each native session. Keep transcripts and images private.

## YAM adapter check

Run from a Linux checkout with EGL. The first simulation downloads the
pinned robot assets. No provider credentials or model weights are needed.

```bash
uv sync --locked --python 3.12 --extra evaluation --extra dev
source .venv/bin/activate
export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m deploybench.evaluation.preflight
python -m pytest -q tests/integration/test_evaluation_offline.py::test_calibration_matrix_offline
```

The preflight prints ten JSON lines, one per [work order](../../experiment.md#work-orders)
and seed (8 and 9). Each lists eleven systems and a common scene hash. It checks
the three images, instruction, control mode, action shape and duration using a
synthetic pose or joint reply. It applies the first tick in MuJoCo. The pytest
command also verifies recording, replay and export on 30 short episodes.
Neither check establishes remote access, checkpoint identity or model performance.

Follow the [live inference checklist](../../experiment.md#before-live-inference).
Verify the [configuration](../../../configs/benchmark.yaml) against the served
weights and runtime. Record the server revision, license,
normalization, action horizon and rate alongside the model revision.

- **Generalists** use the same tools. [Fable 5.2](https://platform.claude.com/docs/en/agents-and-tools/tool-use/define-tools#forcing-tool-use)
  and Opus 5.5 require automatic tool choice and omit temperature. A missing tool costs
  one decision. For Neon and Grok confirm the [OpenRouter route](https://openrouter.ai/api/v1/models)
  accepts images and tools.
- **YAM servers** use [Inspect Robots YAM](https://github.com/robocurve/inspect-robots-yam)
  to pack top, left and right RGB, then six absolute joint angles in radians and
  one opening (0 closed, 1 open) per arm, left first. The `/act` reply supplies
  an N × 14 array of absolute targets. DeployBench interpolates at 20 Hz, keeping
  the last target. Pin the trained `hz` independently of inference latency.
- **MolmoAct2** supports [local calibration](../yam-open.md) with
  `transport: local`. The HTTP profile uses the [upstream server](https://github.com/allenai/molmoact2/blob/main/examples/yam/host_server_yam.py)
  and `yam_dual_molmoact2` normalization. Its `dt_ms` measures inference.
  The [model card](https://huggingface.co/allenai/MolmoAct2-BimanualYAM) lists
  no explicit weight license. Confirm terms before use.
- **LingBot** uses the [checkpoint recipe](https://huggingface.co/helen9975/lingbot-vla-v2-6b-molmoact2-yam#usage)
  with `--chunk_ret true --use_length 30`. Put the reviewed
  [upstream checkout](https://github.com/robbyant/lingbot-vla-v2/tree/be969b8fd117fb70550c5d4bf4bc328211b5b1b6)
  on the client's `PYTHONPATH` for `deploy.msgpack_numpy`. With
  `transport: websocket`, `server: http://127.0.0.1:8000` maps to a WebSocket
  origin. The adapter resets `molmoact2_yam_abs` on connection. Use one server
  per session. Both LingBot and MolmoAct2 use 30 rows at 30 Hz.
- **π0.5, GR00T N1.7, LingBot and G0.5** have separate [local YAM profiles](../yam-open.md#isolated-workers)
  with locked RoboColosseum checkpoints. G0.5 also supports native inference.
  The default π0.5 and GR00T server profiles target unverified NUSMAGIC checkpoints.
  [LeRobot π0.5](https://huggingface.co/helen9975/pi05-molmoact-yam) and
  [Robocurve GR00T](https://huggingface.co/robocurve/gr00t-n1.7-yam-molmoact2)
  are separate fine-tunes. Changing weights requires a new configuration and
  a fresh action and timing check.

## Dream-1

Install the evaluation extra above. Check both adapter paths with synthetic
replies via `python -m pytest -q tests/integration/test_dream1.py tests/integration/test_dream_controls.py`.
For live inference configure the [Dream SDK](https://platform.dreamlabs.ai/setup-api)
in `~/.dreamlabs/credentials` with permissions `600`. The standalone Dream CLI
does not load the project's `.env`. Verify checkpoint access before use.

**Paid example.** Set a provider limit and specify a duration. Without
`--seconds` the session runs until interrupted.

```bash
deploybench dream1 --task BoxPacking-v0 --robot i2rt_yam_bimanual --seed 0 --seconds 1 \
  --checkpoint dreamlabs/dream-1-beta --prompt "Pack the boxes into the open carton." --out runs/dream
deploybench verify runs/dream
```

YAM sends joint targets directly. Other [compatible mounts](../../validation/robots.md)
use the experimental [EEF adapter](../../../deploybench/policies/dream1/eef.py).
It supplies measured TCP poses relative to each arm base and converts absolute
predictions to world poses for DeployBench IK. Dream uses 1 for open.
Confirm the checkpoint supports the selected robot and output head.

The SDK receives three 320 × 176 JPEGs per tick and builds a rolling window.
DeployBench disables the SDK's separate background recording for simulation.
Live inference still sends observations. Evaluation retries use the shared
request budget. The standalone controller retries transient failures twice.
Rows execute every 50 ms. Check the final event for actual duration, retries,
chunks and executed rows. Use `--viewer --camera-preview` on a desktop
to inspect the left wrist, overhead and right wrist images.

### Record Dream-1 episodes on a headless server

```bash
deploybench dream1 --task BoxPacking-v0 --robot i2rt_yam_bimanual \
  --prompt "Pack the boxes into the open carton." \
  --seconds 30 --episodes 3 --save-video --out runs/dream-recordings
```

`--save-video` records the top camera at 10 fps. Use `--save-video all` to
save the top and both wrist cameras side by side in one MP4. With both
windows disabled, the command selects offscreen EGL unless `MUJOCO_GL`
is already set. Each episode uses a fresh Dream session and the next seed,
starting at `--seed` (default 0). Specify `--seconds` per episode for a batch.

Each episode gets a unique subdirectory under `--out` with `video.mp4`,
`events.jsonl`, `summary.json` and `manifest.json`. Use `deploybench verify`
with that subdirectory to check its results. Ctrl+C ends the batch and
closes the current video. Dream-1 still uses its hosted inference service.

![YAM cameras at reset](images/dream1-cameras.png)
![YAM cameras during a scripted release](images/dream1-release.png)

## Local MolmoAct2

Run the [local MolmoAct2 guide](molmoact2.md) to download the generalist
checkpoint and test a simulated YAM session. The standalone command runs
inference on one NVIDIA GPU. The separate benchmark configuration above
continues to use the externally served BimanualYAM fine-tune.

## Local GR00T N1.7

Follow the [GR00T guide](groot.md) to run NVIDIA's base checkpoint with
Isaac-GR00T, preview the three YAM cameras and record or verify episodes.
The local command uses XDOF observations and joint targets.
