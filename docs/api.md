# API Reference

## Python environment

Use the [quickstart environment](index.md#quickstart). Task discovery and
metadata work without a simulator. Creating an environment requires its solver.

```python
from contextlib import closing
import deploybench

print(deploybench.registered_tasks())
print(deploybench.spec("BoxPacking-v0").backends)

with closing(deploybench.make("BoxPacking-v0", allow_development=True)) as env:
    observation, info = env.reset(seed=0)
    observation, reward, terminated, truncated, info = env.step(None)
```

For Gymnasium, add `--extra gym` to the installation command. Import `make` from `deploybench.integrations.gymnasium` and use
`make("BoxPacking-v0", observation="proprio", episode_s=10, allow_development=True)`.
Print the exact observation fields, shapes and reward with
`python -m deploybench.tasks.common.envspec BoxPacking-v0`.

## Python policy

Save this as `my_policy.py`. The runner creates one client per session,
calls `reset` once and calls `act` at each decision.

```python
class Hold:
    def reset(self, observation):
        self.calls = 0

    def act(self, observation):
        self.calls += 1
        return None
```

```bash
PYTHONPATH=. deploybench run BoxPacking-v0 --development --seconds 1 \
  --policy my_policy:Hold --out runs/python-policy
deploybench verify runs/python-policy
```

Policies receive time and robot state. Repeat `--camera NAME` for HWC uint8
arrays in `observation["rgb"][NAME]`. YAM camera names are `top`,
`robot/left/wrist_cam` and `robot/right/wrist_cam`. The `--state` flag
exposes privileged object data and is excluded from zero-shot evaluation.

## HTTP policy

Start [the local server](https://github.com/robotdeploybench/deploybench/blob/main/examples/http_policy.py)
with `python examples/http_policy.py`. In a second terminal with the same
environment, run

```bash
PYTHONPATH=examples deploybench run BoxPacking-v0 --development \
  --seconds 1 --policy http_policy:client --out runs/http-policy
deploybench verify runs/http-policy
```

The client sends JSON POST requests to `http://127.0.0.1:8765/policy`.
Stop the server with Ctrl+C. Use one endpoint per session.

| Request fields | Response |
|---|---|
| `method="reset"` and `observation` | `{}` |
| `method="act"` and `observation` | `{"action": null}` to hold, or an action vector or chunk |

Use `Remote(endpoint, timeout=10)` from
[policies.interface](https://github.com/robotdeploybench/deploybench/blob/main/deploybench/policies/interface.py)
in your factory. Arrays become JSON lists. Transport errors fail the trial.

## Action modes

Return `None`, one flat vector or a sequence of vectors. Use robot card order,
left then right. Append a gripper value per arm, −1 open to +1 closed.

| `--control-mode` | Per arm before the gripper |
|---|---|
| `eef_abs_pose` (default) | World XYZ in metres and a WXYZ quaternion |
| `eef_delta_pose` | World displacement in metres and a rotation vector in radians |
| `joint_pos` | Absolute joint targets in radians |

## Timing

`--latency paused_world` pauses physics during inference. `latency_charged`
adds the wait to operational time. `latency_coupled` advances physics with the
previous targets until delivery. At 20 Hz a 100 ms delay costs two ticks.
Use `--delay-ms 100` to reproduce that delay.

## Inspect Robots

Install the [evaluation environment](evaluation.md#offline-validation).
Check the three-camera interface without sending requests.

```bash
python -m deploybench.integrations.inspect_robots --check --vision \
  --task BoxFolding-v0
```

### Policy imports

Use `from deploybench.policies import Inputs, Policy, Remote, load_policy`.
A `PolicyClient` implements `reset(obs)` and `act(obs)`. The adapter copies
observations and validates actions. `load_policy("my_policy:Hold")` resolves a
Python factory. `load_preset(Path("configs/policies/pi05.yaml"))` reads native
checkpoint settings. Saved factories such as `deploybench.policy:Stay` still work.

Native joint controllers can subclass `ChunkedController`. Set `control` to a
`JointControl` implementation and provide `action_hz`, `name`, `weights` and
`version`. The default prediction method calls `model.predict(images, state, prompt)`.
The controller queues up to `horizon` simulation ticks and discards them at reset.
Isolated inference processes live in `deploybench/runtimes/workers/`.
