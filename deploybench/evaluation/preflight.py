"""Validate YAM decisions on calibration seeds with synthetic responses or a local policy."""

import argparse
import base64
import json
import sys
import time
from contextlib import ExitStack, closing, redirect_stdout
from io import BytesIO
from pathlib import Path

import numpy as np

from deploybench.agents.tools import pose_from_sensors
from deploybench.core import registry
from deploybench.core.observations import YAM_CAMERAS

from . import adapters
from .cli import DEFAULT_SETTINGS, read_settings
from .design import CALIBRATION_SEEDS, design
from .orders import preview_config
from .scene import scene_hash


def _decode(frame, fmt):
    from PIL import Image

    with Image.open(BytesIO(base64.b64decode(frame, validate=True)), formats=[fmt]) as image:
        return np.asarray(image)


def _check_views(images, size):
    width, height = size
    if any(im.shape != (height, width, 3) or im.dtype != np.uint8 for im in images):
        raise ValueError("incorrect RGB frame size or type")
    if len(images) != 3 or len({im.tobytes() for im in images}) != 3:
        raise ValueError("missing or duplicated camera image")


class OfflineClient:
    """Echo measured poses and joints through the adapters. Never construct an inference client."""

    def __init__(self, row, goal):
        self.row = row
        self.goal = goal
        self.calls = 0

    def complete(self, messages, **kwargs):
        self.calls += 1
        if kwargs["model"] != self.row["checkpoint"] or messages[1]["content"] != self.goal:
            raise ValueError("incorrect chat checkpoint or instruction")
        parts = messages[-1]["content"]
        labels = [p["text"] for p in parts[1:] if p["type"] == "text"]
        if labels != [f"camera {key!r}:" for key in YAM_CAMERAS]:
            raise ValueError("incorrect camera labels")
        images = [p["image_url"]["url"] for p in parts if p["type"] == "image_url"]
        _check_views(
            [_decode(url.removeprefix("data:image/png;base64,"), "PNG") for url in images], self.row["input_wh"]
        )
        # Exercise an actual pose tool call rather than a hold that bypasses the action layout.
        pose = pose_from_sensors(json.loads(parts[0]["text"])["observation"], 2)
        args = dict(zip(("x", "y", "z", "qw", "qx", "qy", "qz", "gripper"), pose[:8].tolist(), strict=True))
        call = {"id": "offline", "type": "function", "function": {"name": "set_pose", "arguments": json.dumps(args)}}
        return {"choices": [{"message": {"tool_calls": [call]}}]}

    def __call__(self, url, payload, timeout):
        self.calls += 1
        if payload["instruction"] != self.goal:
            raise ValueError("incorrect YAM instruction")
        _check_views([payload[name] for name in ("top_cam", "left_cam", "right_cam")], self.row["input_wh"])
        state = payload["state"]
        if state.shape != (14,) or not np.isfinite(state).all() or not np.all((0 <= state[6::7]) & (state[6::7] <= 1)):
            raise ValueError("invalid YAM joint state")
        hz = self.row["options"].get("hz", self.row["hz"])
        ticks = self.row["options"].get("chunk_ticks", self.row["chunk_ticks"])
        return {"actions": np.tile(state, (round(hz * ticks / 20), 1)), "control_hz": hz, "dt_ms": 130}

    def predict(self, inputs, prompt, seed):
        from deploybench.policies.praxis.controller import SIDES, VIEWS
        from deploybench.tasks.common.control import quat_matrix

        if prompt != self.goal:
            raise ValueError("incorrect Praxis instruction")
        _check_views([inputs[key][0] for key in VIEWS.values()], self.row["input_wh"])
        self.calls += 1
        reply = {}
        for side in SIDES:
            pose = inputs[f"robot_state.{side}.ee_pose"][0].astype(float)
            xyz_rot = np.r_[pose[:3], quat_matrix(pose[3:]).ravel()]
            reply[side] = (np.tile(xyz_rot, (21, 1)), np.repeat(inputs[f"grip.{side}"], 21))
        return reply

    def policy(self, config):
        if (
            config["checkpoint"] != self.row["checkpoint"]
            or config["ik"] != {"arm": "yam", "head": "joint"}
            or config["action_hz"] != self.row["hz"]
            or config["_record"] is not False
        ):
            raise ValueError("incorrect Dream checkpoint, control frequency or output head")

    def set_observation(self, frames, state, *, timestamp):
        if state["prompt"] != self.goal:
            raise ValueError("incorrect Dream instruction")
        _check_views([_decode(frames[f"video.{key}"], "JPEG") for key in YAM_CAMERAS], self.row["input_wh"])
        self.state = state

    def get_action(self):
        self.calls += 1
        return {
            f"q_{s[0]}_chunk": [self.state[f"state.{s}_arm"] + self.state[f"state.{s}_gripper"]] * 48
            for s in ("left", "right")
        }


def _check_chunk(row, policy, obs, action):
    ticks = row["options"].get("chunk_ticks", row["chunk_ticks"])
    if row["adapter"] == "praxis":
        chunk = np.asarray([action, *policy.rows]).reshape(ticks, 2, 8)
        if (
            not np.allclose(chunk[:, :, :3], obs["tcp_pos"], atol=1e-6)
            or not np.allclose(abs((chunk[:, :, 3:7] * obs["tcp_quat"]).sum(axis=2)), 1, atol=1e-6)
            or not np.all(abs(chunk[:, :, 7]) <= 1)
        ):
            raise ValueError("Praxis pose echo mismatch")
    elif row["control_mode"] == "joint_pos":
        pending = policy.rows if row["adapter"] == "dream" else policy.queue
        chunk = np.asarray([action, *pending])
        if chunk.shape != (ticks, 14) or not np.isfinite(chunk).all() or np.any(abs(chunk[:, 6::7]) > 1):
            raise ValueError("incorrect joint action or horizon")
        if not np.allclose(chunk.reshape(ticks, 2, 7)[:, :, :6].reshape(ticks, 12), obs["robot_qpos"]):
            raise ValueError("joint echo mismatch")
    else:
        chunk = np.asarray([action, *(policy.act(obs) for _ in range(ticks - 1))])
        # The prompt rounds measurements to four decimals, and the tool normalizes the quaternion.
        if chunk.shape != (ticks, 16) or not np.allclose(chunk, pose_from_sensors(obs, 2), atol=2e-4):
            raise ValueError("pose echo mismatch")
        if not policy.agent.needs_decision or policy.agent.stats()["fallback_holds"]:
            raise ValueError("incorrect pose horizon or tool fallback")


def check_task(plan, task, seed):
    goal = plan["agent"]["goals"][task]
    expected_scene = None
    cfg = preview_config(task, plan["tasks"][task]["seconds"])
    backend = plan["tasks"][task].get("backend", "mujoco")
    with closing(registry.build(task, robot=plan["robot"], task_cfg=cfg, backend=backend)) as env:
        if not np.isclose(env.ik.dt * plan["control_hz"], 1):
            raise ValueError("controller frequency differs from the plan")
        for name, row in plan["models"].items():
            if row["adapter"] == "yam-act":
                opt = row["options"]
                row = {**row, "options": {**opt, "server": "http://offline.invalid", "hz": opt.get("hz", row["hz"])}}
            env.set_control_mode("eef_abs_pose")
            obs, _ = env.reset(seed=seed)
            current = scene_hash(env)
            if expected_scene is not None and current != expected_scene:
                raise ValueError(f"{name} initial scene differs on {task} seed {seed}")
            expected_scene = current
            client = OfflineClient(row, goal)
            with ExitStack() as stack:
                policy = adapters.build(task, row, lambda fn, *a, **kw: fn(*a, **kw), stack, client, instruction=goal)
                policy.reset(env, obs)
                action = policy.act(obs)
                _check_chunk(row, policy, obs, action)
                if env.control_mode != row["control_mode"] or client.calls != 1:
                    raise ValueError(f"{name} interface or decision count mismatch")
                env.step(action)
    return expected_scene


def check_local(plan, client, task, seed):
    from deploybench.policies.bimanual import GripperOpenings
    from deploybench.policies.molmoact2.local import CAMERAS

    (row,) = plan["models"].values()
    steps = row.get("native_steps", 30)
    ticks = row["chunk_ticks"]
    settings = plan["tasks"][task]
    goal = plan["agent"]["goals"][task]
    evidence = {}
    with ExitStack() as stack:
        env = registry.build(
            task,
            robot=plan["robot"],
            task_cfg=preview_config(task, settings["seconds"]),
            backend=settings.get("backend", "mujoco"),
        )
        stack.callback(env.close)
        env.set_control_mode("eef_abs_pose")
        obs, _ = env.reset(seed=seed)
        scene = scene_hash(env)
        expected = np.column_stack((obs["robot_qpos"].reshape(2, 6), GripperOpenings(env).read())).ravel()
        # Capture exactly the frames used for this decision. Re-rendering the
        # same scene can produce small rasterization differences on a GPU.
        captured = {}

        class CameraTap:
            def __getattr__(self, name):
                return getattr(env, name)

            def render(self, name, width, height):
                frame = env.render(name, width, height)
                captured[name] = frame.copy()
                return frame

        def inspect(fn, url, payload, timeout):
            if evidence or payload["instruction"] != goal or payload["num_steps"] != 10:
                raise ValueError("unexpected request, instruction or diffusion step count")
            frames = [payload[k] for k in CAMERAS]
            _check_views(frames, (224, 224))
            sources = ("top", "robot/left/wrist_cam", "robot/right/wrist_cam")
            if set(captured) != set(sources) or not all(
                np.array_equal(captured[name], frame) for name, frame in zip(sources, frames, strict=True)
            ):
                raise ValueError("camera order or RGB values differ")
            np.testing.assert_allclose(payload["state"], expected, atol=1e-6)
            start = time.perf_counter()
            result = fn(url, payload, timeout)
            evidence.update(latency_s=time.perf_counter() - start, actions=result["actions"])
            return result

        client.reset(seed)
        policy = adapters.build(task, row, inspect, stack, client, instruction=goal)
        policy.reset(CameraTap(), obs)
        if env.control_mode != "joint_pos" or not np.isclose(env.ik.dt, 0.05):
            raise ValueError("expected absolute joint control at 20 Hz")
        start = obs["time"]
        applied = []
        for _ in range(ticks):
            action = policy.act(obs)
            applied.append(action)
            obs, *_ = env.step(action)
        raw = evidence.pop("actions")
        if policy.queue or raw.shape != (steps, 14) or not np.isclose(obs["time"] - start, ticks / 20):
            raise ValueError("incorrect YAM chunk timing")
        # Independently check endpoint-preserving interpolation at each simulator tick.
        indices = np.arange(1, ticks + 1) * steps / ticks - 1
        lo, hi = np.floor(indices).astype(int), np.ceil(indices).astype(int)
        reference_actions = raw[lo] + (indices - lo)[:, None] * (raw[hi] - raw[lo])
        reference_actions[:, 6::7] = 1 - 2 * reference_actions[:, 6::7]
        np.testing.assert_allclose(applied, reference_actions, atol=1e-6)
        if not np.isfinite(obs["robot_qpos"]).all():
            raise ValueError("invalid simulated joint state")
        return dict(
            task=task,
            seed=seed,
            scene_hash=scene,
            checkpoint=row["checkpoint"],
            revision=row["options"]["revision"],
            norm_tag=row["norm_tag"],
            native_steps=steps,
            rgb=list(CAMERAS),
            state=expected.tolist(),
            first_target=raw[0].tolist(),
            native_hz=30,
            ticks=ticks,
            simulated_s=float(obs["time"] - start),
            **evidence,
        )


def run_local_checks(settings, model=None):
    from deploybench.policies.yam_local import local_client

    cfg = read_settings(settings)
    if model is not None and model not in cfg.get("models", {}):
        raise ValueError("select a model listed in the settings file")
    names = [model] if model is not None else list(cfg.get("models", {}))
    if len(names) != 1 or cfg["profile"] != "preview" or cfg["models"][names[0]].get("transport") != "local":
        raise ValueError("requires one local YAM preview profile")
    plan = design(names, cfg)
    with local_client(names[0]) as client:
        for seed in CALIBRATION_SEEDS:
            for task in plan["tasks"]:
                print(json.dumps(check_local(plan, client, task, seed), allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", type=Path, default=DEFAULT_SETTINGS)
    args = parser.parse_args()
    settings = read_settings(args.settings)
    isolated = "calibration_case" in settings
    if isolated or "calibration_seconds" in settings:
        from .design import CALIBRATION_MODELS

        names = list(settings["models"]) if isolated else [n for n in settings["models"] if n in CALIBRATION_MODELS]
        plan = design(names, settings)
    else:
        plan = design(list(settings["models"]), {**settings, "profile": "preview"})
    for seed in plan["seeds"] if isolated else CALIBRATION_SEEDS:
        for task in plan["tasks"]:
            with redirect_stdout(sys.stderr):
                scene = check_task(plan, task, seed)
            evidence = dict(
                task=task, seed=seed, checked=list(plan["models"]), synthetic_replies=True, scene_hash=scene
            )
            print(json.dumps(evidence), flush=True)


if __name__ == "__main__":
    main()
