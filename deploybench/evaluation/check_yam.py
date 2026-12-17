"""Exercise one real, unscored local YAM chunk per task and calibration seed."""

import json
import time
from contextlib import ExitStack

import numpy as np

from deploybench import registry
from deploybench.policies.bimanual import GripperOpenings
from deploybench.policies.molmoact2.local import CAMERAS
from deploybench.policies.yam_local import local_client

from . import adapters
from .cli import read_settings
from .design import CALIBRATION_SEEDS, design
from .orders import preview_config
from .preflight import _check_views
from .scene import scene_hash


def check(plan, client, task, seed):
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


def run_checks(settings):
    cfg = read_settings(settings)
    names = list(cfg.get("models", {}))
    if len(names) != 1 or cfg["profile"] != "preview" or cfg["models"][names[0]].get("transport") != "local":
        raise ValueError("requires one local YAM preview profile")
    plan = design(names, cfg)
    with local_client(names[0]) as client:
        for seed in CALIBRATION_SEEDS:
            for task in plan["tasks"]:
                print(json.dumps(check(plan, client, task, seed), allow_nan=False), flush=True)
