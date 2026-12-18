"""Reuse Inspect Robots' vision tools, bimanual /act protocol and Dream-1 SDK."""

import base64
import os
from collections import deque
from collections.abc import Mapping
from time import monotonic
from types import SimpleNamespace

import numpy as np

from deploybench.agents.prompts import task_brief
from deploybench.core.observations import YAM_CAMERAS, proprio
from deploybench.policies import InvalidCommand
from deploybench.policies.yam import at_20hz


class MeteredClient:
    def __init__(self, client, meter):
        self.client = client
        self.meter = meter

    def complete(self, *args, **kwargs):
        return self.meter(self.client.complete, *args, **kwargs)

    def get_action(self):
        return self.meter(self.client.get_action)

    def policy(self, config):
        return self.client.policy(config)

    def set_observation(self, *args, **kwargs):
        return self.client.set_observation(*args, **kwargs)


def rgb(env, width, height):
    frames = [env.render(name, width, height).copy() for name in YAM_CAMERAS.values()]
    if any(x.shape != (height, width, 3) or x.dtype != np.uint8 for x in frames):
        raise ValueError("invalid three-camera RGB observation")
    return frames


class Vision:
    def __init__(self, task, row, client, *, instruction=None):
        from deploybench.agents.openrouter import LLMAgent

        responses = row["adapter"] == "responses"
        self.agent = LLMAgent(
            task_id=task,
            model=row["checkpoint"],
            max_tokens=row.get("options", {}).get("max_tokens", 512),
            chunk_steps=row["chunk_ticks"],
            fixed_chunk=row.get("fixed_chunk", False),
            instruction=instruction,
            client=client,
            provider="openai" if responses else row["adapter"],
            transport="responses" if responses else "http",
        )
        self.task = task
        self.decision_dir = None

    def reset(self, env, obs):
        self.env = env
        self.agent.reset(SimpleNamespace(action_dim=env.action_dim), proprio(self.task, obs))

    def act(self, obs):
        from inspect_robots.types import Observation
        from inspect_robots_agent.policy import _image_parts

        parts = None
        if self.agent.needs_decision:
            frames = dict(zip(YAM_CAMERAS, rgb(self.env, 512, 384), strict=True))
            parts = _image_parts(Observation(images=frames))
        action = self.agent.act(proprio(self.task, obs), image_parts=parts)
        if parts is not None and self.decision_dir is not None:
            from deploybench.evaluation.experiments import _atomic

            # Save the exact PNGs sent by Inspect and the agent's public turn.
            # Raw SDK responses can contain private reasoning or signed context.
            turn = self.agent.transcript[-1]
            folder = self.decision_dir / f"{turn['step']:06d}"
            folder.mkdir(parents=True)
            urls = (p["image_url"]["url"] for p in parts if p["type"] == "image_url")
            for camera, url in zip(YAM_CAMERAS, urls, strict=True):
                png = base64.b64decode(url.removeprefix("data:image/png;base64,"), validate=True)
                (folder / f"{camera}.png").write_bytes(png)
            _atomic(folder / "turn.json", turn)
        return action


class LingBot:
    """Own one model connection per episode. A timed-out socket cannot be reused."""

    def __init__(self):
        # The upstream WebsocketClientPolicy waits indefinitely and retries outside
        # the budget. Reuse its codec and protocol with one bounded attempt instead.
        from deploy.msgpack_numpy import packb, unpackb
        from websockets.sync.client import connect

        self.pack = packb
        self.unpack = unpackb
        self.connect = connect
        self.socket = None

    def close(self):
        if self.socket is not None:
            connection, self.socket = self.socket, None
            connection.close()

    def __call__(self, url, payload, timeout):
        from websockets.exceptions import ConnectionClosed

        deadline = monotonic() + timeout

        def receive():
            data = self.socket.recv(timeout=max(0, deadline - monotonic()))
            if isinstance(data, str):
                # Upstream may return the entire server traceback here.
                raise RuntimeError("LingBot server failed to process the request")
            return self.unpack(data)

        try:
            if self.socket is None:
                endpoint = url.removesuffix("/act").replace("http", "ws", 1)
                self.socket = self.connect(endpoint, open_timeout=timeout, close_timeout=1, compression=None)
                receive()  # Server metadata precedes all actions.
                self.socket.send(self.pack({"reset": True, "robo_name": "molmoact2_yam_abs"}))
                receive()
            self.socket.send(
                self.pack(
                    {
                        "task": payload["instruction"],
                        "observation.state": payload["state"],
                        **{f"observation.images.{k}": payload[f"{k}_cam"] for k in ("top", "left", "right")},
                    }
                )
            )
            result = receive()
        except (ConnectionClosed, OSError) as exc:
            self.close()
            if isinstance(exc, TimeoutError):
                raise
            raise ConnectionError("LingBot server disconnected") from None
        if not isinstance(result, dict) or "action" not in result:
            raise InvalidCommand("missing LingBot action chunk")
        return {"actions": result["action"], "control_hz": 30}


class YamAct:
    """A model-specific, externally served checkpoint must meet the Inspect YAM /act contract."""

    def __init__(self, task, row, meter, post=None, *, instruction=None, timeout_s=120):
        from inspect_robots_yam.config import ActServerConfig
        from inspect_robots_yam.policy import ActServerPolicy, _default_post

        opt = row["options"]
        self.hz = opt["hz"]
        self.expected = opt.get("chunk_ticks", row["chunk_ticks"]) if instruction is not None else None
        self.config = ActServerConfig(
            name=row["checkpoint"],
            server_url=opt.get("server", "local://" + row["checkpoint"].split("/")[-1]),
            timeout_s=timeout_s,
        )

        def request(*args):
            reply = meter(post or _default_post, *args)
            if not isinstance(reply, Mapping):
                raise InvalidCommand("invalid /act response")
            if "model" in reply and reply["model"] != row["checkpoint"]:
                raise ValueError("unexpected /act checkpoint")
            if "revision" in reply and reply["revision"] != opt.get("revision"):
                raise ValueError("unexpected /act revision")
            # MolmoAct2 reports *inference latency* as dt_ms. Inspect interprets it as
            # the control period. Compare only explicit control_hz with the pinned rate.
            if "control_hz" in reply and not np.isclose(reply["control_hz"], self.hz, rtol=0.015):
                raise ValueError("policy rate differs from pinned checkpoint")
            try:
                actions = np.asarray(reply["actions"], dtype=float)
            except (KeyError, TypeError, ValueError, OverflowError):
                raise InvalidCommand("malformed /act chunk") from None
            if actions.ndim != 2 or actions.shape[1] != 14 or not len(actions) or not np.isfinite(actions).all():
                raise InvalidCommand("invalid /act chunk")
            return {"actions": actions}

        self.policy = ActServerPolicy(self.config, post_fn=request)
        self.instruction = task_brief(task) if instruction is None else instruction

    def reset(self, env, obs):
        self.env = env
        if env.arm_names != ("left", "right"):
            raise ValueError("expected left/right YAM")
        env.set_control_mode("joint_pos")
        self.queue = deque()
        self.policy.reset(SimpleNamespace(instruction=self.instruction))
        self.fingers = [
            env.embodiment.prefix + side + "/" + f + "_finger" for side in env.arm_names for f in ("left", "right")
        ]
        self.widths = np.array([a.gripper_range[0] for a in env.embodiment.arms])

    def act(self, obs):
        from inspect_robots.types import Observation

        if not self.queue:
            env = self.env
            q = obs["robot_qpos"]
            grip = env.sim.robot_joint_positions(self.fingers).reshape(2, 2).mean(axis=1) / self.widths
            state = np.concatenate(
                [np.r_[q[env.ik.arm_slices[s]], grip[i].clip(0, 1)] for i, s in enumerate(env.arm_names)]
            )
            if not np.isfinite(state).all():
                raise ValueError("invalid joint state")
            cfg = self.config
            frames = dict(zip(cfg.camera_order, rgb(env, cfg.cam_width, cfg.cam_height), strict=True))
            chunk = self.policy.act(Observation(images=frames, state={"joint_pos": state}))
            actions = at_20hz([a.data for a in chunk.actions], self.hz)
            if self.expected is not None and len(actions) != self.expected:
                raise InvalidCommand("YAM chunk differs from pinned horizon")
            self.queue.extend(actions)
        return self.queue.popleft()


def praxis_worker(row, timeout_s):
    from deploybench.policies.praxis import PYTHON, REVISION
    from deploybench.policies.praxis.runner import load_model

    return load_model(
        os.getenv("PRAXIS_PYTHON", PYTHON), "cuda:0", row["options"].get("revision", REVISION), timeout_s=timeout_s
    )


def build(task, row, meter, stack, client=None, *, instruction=None, timeout_s=120, seed=0):
    if not np.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("expected a positive model timeout")
    if row["adapter"] == "praxis":
        from deploybench.policies.praxis import REVISION
        from deploybench.policies.praxis.controller import PraxisController

        opt = row["options"]
        revision = opt.get("revision", REVISION)
        if client is None:
            client = stack.enter_context(praxis_worker(row, timeout_s))
        return PraxisController(
            lambda *args: meter(client.predict, *args),
            task_brief(task) if instruction is None else instruction,
            opt.get("chunk_ticks", row["chunk_ticks"]),
            seed,
            revision,
        )
    if row["adapter"] == "yam-act":
        if row["options"].get("transport") == "local" and client is None:
            raise ValueError("local MolmoAct2 requires a loaded policy")
        if client is None and row["options"].get("transport") == "websocket":
            client = LingBot()
            stack.callback(client.close)
        return YamAct(task, row, meter, client, instruction=instruction, timeout_s=timeout_s)
    if row["adapter"] == "dream":
        import dream

        from deploybench.policies.dream1.controller import DreamController

        if client is None:
            client = stack.enter_context(dream.DreamClient())
        return DreamController(
            MeteredClient(client, meter),
            row["checkpoint"],
            task_brief(task) if instruction is None else instruction,
            timeout_s=timeout_s,
            retries=0,
            expected_ticks=row.get("options", {}).get("chunk_ticks", row["chunk_ticks"])
            if instruction is not None
            else None,
        )
    if client is None:
        from deploybench.agents.client import client_from_env

        responses = row["adapter"] == "responses"
        client = client_from_env(
            provider="openai" if responses else row["adapter"],
            transport="responses" if responses else "http",
            timeout_s=timeout_s,
        )
    if row.get("cache_task"):
        client.cache_task = True
    return Vision(task, row, MeteredClient(client, meter), instruction=instruction)
