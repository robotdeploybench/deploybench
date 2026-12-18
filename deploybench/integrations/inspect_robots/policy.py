"""Expose the native agent and its tools without exposing the simulator."""

from copy import deepcopy
from functools import partial
from types import SimpleNamespace

import numpy as np
from inspect_robots.policy import PolicyBase, PolicyConfig, PolicyInfo
from inspect_robots.tools import Tool, ToolLibrary, ToolResult
from inspect_robots.types import Action, ActionChunk, Observation
from inspect_robots_agent.policy import _image_parts

from deploybench.agents.prompts import observation_message, system_prompt, task_brief
from deploybench.agents.tools import TOOLS, chunk_from_tool_calls, pose_from_sensors
from deploybench.core.observations import proprio


def encode(command, dim: int) -> Action:
    """Last channel distinguishes a native hold from an absolute pose, even in flat action logs."""
    if command is None:
        return Action(np.zeros(dim + 1))
    data = np.asarray(command, dtype=float)
    if data.shape != (dim,) or not np.isfinite(data).all():
        raise ValueError("invalid native action")
    return Action(np.append(data, 1.0))


def decode(action: Action, dim: int):
    data = np.asarray(action.data, dtype=float)
    if data.shape != (dim + 1,) or not np.isfinite(data).all() or data[-1] not in (0, 1):
        raise ValueError("invalid pose or command flag")
    return data[:-1].copy() if data[-1] else None


class AgentPolicy(PolicyBase):
    """Keep native replanning and history. Inspect requests one control tick at a time."""

    def __init__(self, agent, info):
        self.agent = agent
        if info.action_space.semantics.control_mode != "eef_abs_pose":
            raise ValueError("pose tools require eef_abs_pose")
        self.dim = info.action_space.dim - 1
        self.info = PolicyInfo(
            agent.name, info.action_space, info.observation_space, control_hz=info.control_hz, checkpoint=agent.model
        )
        self.config = PolicyConfig(temperature=agent.temperature)
        self.ready = False

    def reset(self, scene):
        self.ready = False

    def act(self, observation: Observation) -> ActionChunk:
        if not self.ready:
            self.agent.reset(SimpleNamespace(action_dim=self.dim), observation.state)
            self.ready = True
        cameras = self.info.observation_space.cameras
        if cameras and self.agent.needs_decision:
            for camera in cameras:
                name = camera.name
                frame = observation.images.get(name)
                if frame is None or observation.image_times.get(name) != observation.state_time:
                    raise ValueError(f"Missing or stale image for {name}")
                if frame.shape != (camera.height, camera.width, 3) or frame.dtype != np.uint8:
                    raise ValueError(f"Invalid RGB image for {name}")
            parts = _image_parts(observation, reveal=tuple(c.name for c in cameras))
            command = self.agent.act(observation.state, image_parts=parts)
        else:
            command = self.agent.act(observation.state)
        return ActionChunk([encode(command, self.dim)], control_hz=self.info.control_hz)

    def transcript(self):
        return deepcopy(self.agent.transcript) if self.ready else []

    def on_trial_end(self, record, log_dir, run_id):
        record.metadata.update(trial_seed=record.seed, epoch=record.epoch, physics_seed=int(record.scene_id))
        if self.ready:
            record.metadata.update(self.agent.stats())


class PoseAdapter:
    """Inspect PolicyAdapter for external LLM policies using the same native pose tools."""

    def __init__(self, task_id: str, chunk_steps: int = 10):
        self.task_id = task_id
        self.chunk_steps = chunk_steps

    def bind(self, info):
        if info.action_space.semantics.control_mode != "eef_abs_pose":
            raise ValueError("pose tools require eef_abs_pose")
        self.dim = info.action_space.dim - 1
        if self.dim not in (8, 16) or info.control_hz != 20:
            raise ValueError("expected one or two arms at 20 Hz with a command flag")
        self.arms = self.dim // 8
        tools = []
        for schema in TOOLS:
            name = schema["function"]["name"]
            tools.append(Tool(name, schema, partial(self._run, name)))
        self._tools = ToolLibrary(tools)
        self.start_trial()

    def start_trial(self):
        self.baseline = None

    @property
    def tools(self):
        return self._tools

    def add_tools(self, tools):
        self._tools = self._tools + tools

    def instructions(self):
        return system_prompt(n_arms=self.arms, chunk_steps=self.chunk_steps) + task_brief(self.task_id)

    def observation_lines(self, observation):
        fields = proprio(self.task_id, observation.state)
        return observation_message(self.task_id, fields, step=observation.extra.get("env_step", 0)).splitlines()

    def _run(self, name, arguments, observation):
        if self.baseline is None:
            self.baseline = pose_from_sensors(observation.state, self.arms)
        chunk = chunk_from_tool_calls(
            [{"function": {"name": name, "arguments": arguments}}],
            n_arms=self.arms,
            baseline=self.baseline,
            default_hold_steps=self.chunk_steps,
        )
        if chunk.actions[-1] is not None:
            self.baseline = chunk.actions[-1].copy()
        return ToolResult(
            chunk=ActionChunk([encode(a, self.dim) for a in chunk.actions], control_hz=20), note=chunk.detail
        )
