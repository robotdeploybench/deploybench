"""LLM controller for DeployBench (Anthropic, OpenRouter or OpenAI).

The language model is the policy. It calls ``set_pose`` / ``hold`` tools; each
call becomes an action chunk that the runner plays open-loop at 20 Hz until the
chunk ends, then the next observation is sent for replanning.

Configure via environment variables (``make_agent`` is a zero-arg factory for
``deploybench run --controller``)::

    DEPLOYBENCH_AGENT_PROVIDER       openrouter (default) | openai | anthropic
    DEPLOYBENCH_AGENT_TRANSPORT      http (OpenRouter, Anthropic) | sdk | responses (OpenAI)
    DEPLOYBENCH_AGENT_MODEL          optional shared model id (overrides provider default)
    DEPLOYBENCH_AGENT_TASK           default BoxFolding-v0
    DEPLOYBENCH_AGENT_CHUNK_STEPS    default 10 (0.5 s)
    DEPLOYBENCH_AGENT_TEMPERATURE    default 0
    DEPLOYBENCH_AGENT_MAX_TOKENS     default 512

OpenRouter::

    OPENROUTER_API_KEY              required for provider=openrouter
    DEPLOYBENCH_OPENROUTER_MODEL     default anthropic/claude-fable-5.2
    DEPLOYBENCH_OPENROUTER_BASE_URL  default https://openrouter.ai/api/v1

Anthropic::

    ANTHROPIC_API_KEY               required for provider=anthropic (HTTP Messages)

OpenAI::

    OPENAI_API_KEY                  required for provider=openai
    DEPLOYBENCH_OPENAI_MODEL         default gpt-6.3-astra
    DEPLOYBENCH_OPENAI_BASE_URL      default https://api.openai.com/v1

``TRANSPORT=sdk`` needs the optional ``openai`` package
(``pip install "deploybench[llm]"``). It works for OpenAI and OpenRouter
(OpenRouter is OpenAI-compatible when ``base_url`` is set).

Example (OpenRouter)::

    export OPENROUTER_API_KEY=...
    export DEPLOYBENCH_AGENT_PROVIDER=openrouter
    export DEPLOYBENCH_AGENT_MODEL=anthropic/claude-fable-5.2
    deploybench run BoxFolding-v0 --development --backend mujoco \\
      --controller deploybench.agents.openrouter:make_agent \\
      --out runs/llm-0

Example (OpenAI SDK)::

    export OPENAI_API_KEY=...
    export DEPLOYBENCH_AGENT_PROVIDER=openai
    export DEPLOYBENCH_AGENT_TRANSPORT=responses
    export DEPLOYBENCH_AGENT_MODEL=gpt-6.3-astra
    deploybench run BoxFolding-v0 --development --backend mujoco \\
      --controller deploybench.agents.openrouter:make_agent \\
      --out runs/openai-0
"""

from __future__ import annotations

import os
import time
from collections import deque
from typing import Any

import numpy as np

from deploybench import __version__
from deploybench.agents.client import (
    OPENROUTER_OPTIONS,
    ChatClient,
    assistant_message,
    client_from_env,
    default_model_for_provider,
    provider_from_env,
    transport_from_env,
)
from deploybench.agents.prompts import FIXED_HISTORY_TURNS, observation_message, system_prompt, task_brief
from deploybench.agents.tools import (
    TOOLS,
    ActionChunk,
    chunk_from_tool_calls,
    extract_tool_calls,
    fixed_tools,
    pose_from_sensors,
)
from deploybench.core.observations import proprio


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return default if raw is None or raw == "" else int(raw)


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    return default if raw is None or raw == "" else float(raw)


class LLMAgent:
    """DeployBench controller: proprio in, provider tool call, pose chunk out."""

    name = "llm_agent"
    kind = "llm"
    version = __version__

    def __init__(
        self,
        *,
        task_id: str = "BoxFolding-v0",
        model: str = "anthropic/claude-fable-5.2",
        chunk_steps: int = 10,
        temperature: float = 0.0,
        max_tokens: int = 512,
        provider: str = "openrouter",
        transport: str = "http",
        client: ChatClient | None = None,
        keep_history: bool = True,
        fixed_chunk: bool = False,
        instruction: str | None = None,
    ) -> None:
        if not 1 <= chunk_steps <= 200:
            raise ValueError("chunk_steps must be in [1, 200]")
        provider = provider.strip().lower()
        transport = transport.strip().lower()
        if provider not in {"openrouter", "openai", "anthropic"}:
            raise ValueError(f"provider must be 'openrouter', 'anthropic' or 'openai', got {provider!r}")
        if transport not in {"http", "sdk", "responses"}:
            raise ValueError(f"transport must be 'http', 'sdk' or 'responses', got {transport!r}")
        if transport == "responses" and provider != "openai":
            raise ValueError("responses transport requires OpenAI")
        self.task_id = task_id
        self.model = model
        self.chunk_steps = int(chunk_steps)
        self.temperature = (
            None
            if provider == "anthropic" or transport == "responses" or model == "anthropic/claude-fable-5.2"
            else float(temperature)
        )
        self.instruction = instruction
        self.max_tokens = int(max_tokens)
        self.provider = provider
        self.transport = transport
        self.keep_history = keep_history
        self.fixed_chunk = fixed_chunk
        self.tools = fixed_tools() if fixed_chunk else TOOLS
        self._client = client
        self.config = {
            "task_id": task_id,
            "observation": "proprio",
            "model": model,
            "chunk_steps": self.chunk_steps,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "keep_history": keep_history,
            "provider": provider,
            "transport": transport,
        }
        if fixed_chunk:
            self.config.update(fixed_chunk=True, history_turns=FIXED_HISTORY_TURNS)
        if transport == "responses" or provider == "anthropic" or model in OPENROUTER_OPTIONS:
            self.config["reasoning_effort"] = "low"
        self.state = "idle"
        self._n_arms = 1
        self._messages: list[dict[str, Any]] = []
        self._queue: deque[np.ndarray | None] = deque()
        self._baseline: np.ndarray | None = None
        self._step = 0
        self._reset_stats()

    @classmethod
    def from_env(cls, client: ChatClient | None = None, *, task_id: str | None = None) -> LLMAgent:
        provider = provider_from_env()
        transport = transport_from_env()
        return cls(
            task_id=task_id or os.environ.get("DEPLOYBENCH_AGENT_TASK", "BoxFolding-v0"),
            model=default_model_for_provider(provider),
            chunk_steps=_env_int("DEPLOYBENCH_AGENT_CHUNK_STEPS", 10),
            temperature=_env_float("DEPLOYBENCH_AGENT_TEMPERATURE", 0.0),
            max_tokens=_env_int("DEPLOYBENCH_AGENT_MAX_TOKENS", 512),
            provider=provider,
            transport=transport,
            client=client,
        )

    def reset(self, env: Any, obs: dict) -> None:
        action_dim = int(getattr(env, "action_dim", 8) or 8)
        if action_dim % 8 != 0 or action_dim < 8:
            raise ValueError(f"unsupported action_dim={action_dim}")
        self._n_arms = action_dim // 8
        sensors = proprio(self.task_id, obs)
        self._baseline = pose_from_sensors(sensors, self._n_arms)
        self._queue.clear()
        self._step = 0
        self._reset_stats()
        self.state = "reset"
        self._messages = [
            {
                "role": "system",
                "content": system_prompt(n_arms=self._n_arms, chunk_steps=self.chunk_steps, fixed=self.fixed_chunk),
            },
            {"role": "user", "content": self.instruction if self.instruction is not None else task_brief(self.task_id)},
        ]

    @property
    def needs_decision(self) -> bool:
        return not self._queue

    def act(self, obs: dict, *, image_parts=None) -> np.ndarray | None:
        sensors = proprio(self.task_id, obs)
        if self._baseline is None:
            self._baseline = pose_from_sensors(sensors, self._n_arms)
        if not self._queue:
            chunk = self._replan(sensors, image_parts)
            self._queue.extend(chunk.actions)
            self.state = f"{chunk.tool}:{chunk.detail}" if chunk.detail else chunk.tool
        self._step += 1
        action = self._queue.popleft()
        if action is not None:
            self._baseline = np.asarray(action, dtype=float).copy()
            return action.copy()
        return None

    def _reset_stats(self):
        self._latencies: list[float] = []
        self._fallbacks = 0
        self._invalid = []
        self._tokens: int | None = None
        self.transcript: list[dict[str, Any]] = []

    def stats(self) -> dict:
        return {
            "model_calls": len(self._latencies),
            "fallback_holds": self._fallbacks,
            "invalid_commands": self._invalid.copy(),
            "total_tokens": self._tokens,
            "calls_with_usage": sum(turn["tokens"] is not None for turn in self.transcript),
            "model_seconds": sum(self._latencies),
            "model_p95_s": float(np.percentile(self._latencies, 95)) if self._latencies else None,
        }

    def _client_or_default(self) -> ChatClient:
        if self._client is None:
            self._client = client_from_env(provider=self.provider, transport=self.transport)
        return self._client

    def _replan(self, sensors: dict[str, Any], image_parts=None) -> ActionChunk:
        assert self._baseline is not None
        user = {
            "role": "user",
            "content": observation_message(self.task_id, sensors, step=self._step, compact=self.fixed_chunk),
        }
        if self.keep_history:
            messages = [*self._messages, user]
        else:
            messages = [self._messages[0], self._messages[1], user]
        if image_parts:
            # Only the current decision carries pixels. Keep history and transcripts text-only.
            messages[-1] = {"role": "user", "content": [{"type": "text", "text": user["content"]}, *image_parts]}
        started = time.perf_counter()
        try:
            completion = self._client_or_default().complete(
                messages,
                tools=self.tools,
                model=self.model,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
        finally:
            self._latencies.append(time.perf_counter() - started)
        usage = (completion.get("usage") or {}).get("total_tokens")
        if isinstance(usage, int):
            self._tokens = (self._tokens or 0) + usage
        message = assistant_message(completion)
        tool_calls = extract_tool_calls(message)
        chunk = chunk_from_tool_calls(
            tool_calls,
            n_arms=self._n_arms,
            baseline=self._baseline,
            default_hold_steps=self.chunk_steps,
            fixed=self.fixed_chunk,
        )
        self._fallbacks += int(chunk.fallback)
        if chunk.fallback:
            self._invalid.append(dict(tick=self._step, reason=chunk.detail.split(":", 1)[0]))
        # Keep complete turns. OpenAI requires a tool response for every assistant tool call.
        turn = [user, {"role": "assistant", "content": message.get("content") or ""}]
        if tool_calls and all(call.get("id") for call in tool_calls):
            turn[-1]["tool_calls"] = tool_calls
            for index, call in enumerate(tool_calls):
                content = "ignored parallel call" if index else f"{chunk.tool}: {chunk.detail}"
                turn.append({"role": "tool", "tool_call_id": call["id"], "content": content})
        self.transcript.append({"step": self._step, "messages": turn, "tokens": usage})
        if (self.transport == "responses" or self.provider == "anthropic") and isinstance(completion.get("model"), str):
            self.transcript[-1]["response_model"] = completion["model"]
        if self.keep_history:
            # Some providers require the original signed tool context on subsequent turns.
            # Keep it only in memory and out of the persisted transcript.
            if "tool_calls" in turn[1] and message.get("reasoning_details"):
                turn = [turn[0], {**turn[1], "reasoning_details": message["reasoning_details"]}, *turn[2:]]
            self._messages.extend(turn)
            while (
                sum(m["role"] == "user" for m in self._messages[2:]) > FIXED_HISTORY_TURNS
                if self.fixed_chunk
                else len(self._messages) > 18
            ):
                del self._messages[2]
                while len(self._messages) > 2 and self._messages[2]["role"] != "user":
                    del self._messages[2]
        return chunk


# Back-compat name from the first OpenRouter-only revision.
OpenRouterAgent = LLMAgent


def make_agent() -> LLMAgent:
    """Zero-argument factory for ``deploybench run --controller``."""
    return LLMAgent.from_env()


__all__ = ["LLMAgent", "OpenRouterAgent", "make_agent"]
