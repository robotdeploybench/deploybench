"""LLM agent tools, providers, and chunk loop without network or a simulator."""

import io
import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from deploybench.agents.client import HttpChatClient, OpenAISdkClient, client_from_env
from deploybench.agents.openrouter import LLMAgent, OpenRouterAgent, make_agent
from deploybench.agents.tools import (
    TOOLS,
    apply_hold,
    apply_set_pose,
    chunk_from_tool_calls,
    extract_tool_calls,
    parse_tool_arguments,
    pose_from_sensors,
)
from deploybench.tasks.common.runner import controller_card, make_controller


def _sensors(*, n_arms: int = 1) -> dict:
    return {
        "time": 1.0,
        "robot_qpos": np.zeros(6 * n_arms),
        "robot_qpos_cmd": np.zeros(6 * n_arms),
        "tcp_pos": np.array([[0.1, 0.2, 0.3]] * n_arms, dtype=float),
        "tcp_quat": np.array([[1.0, 0.0, 0.0, 0.0]] * n_arms, dtype=float),
        "gripper_cmd": np.full(n_arms, -1.0),
        "pad_gap": np.full(n_arms, 0.05),
        "blank_xy": np.array([0.0, 0.0]),
        "target_pos": np.array([0.4, 0.0, 0.3]),
        "target_axis": np.array([0.0, 0.0, 1.0]),
    }


class _ScriptedClient:
    def __init__(self, replies: list[dict]):
        self.replies = list(replies)
        self.calls: list[dict] = []

    def complete(self, messages, *, tools, model, temperature, max_tokens):
        self.calls.append(
            {
                "messages": messages,
                "tools": tools,
                "model": model,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        )
        if not self.replies:
            raise AssertionError("unexpected chat call")
        return self.replies.pop(0)


def _completion(tool_name: str, arguments: dict) -> dict:
    import json

    return {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": tool_name, "arguments": json.dumps(arguments)},
                        }
                    ],
                }
            }
        ]
    }


def test_tool_schemas_expose_set_pose_and_hold():
    names = {t["function"]["name"] for t in TOOLS}
    assert names == {"set_pose", "hold"}


def test_set_pose_merges_into_dual_arm_baseline():
    baseline = np.arange(16, dtype=float)
    chunk = apply_set_pose(
        {"x": 1, "y": 2, "z": 3, "qw": 0, "qx": 0, "qy": 0, "qz": 1, "gripper": 1, "arm": 1, "hold_steps": 3},
        n_arms=2,
        baseline=baseline,
        default_hold_steps=10,
    )
    assert len(chunk.actions) == 3
    first = chunk.actions[0]
    assert first is not None
    np.testing.assert_allclose(first[:8], baseline[:8])
    np.testing.assert_allclose(first[8:11], [1, 2, 3])
    np.testing.assert_allclose(first[11:15], [0, 0, 0, 1])
    assert first[15] == 1.0


def test_hold_emits_none_actions():
    chunk = apply_hold({"hold_steps": 4, "reason": "wait"}, default_hold_steps=10)
    assert chunk.actions == (None, None, None, None)
    assert chunk.detail == "wait"


def test_parse_and_extract_tool_calls():
    assert parse_tool_arguments('{"x": 1}') == {"x": 1}
    message = {
        "tool_calls": [{"type": "function", "function": {"name": "hold", "arguments": "{}"}}],
    }
    assert extract_tool_calls(message)[0]["function"]["name"] == "hold"
    legacy = extract_tool_calls({"function_call": {"name": "hold", "arguments": "{}"}})
    assert legacy[0]["function"]["name"] == "hold"


def test_unknown_tool_falls_back_to_hold():
    chunk = chunk_from_tool_calls(
        [{"function": {"name": "fly", "arguments": "{}"}}],
        n_arms=1,
        baseline=np.zeros(8),
        default_hold_steps=2,
    )
    assert chunk.tool == "hold"
    assert chunk.actions == (None, None)


def test_agent_replays_chunk_then_replans():
    client = _ScriptedClient(
        [
            _completion(
                "set_pose",
                {"x": 0.5, "y": 0.0, "z": 0.2, "qw": 1, "qx": 0, "qy": 0, "qz": 0, "gripper": -1, "hold_steps": 2},
            ),
            _completion("hold", {"hold_steps": 1, "reason": "settle"}),
        ]
    )
    agent = LLMAgent(task_id="BoxFolding-v0", chunk_steps=2, client=client, model="test/model")
    env = SimpleNamespace(action_dim=8)
    sample = _sensors() | {
        "cargo_pos": np.zeros(3),
        "pin_pos": np.zeros(3),
        "camera_latency": 0.05,
    }
    agent.reset(env, sample)
    a0 = agent.act(sample)
    a1 = agent.act(sample)
    assert a0 is not None and a1 is not None
    np.testing.assert_allclose(a0[:3], [0.5, 0.0, 0.2])
    np.testing.assert_array_equal(a0, a1)
    assert len(client.calls) == 1
    assert agent.act(sample) is None
    assert len(client.calls) == 2
    assert agent.state.startswith("hold:")
    card = controller_card(agent)
    assert card.kind == "llm"
    assert card.config["provider"] == "openrouter"
    assert card.config["transport"] == "http"
    assert OpenRouterAgent is LLMAgent


def test_make_agent_reads_openrouter_env(monkeypatch):
    monkeypatch.setenv("DEPLOYBENCH_AGENT_PROVIDER", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    monkeypatch.setenv("DEPLOYBENCH_AGENT_MODEL", "openai/gpt-4.1-mini")
    monkeypatch.setenv("DEPLOYBENCH_AGENT_TASK", "BoxFolding-v0")
    monkeypatch.setenv("DEPLOYBENCH_AGENT_CHUNK_STEPS", "7")
    agent = make_agent()
    assert agent.model == "openai/gpt-4.1-mini"
    assert agent.chunk_steps == 7
    assert agent.provider == "openrouter"
    resolved = make_controller("deploybench.agents.openrouter:make_agent")
    assert resolved.model == "openai/gpt-4.1-mini"


def test_make_agent_reads_openai_env(monkeypatch):
    monkeypatch.setenv("DEPLOYBENCH_AGENT_PROVIDER", "openai")
    monkeypatch.setenv("DEPLOYBENCH_AGENT_TRANSPORT", "http")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai")
    monkeypatch.delenv("DEPLOYBENCH_AGENT_MODEL", raising=False)
    monkeypatch.setenv("DEPLOYBENCH_OPENAI_MODEL", "gpt-4.1-mini")
    agent = make_agent()
    assert agent.provider == "openai"
    assert agent.transport == "http"
    assert agent.model == "gpt-4.1-mini"
    client = client_from_env(provider="openai", transport="http")
    assert isinstance(client, HttpChatClient)
    assert client.base_url == "https://api.openai.com/v1"
    assert client.api_key == "sk-openai"


def test_openai_sdk_transport_uses_sdk_client(monkeypatch):
    monkeypatch.setenv("DEPLOYBENCH_AGENT_PROVIDER", "openai")
    monkeypatch.setenv("DEPLOYBENCH_AGENT_TRANSPORT", "sdk")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai")
    fake_openai = MagicMock()
    fake_response = MagicMock()
    fake_response.model_dump.return_value = _completion("hold", {"hold_steps": 1})
    fake_openai.OpenAI.return_value.chat.completions.create.return_value = fake_response
    monkeypatch.setitem(__import__("sys").modules, "openai", fake_openai)
    client = client_from_env(provider="openai", transport="sdk")
    assert isinstance(client, OpenAISdkClient)
    payload = client.complete([], tools=TOOLS, model="gpt-4.1-mini", temperature=0.0, max_tokens=64)
    assert "choices" in payload
    fake_openai.OpenAI.assert_called_once()
    assert fake_openai.OpenAI.call_args.kwargs["api_key"] == "sk-openai"


@pytest.mark.parametrize("transport", ["http", "sdk"])
def test_openrouter_models_request_low_effort(monkeypatch, transport):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or")
    kwargs = dict(tools=TOOLS, model="google/gemini-4-neon", temperature=0.0, max_tokens=512)
    if transport == "http":
        with patch("urllib.request.urlopen") as send:
            response = send.return_value.__enter__.return_value
            response.read1 = io.BytesIO(json.dumps(_completion("hold", {"hold_steps": 1})).encode()).read1
            client_from_env(provider="openrouter", transport="http").complete([], **kwargs)
            body = json.loads(send.call_args.args[0].data)
    else:
        fake = MagicMock()
        create = fake.OpenAI.return_value.chat.completions.create
        create.return_value.model_dump.return_value = _completion("hold", {"hold_steps": 1})
        monkeypatch.setitem(__import__("sys").modules, "openai", fake)
        client_from_env(provider="openrouter", transport="sdk").complete([], **kwargs)
        body = create.call_args.kwargs["extra_body"]
    assert body["reasoning"] == {"effort": "low"}
    assert body["provider"] == {"only": ["google-ai-studio", "google-vertex/global"]}


@pytest.mark.parametrize("chunks, error", [([b"\n"] * 3, TimeoutError), ([b"\n\n"], ConnectionError)])
def test_blank_keepalives_end_in_a_retryable_error(monkeypatch, chunks, error):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or")
    client = client_from_env(provider="openrouter", transport="http", timeout_s=5)
    ticks = iter([0, 2, 4, 6])
    monkeypatch.setattr("deploybench.agents.client.time.monotonic", lambda: next(ticks))
    with patch("urllib.request.urlopen") as send, pytest.raises(error):
        send.return_value.__exit__.return_value = False
        send.return_value.__enter__.return_value.read1.side_effect = [*chunks, b""]
        client.complete([], tools=TOOLS, model="x-ai/grok-4.7", temperature=0.0, max_tokens=64)


def test_sdk_transport_without_package_errors(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai")
    monkeypatch.setitem(__import__("sys").modules, "openai", None)
    with pytest.raises(RuntimeError, match="openai package"):
        OpenAISdkClient(api_key="sk", base_url="https://api.openai.com/v1")


def test_pose_from_sensors_matches_runner_layout():
    action = pose_from_sensors(_sensors(n_arms=2), 2)
    assert action.shape == (16,)
    np.testing.assert_allclose(action[0:3], [0.1, 0.2, 0.3])


def test_from_env_requires_api_key(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        HttpChatClient.from_env()
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        client_from_env(provider="openai", transport="http")


@pytest.mark.parametrize("steps", [20, 40])
def test_fixed_decisions_and_two_turn_history(steps):
    client = _ScriptedClient([_completion("hold", {"hold_steps": 1}) for _ in range(4)])
    agent = LLMAgent(chunk_steps=steps, fixed_chunk=True, client=client)
    agent.reset(SimpleNamespace(action_dim=8), _sensors())
    for _ in range(4 * steps):
        agent.act(_sensors())
    assert [t["step"] for t in agent.transcript] == [0, steps, 2 * steps, 3 * steps]
    last = client.calls[-1]
    assert all("hold_steps" not in t["function"]["parameters"]["properties"] for t in last["tools"])
    assert len([m for m in last["messages"][2:] if m["role"] == "user"]) == 3
    assert "\n" not in last["messages"][-1]["content"]
    assert "hold_steps" in TOOLS[0]["function"]["parameters"]["properties"]


def test_default_direct_openai_model(monkeypatch):
    monkeypatch.setenv("DEPLOYBENCH_AGENT_PROVIDER", "openai")
    for k in ("DEPLOYBENCH_AGENT_MODEL", "DEPLOYBENCH_OPENAI_MODEL", "DEPLOYBENCH_AGENT_TRANSPORT"):
        monkeypatch.delenv(k, raising=False)
    agent = make_agent()
    assert agent.model == "gpt-6.3-astra" and agent.transport == "responses"


def test_default_openrouter_model(monkeypatch):
    from deploybench.agents.client import default_model_for_provider

    monkeypatch.delenv("DEPLOYBENCH_AGENT_MODEL", raising=False)
    monkeypatch.delenv("DEPLOYBENCH_OPENROUTER_MODEL", raising=False)
    assert default_model_for_provider("openrouter") == "anthropic/claude-fable-5.2"


def test_all_work_order_llms_share_two_previous_text_decisions_and_reset():
    import json

    from deploybench.evaluation.adapters import Vision
    from deploybench.evaluation.design import CHAT, design

    plan = design(list(CHAT), {"profile": "preview"})
    assert plan["agent"]["history_turns"] == 2
    task = "BoxPacking-v0"
    goal = plan["agent"]["goals"][task]
    obs = dict(_sensors(n_arms=2), carton_present=True, carton_count=0)
    env = SimpleNamespace(action_dim=16)
    parts = [{"type": "image_url", "image_url": {"url": "current-view"}}]
    for row in plan["models"].values():
        client = _ScriptedClient([_completion("hold", {}) for _ in range(5)])
        agent = Vision(task, row, client, instruction=goal).agent
        agent.reset(env, obs)
        assert row["history_turns"] == agent.config["history_turns"] == 2
        for _ in range(4 * 40):
            agent.act(obs, image_parts=parts)
        messages = client.calls[-1]["messages"]
        assert messages[0]["content"] == plan["agent"]["prompt"] and messages[1]["content"] == goal
        history = messages[2:-1]
        assert [m["role"] for m in history] == ["user", "assistant", "tool"] * 2
        assert [json.loads(m["content"])["step"] for m in history[::3]] == [40, 80]
        assert "current-view" not in str(history) and messages[-1]["content"][1:] == parts
        agent.reset(env, obs)
        agent.act(obs, image_parts=parts)
        assert len(client.calls[-1]["messages"]) == 3
