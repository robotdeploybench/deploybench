"""The model contract should fail closed before the simulation applies a bad command."""

import io
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch
from urllib.error import HTTPError, URLError

import numpy as np
import pytest

from deploybench.agents.client import HttpChatClient, OpenAIResponsesClient, ProviderError
from deploybench.agents.openrouter import LLMAgent
from deploybench.agents.tools import chunk_from_tool_calls
from deploybench.evaluation import adapters
from deploybench.evaluation.adapters import LingBot
from deploybench.evaluation.design import registry

TASK = "BoxPacking-v0"
GOAL = "Pack one layer."
KWARGS = dict(model="anthropic/claude-fable-5.2", tools=[], temperature=0, max_tokens=512)


def test_signed_tool_context_is_replayed_but_kept_out_of_transcripts():
    client = Mock()
    call = dict(id="fixture", type="function", function={"name": "hold", "arguments": "{}"})
    signature = [{"type": "reasoning.encrypted", "data": "opaque"}]
    client.complete.return_value = {"choices": [{"message": {"tool_calls": [call], "reasoning_details": signature}}]}
    agent = LLMAgent(task_id=TASK, client=client, fixed_chunk=True, chunk_steps=1, instruction=GOAL)
    obs = dict(
        time=0,
        robot_qpos=np.zeros(12),
        robot_qpos_cmd=np.zeros(12),
        tcp_pos=np.zeros((2, 3)),
        tcp_quat=np.tile([1, 0, 0, 0], (2, 1)),
        gripper_cmd=np.zeros(2),
        carton_present=True,
        carton_count=0,
    )
    agent.reset(SimpleNamespace(action_dim=16), obs)
    agent.act(obs)
    agent.act(obs)
    messages = client.complete.call_args.args[0]
    assert messages[1]["content"] == GOAL
    assert next(m for m in messages if m["role"] == "assistant")["reasoning_details"] == signature
    assert "reasoning_details" not in json.dumps(agent.transcript)


def test_openrouter_auto_tool_and_only_redacted_retry_information():
    client = HttpChatClient("test", "https://offline.invalid", timeout_s=17)
    failure = HTTPError("", 429, "private", {"Retry-After": "3", "X-Secret": "private"}, None)
    with patch("urllib.request.urlopen", side_effect=failure) as send, pytest.raises(ProviderError) as caught:
        client.complete([], **KWARGS)
    request = json.loads(send.call_args.args[0].data)
    assert request["tool_choice"] == "auto" and "temperature" not in request
    assert send.call_args.kwargs["timeout"] == 17
    assert caught.value.status_code == 429 and caught.value.headers == {"Retry-After": "3"}
    assert "private" not in str(caught.value)
    with patch("urllib.request.urlopen", side_effect=URLError(TimeoutError("private"))), pytest.raises(TimeoutError):
        client.complete([], **KWARGS)


def test_responses_preserves_rate_limit_and_incomplete_usage(monkeypatch):
    pytest.importorskip("inspect_robots_agent")
    sdk = Mock()
    monkeypatch.setitem(sys.modules, "openai", sdk)
    client = OpenAIResponsesClient("test", "https://offline.invalid", timeout_s=17)
    assert sdk.OpenAI.call_args.kwargs["max_retries"] == 0
    assert sdk.OpenAI.call_args.kwargs["timeout"] == 17
    create = sdk.OpenAI.return_value.responses.create
    exc = RuntimeError("private")
    exc.status_code = 503
    exc.response = SimpleNamespace(headers={"Retry-After": "42"})
    create.side_effect = exc
    with pytest.raises(ProviderError) as caught:
        client.complete([], **KWARGS)
    assert caught.value.status_code == 503 and caught.value.headers == {"Retry-After": "42"}
    create.side_effect = None
    create.return_value.model_dump.return_value = {"status": "incomplete", "usage": {"output_tokens": 512}}
    reply = client.complete([], **KWARGS)
    assert not reply["choices"][0]["message"].get("tool_calls")
    assert reply["usage"] == {"output_tokens": 512}


@pytest.mark.parametrize("override", [dict(qw=0), dict(qw=np.nan), dict(gripper=5), dict(arm=0.5)])
def test_invalid_fixed_pose_holds_whole_interval(override):
    args = dict(x=0.4, y=0.2, z=0, qw=1, qx=0, qy=0, qz=0, gripper=1)
    chunk = chunk_from_tool_calls(
        [{"function": {"name": "set_pose", "arguments": {**args, **override}}}],
        baseline=np.zeros(16),
        n_arms=2,
        default_hold_steps=40,
        fixed=True,
    )
    assert chunk.fallback and chunk.actions == (None,) * 40


def test_yam_molmo_latency_does_not_control_cadence():
    pytest.importorskip("inspect_robots_yam")
    row = registry()["molmoact2"]
    row["options"] = dict(server="http://offline.invalid", hz=30)
    post = Mock(return_value={"actions": np.zeros((30, 14)), "dt_ms": 140})
    ctrl = adapters.YamAct(TASK, row, lambda fn, *a: fn(*a), post, instruction=GOAL, timeout_s=23)
    env = Mock(arm_names=("left", "right"))
    env.embodiment.prefix = "robot/"
    env.embodiment.arms = [SimpleNamespace(gripper_range=[0.05])] * 2
    env.sim.robot_joint_positions.return_value = np.array([0.05, 0.05, 0, 0])
    env.ik.arm_slices = {"left": slice(0, 6), "right": slice(6, 12)}
    env.render.return_value = np.zeros((224, 224, 3), dtype=np.uint8)
    obs = {"robot_qpos": np.arange(12)}
    ctrl.reset(env, obs)
    for _ in range(20):
        ctrl.act(obs)
    post.assert_called_once()
    _, payload, timeout = post.call_args.args
    assert payload["instruction"] == GOAL and timeout == 23
    np.testing.assert_array_equal(payload["state"], np.r_[0:6, 1, 6:12, 0])
    post.return_value = {"actions": [[]]}
    with pytest.raises(adapters.InvalidCommand):
        ctrl.act(obs)
    post.return_value = {"actions": np.zeros((30, 14)), "control_hz": 20}
    with pytest.raises(ValueError, match="policy rate"):
        ctrl.act(obs)


def test_dream_bad_action_and_transport_failure_are_distinct():
    dream = pytest.importorskip("dream")
    pytest.importorskip("cv2")
    from deploybench.policies.dream1.codec import unpack_actions

    with pytest.raises(adapters.InvalidCommand):
        unpack_actions(dict(q_l_chunk=[[0] * 6 + [3]], q_r_chunk=[[0] * 7]))
    client = Mock()
    client.get_action.side_effect = dream.DreamTimeout("test")
    ctrl = adapters.build(TASK, registry()["dream-1"], lambda fn: fn(), None, client, instruction=GOAL, timeout_s=23)
    assert ctrl.prompt == GOAL and ctrl.timeout_s == 23
    ctrl.unpack = unpack_actions
    with pytest.raises(dream.DreamTimeout):
        ctrl._request()
    client.get_action.assert_called_once()
    client.get_action.side_effect = dream.DreamActionError("fixture")
    with pytest.raises(adapters.InvalidCommand):
        ctrl._request()


def test_lingbot_reset_and_stale_session_discard(monkeypatch):
    pytest.importorskip("websockets.sync.client")
    codec = SimpleNamespace(packb=lambda x: x, unpackb=lambda x: x)
    monkeypatch.setitem(sys.modules, "deploy.msgpack_numpy", codec)
    client = LingBot()
    socket = Mock()
    socket.recv.side_effect = [{}, {"action": None}, {"action": [[1]]}, TimeoutError()]
    client.connect = Mock(return_value=socket)
    payload = dict(instruction=GOAL, state=[1], top_cam=1, left_cam=2, right_cam=3)
    result = client("https://example.invalid/act", payload, 30)
    assert result == {"actions": [[1]], "control_hz": 30}
    assert client.connect.call_args.args[0] == "wss://example.invalid"
    reset, frame = (c.args[0] for c in socket.send.call_args_list)
    assert reset == {"reset": True, "robo_name": "molmoact2_yam_abs"}
    assert frame["task"] == GOAL and frame["observation.state"] == [1]
    assert [frame[f"observation.images.{key}"] for key in ("top", "left", "right")] == [1, 2, 3]
    with pytest.raises(TimeoutError):
        client("https://example.invalid/act", payload, 30)
    socket.close.assert_called_once()
    assert client.socket is None


@pytest.mark.parametrize(
    "name,checkpoint,rates",
    [
        ("claude-fable-5.2", "claude-fable-5-2", [8, 40]),
        ("claude-opus-5.5", "claude-opus-5-5", [4, 20]),
        ("claude-opus-5.6", "claude-opus-5-6", [4, 20]),
    ],
)
def test_anthropic_native_vision_and_history(monkeypatch, name, checkpoint, rates):
    from deploybench.agents.client import client_from_env
    from deploybench.evaluation.session import _record_decisions

    monkeypatch.setenv("DEPLOYBENCH_AGENT_PROVIDER", "anthropic")
    monkeypatch.delenv("DEPLOYBENCH_AGENT_MODEL", raising=False)
    monkeypatch.delenv("DEPLOYBENCH_AGENT_TRANSPORT", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        client_from_env()
    monkeypatch.setenv("ANTHROPIC_API_KEY", "private-key")
    if name.startswith("claude-opus-"):
        monkeypatch.setenv("DEPLOYBENCH_AGENT_MODEL", checkpoint)
    row = registry()[name]
    if name == "claude-fable-5.2":
        row["options"] = {"max_tokens": 8192}
    assert _record_decisions(dict(profile="preview", models={name: row}), dict(model=name))
    controller = adapters.build(TASK, row, lambda fn, *a, **kw: fn(*a, **kw), None, timeout_s=17)
    agent = controller.agent
    assert agent.model == LLMAgent.from_env().model == checkpoint
    assert row["usd_per_million"] == rates
    assert agent.provider == "anthropic" and row["credential"] == "ANTHROPIC_API_KEY"
    client = agent._client
    reply = dict(
        model=agent.model,
        stop_reason="tool_use",
        usage=dict(input_tokens=2200, output_tokens=100),
        content=[dict(type="thinking", thinking="hidden"), dict(type="tool_use", id="toolu_1", name="hold", input={})],
    )
    history = [dict(role="system", content="system"), dict(role="user", content=GOAL)]
    current = dict(
        role="user",
        content=[dict(type="text", text="obs")]
        + [dict(type="image_url", image_url=dict(url="data:image/png;base64,YQ==")) for _ in range(3)],
    )
    kwargs = dict(model=agent.model, tools=agent.tools, temperature=None, max_tokens=agent.max_tokens)
    with patch("urllib.request.urlopen") as send:
        response = send.return_value.__enter__.return_value
        response.read1 = io.BytesIO(json.dumps(reply).encode()).read1
        result = client.complete([*history, current], **kwargs)
        request = send.call_args.args[0]
        assert request.full_url == "https://api.anthropic.com/v1/messages"
        assert request.get_header("X-api-key") == "private-key" and not request.has_header("Authorization")
        assert send.call_args.kwargs["timeout"] == 17
        body = json.loads(request.data)
        assert body["model"] == checkpoint
        assert body["max_tokens"] == (8192 if name == "claude-fable-5.2" else 512)
        assert body["system"] == "system" and body["output_config"] == {"effort": "low"}
        assert "temperature" not in body and "input_schema" in body["tools"][0]
        assert body["tool_choice"] == dict(type="auto", disable_parallel_tool_use=True)
        assert result["usage"]["total_tokens"] == 2300
        assert "hidden" not in json.dumps(result)
        history.extend(
            [
                dict(role="user", content="old obs"),
                dict(role="assistant", **result["choices"][0]["message"]),
                dict(role="tool", tool_call_id="toolu_1", content="hold"),
            ]
        )
        response.read1 = io.BytesIO(json.dumps(dict(reply, stop_reason="max_tokens")).encode()).read1
        truncated = client.complete([*history, current], **kwargs)
        assert truncated["usage"] == result["usage"] and not truncated["choices"][0]["message"].get("tool_calls")
        turns = json.loads(send.call_args.args[0].data)["messages"]
        assert turns[1]["content"] == reply["content"][1:]
        assert turns[2]["content"][0] == dict(type="tool_result", tool_use_id="toolu_1", content="hold")
        assert [b["type"] for b in turns[2]["content"][1:]] == ["text", "image", "image", "image"]
        assert turns[2]["content"][-1]["source"]["media_type"] == "image/png"
        send.side_effect = HTTPError("", 429, "private-key", {"Retry-After": "2"}, None)
        with pytest.raises(ProviderError) as err:
            client.complete([*history, current], **kwargs)
        assert err.value.headers == {"Retry-After": "2"} and "private-key" not in str(err.value)
