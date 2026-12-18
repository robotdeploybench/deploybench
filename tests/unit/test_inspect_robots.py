"""Component tests. No simulator sessions, provider requests or Inspect evaluations."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

pytest.importorskip("inspect_robots")
from inspect_robots.compat import assert_compatible
from inspect_robots.policy_adapter import PolicyAdapter
from inspect_robots.rollout import Record
from inspect_robots.types import Action, Observation

from deploybench.agents.openrouter import LLMAgent
from deploybench.agents.tools import TOOLS
from deploybench.core.registry import _resolve, spec
from deploybench.integrations.inspect_robots import __main__ as cli
from deploybench.integrations.inspect_robots import bridge
from deploybench.integrations.inspect_robots.bridge import DEFAULT_TASK, METRICS, NativeEmbodiment, NativeScore
from deploybench.integrations.inspect_robots.policy import AgentPolicy, PoseAdapter, decode, encode


def sensors():
    return {
        "time": 0.0,
        "robot_qpos": np.zeros(6),
        "robot_qpos_cmd": np.zeros(6),
        "tcp_pos": np.zeros((1, 3)),
        "tcp_quat": np.array([[1, 0, 0, 0]]),
        "gripper_cmd": np.array([-1.0]),
        "pad_gap": np.zeros(1),
        "deployed": True,
        "blank_xy": np.zeros(3),
        "target_axis": np.ones(3),
        "box_pos": np.ones(3),
        "panel_pos": np.ones(3),
        "events": [],
        "success": True,
    }


@pytest.fixture
def fake(monkeypatch):
    env = SimpleNamespace(action_dim=8, embodiment=SimpleNamespace(id="fake"), close=Mock())
    module = SimpleNamespace(CONTROL_DT=0.05, make_env=Mock(return_value=env))
    monkeypatch.setattr(bridge, "import_module", lambda path: module)
    return env


@pytest.mark.parametrize("task_id", METRICS)
def test_task_contract(fake, tmp_path, task_id):
    agent = LLMAgent(task_id=task_id)
    env = NativeEmbodiment(agent, tmp_path)
    try:
        task = env.task([0, 42], epochs=2)
        assert task.max_steps == round(env.seconds * 20)
        assert [s.init_seed for s in task.scenes] == [0, 42]
        assert task.scorer.name == METRICS[task_id]
        assert_compatible(AgentPolicy(agent, env.info), env, task)
        assert set(env.info.observation_space.state_keys) == set(_resolve(spec(task_id).env_spec).names(False))
        with pytest.raises(ValueError):
            env.task([0, 0])
    finally:
        env.close()
    fake.close.assert_called_once()


@pytest.mark.parametrize("dim", [8, 16])
def test_action_encoding(dim):
    assert decode(encode(None, dim), dim) is None
    data = np.arange(dim, dtype=float)
    np.testing.assert_array_equal(decode(encode(data, dim), dim), data)
    for values in [np.zeros(dim), np.full(dim + 1, np.nan), np.full(dim + 1, 0.5)]:
        with pytest.raises(ValueError):
            decode(Action(values), dim)


@pytest.mark.parametrize("terminal", [True, False])
def test_step_protocol(fake, tmp_path, monkeypatch, terminal):
    def steps(path, seconds, seed, **kwargs):
        assert seed == 0 and seconds == 0.1
        assert kwargs["make_env"]() is fake
        command = yield None, sensors()
        assert command is None
        command = yield None, sensors()
        np.testing.assert_array_equal(command, np.arange(8))
        return path, sensors(), terminal

    monkeypatch.setattr(bridge, "controller_steps", steps)
    agent = LLMAgent(task_id=DEFAULT_TASK)
    env = NativeEmbodiment(agent, tmp_path, seconds=0.1)
    obs = env.reset(env.task([0]).scenes[0], seed=912)
    assert set(obs.state) == env.info.observation_space.state_keys
    assert "blank_xy" in obs.state and "box_pos" not in obs.state
    assert not env.step(encode(None, 8)).terminated
    end = env.step(encode(np.arange(8), 8))
    assert end.terminated == terminal and end.truncated != terminal
    assert end.info["native_run"] == str(tmp_path / "native" / "0001-seed-0")
    with pytest.raises(RuntimeError):
        env.step(encode(None, 8))
    env.close()


def test_tools_history_and_reset(fake, tmp_path):
    client = Mock()

    def response(name, args):
        call = {"id": "one", "type": "function", "function": {"name": name, "arguments": args}}
        return {"choices": [{"message": {"tool_calls": [call]}}], "usage": {"total_tokens": 11}}

    client.complete.side_effect = [response("hold", '{"hold_steps":2}'), response("set_pose", "{"), TimeoutError()]
    agent = LLMAgent(task_id=DEFAULT_TASK, client=client)
    env = NativeEmbodiment(agent, tmp_path)
    policy = AgentPolicy(agent, env.info)
    scene = env.task([0]).scenes[0]
    obs = Observation(state=sensors())
    policy.reset(scene)
    for _ in range(3):
        assert decode(policy.act(obs).actions[0], 8) is None
    assert client.complete.call_count == 2
    messages = client.complete.call_args.args[0]
    assert messages[-2]["role"] == "tool" and messages[-2]["tool_call_id"] == "one"
    assert "box_pos" not in str(messages) and "panel_pos" not in str(messages)
    assert agent.stats()["fallback_holds"] == 1 and agent.stats()["total_tokens"] == 22
    policy.reset(scene)
    assert policy.transcript() == []
    with pytest.raises(TimeoutError):
        policy.act(obs)
    assert len(client.complete.call_args.args[0]) == 3
    assert agent.stats()["model_calls"] == 1
    adapter = PoseAdapter(DEFAULT_TASK)
    adapter.bind(env.info)
    assert isinstance(adapter, PolicyAdapter)
    assert adapter.tools.schemas() == TOOLS
    assert "box_pos" not in str(adapter.observation_lines(obs))
    result = adapter.tools.execute("hold", '{"hold_steps":3}', obs)
    assert len(result.chunk) == 3 and all(decode(a, 8) is None for a in result.chunk.actions)
    env.close()


def test_scoring_requires_verified_native_evidence(tmp_path, monkeypatch):
    score = NativeScore(DEFAULT_TASK)
    record = Record(scene_id="0", epoch=1, seed=123)
    record.steps.append(SimpleNamespace(result=SimpleNamespace(info={"native_run": str(tmp_path)})))
    monkeypatch.setattr(bridge, "verify_run", lambda path: (False, ["tampered"]))
    with pytest.raises(ValueError, match="tampered"):
        score(record, None)
    monkeypatch.setattr(bridge, "verify_run", lambda path: (True, []))
    manifest = {"task_id": DEFAULT_TASK, "protocol": {"seed": 0}}
    summary = {"metrics": {score.name: 1}, "counts": {}}
    monkeypatch.setattr(bridge, "read_run", lambda path: (manifest, [], summary))
    assert score(record, None).value == 1
    assert record.metadata["trial_seed"] == 123 and record.metadata["physics_seed"] == 0
    manifest["protocol"]["seed"] = 42
    with pytest.raises(ValueError, match="does not match"):
        score(record, None)


def test_check_no_requests_or_outputs(fake, tmp_path, monkeypatch, capsys):
    # CI disables dotenv globally. This test reads only the synthetic file in tmp_path.
    monkeypatch.delenv("PYTHON_DOTENV_DISABLED", raising=False)
    monkeypatch.chdir(tmp_path)
    for key in ("DEPLOYBENCH_AGENT_MODEL", "DEPLOYBENCH_AGENT_PROVIDER", "OPENAI_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    (tmp_path / ".env").write_text(
        "DEPLOYBENCH_AGENT_PROVIDER=openai\nOPENAI_API_KEY=dummy-value\nDEPLOYBENCH_AGENT_MODEL=test-model\n"
    )
    monkeypatch.setattr(cli, "inspect_eval", Mock(side_effect=AssertionError))
    monkeypatch.setattr(cli, "client_from_env", Mock(side_effect=AssertionError))
    assert cli.main(["--check"]) == 0
    text = capsys.readouterr().out
    assert "dummy-value" not in text and "test-model" in text and "OPENAI_API_KEY present" in text
    assert not (tmp_path / "native").exists()
    monkeypatch.setenv("DEPLOYBENCH_AGENT_MODEL", "override-model")
    assert cli.main(["--check"]) == 0
    assert "override-model" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        cli.main(["--run", "--out", str(tmp_path)])


def test_report_counts_missing_scores():
    log = SimpleNamespace(
        eval=SimpleNamespace(task=DEFAULT_TASK, policy_checkpoint="test"),
        status="error",
        error="failed",
        results=SimpleNamespace(total_trials=2),
        samples=[
            SimpleNamespace(scene_id="0", error="failed", trial_metadata=[], epochs=({METRICS[DEFAULT_TASK]: 1}, {}))
        ],
    )
    result = cli.report(log, METRICS[DEFAULT_TASK])
    assert result["scored"] == result["unscored"] == 1 and result["mean_per_scored"] == 1


def test_session_iterator_cleanup_and_delivery(fake, tmp_path):
    """Exercise only the coroutine boundary with a stub clock and synthetic records."""
    fake.sim = SimpleNamespace(device_name="stub")
    fake.backend_name = "mujoco"
    fake.process = SimpleNamespace(time=0.05, counts={}, finalize=Mock(return_value=[]))
    fake.stop_on_terminated = True
    fake.reset = Mock(return_value=(sensors(), {"events": []}))
    fake.step = Mock(return_value=(sensors(), 0, True, False, {"events": []}))
    agent = LLMAgent(task_id=DEFAULT_TASK)
    env = NativeEmbodiment(agent, tmp_path)
    env.summarize = Mock(return_value={})
    env.reset(env.task([0]).scenes[0], seed=999)
    fake.reset.assert_called_once_with(seed=0)
    assert env.step(encode(None, 8)).terminated
    fake.step.assert_called_once_with(None)
    fake.process.finalize.assert_called_once_with()
    env.summarize.assert_called_once()
    assert env.summarize.call_args.args[0][-1]["steps"] == 1
    env.close()
    fake.close.assert_called_once()


def test_native_dispatch_closes_on_client_failure(monkeypatch, tmp_path):
    from deploybench.tasks.common import runner

    cleanup = Mock()

    def prompt(*args, **kwargs):
        try:
            yield SimpleNamespace(act=Mock(side_effect=TimeoutError)), {}
        finally:
            cleanup()

    monkeypatch.setattr(runner, "controller_steps", prompt)
    with pytest.raises(TimeoutError):
        runner.run_controller_session(tmp_path, 1, 0)
    cleanup.assert_called_once()


def test_cli_preserves_client_settings_and_secrets(monkeypatch, tmp_path):
    from deploybench.agents.client import client_from_env

    monkeypatch.setenv("DEPLOYBENCH_AGENT_PROVIDER", "openrouter")
    monkeypatch.setenv("DEPLOYBENCH_AGENT_TRANSPORT", "http")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-value")
    assert "test-value" not in repr(client_from_env())
    monkeypatch.delenv("OPENROUTER_API_KEY")
    with pytest.raises(SystemExit):
        cli.main(["--run", "--env-file", str(tmp_path / "absent"), "--out", str(tmp_path / "unused")])
    assert not (tmp_path / "unused").exists()


def test_native_and_inspect_prompt_encoding_match():
    from deploybench.agents.serialize import jsonable

    for value in (True, False, 1.23445, 1):
        assert jsonable(np.asarray(value)) == jsonable(value)
        assert type(jsonable(np.asarray(value))) is type(jsonable(value))


def test_pose_adapter_preserves_the_other_arm(fake, tmp_path):
    fake.action_dim = 16
    env = NativeEmbodiment(LLMAgent(task_id=DEFAULT_TASK), tmp_path)
    adapter = PoseAdapter(DEFAULT_TASK)
    adapter.bind(env.info)
    state = sensors()
    for key in ("tcp_pos", "tcp_quat", "gripper_cmd"):
        state[key] = np.repeat(state[key], 2, axis=0)
    arguments = '{"arm":1,"x":0.3,"y":0.2,"z":0.4,"qw":1,"qx":0,"qy":0,"qz":0,"gripper":1,"hold_steps":2}'
    result = adapter.tools.execute("set_pose", arguments, Observation(state=state))
    assert len(result.chunk) == 2
    np.testing.assert_array_equal(
        decode(result.chunk.actions[0], 16), [0, 0, 0, 1, 0, 0, 0, -1, 0.3, 0.2, 0.4, 1, 0, 0, 0, 1]
    )
    env.close()


def test_required_cameras_and_freshness(fake, tmp_path):
    from deploybench.core.observations import YAM_CAMERAS

    fake.scene = SimpleNamespace(cameras=["top"])
    client = Mock()
    agent = LLMAgent(client=client)
    with pytest.raises(ValueError, match="Missing RGB cameras"):
        NativeEmbodiment(agent, tmp_path, vision=True)
    fake.scene.cameras = tuple(YAM_CAMERAS.values())
    env = NativeEmbodiment(agent, tmp_path, vision=True)
    policy = AgentPolicy(agent, env.info)
    for times in ({}, {"overhead": -1}):
        with pytest.raises(ValueError, match="Missing or stale"):
            policy.act(
                Observation(state=sensors(), images={"overhead": np.zeros((384, 512, 3), np.uint8)}, image_times=times)
            )
    client.complete.assert_not_called()
    env.close()


@pytest.mark.parametrize("cache", [True, False])
def test_responses_multimodal_history(monkeypatch, cache):
    openai = pytest.importorskip("openai")
    from deploybench.agents.client import client_from_env

    sdk = Mock()
    monkeypatch.setattr(openai, "OpenAI", Mock(return_value=sdk))
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    client = client_from_env(provider="openai", transport="responses")
    client.cache_task = cache
    output = [
        {"type": "reasoning", "encrypted_content": "opaque"},
        {"type": "function_call", "call_id": "c1", "name": "hold", "arguments": "{}"},
    ]
    sdk.responses.create.return_value.model_dump.return_value = {
        "status": "completed",
        "output": output,
        "usage": {"total_tokens": 123},
    }
    agent = LLMAgent(client=client, provider="openai", transport="responses", chunk_steps=1)
    agent.reset(SimpleNamespace(action_dim=8), sensors())
    for url in ("frame1", "frame2"):
        agent.act(sensors(), image_parts=[{"type": "image_url", "image_url": {"url": url}}])
    params = sdk.responses.create.call_args.kwargs
    sdk.responses.create.return_value.model_dump.assert_called_with(by_alias=True, exclude_none=True)
    if cache:
        assert params["prompt_cache_options"] == {"mode": "explicit", "ttl": "30m"}
        assert params["input"][1]["content"][0]["prompt_cache_breakpoint"] == {"mode": "explicit"}
        assert "prompt_cache_breakpoint" not in str(params["input"][2:])
    else:
        assert "prompt_cache_options" not in params
    assert params["store"] is False and params["max_output_tokens"] == agent.max_tokens
    assert params["tool_choice"] == "required" and not params["parallel_tool_calls"]
    assert params["input"][-1]["content"][-1] == {"type": "input_image", "image_url": "frame2"}
    assert "frame1" not in str(params)
    assert params["input"][-4:-2] == output
    assert params["input"][-2]["type"] == "function_call_output"
    assert agent.stats()["total_tokens"] == 246
    assert "opaque" not in str(agent.transcript)
