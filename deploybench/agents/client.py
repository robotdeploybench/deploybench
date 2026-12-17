"""Chat clients for Anthropic, OpenRouter and OpenAI (stdlib HTTP or optional OpenAI SDK)."""

from __future__ import annotations

import http.client
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol

# Match the low effort of the native OpenAI and Anthropic requests. Keep Neon on the two
# Google routes at the standard price. OpenRouter also lists flex and priority tiers.
OPENROUTER_OPTIONS = {
    "google/gemini-4-neon": {
        "reasoning": {"effort": "low"},
        "provider": {"only": ["google-ai-studio", "google-vertex/global"]},
    },
    "x-ai/grok-4.7": {"reasoning": {"effort": "low"}},
}


class ProviderError(RuntimeError):
    """Expose only information the retry scheduler needs. Never log a provider body."""

    def __init__(self, label, status_code, headers=None):
        status_code = status_code if type(status_code) is int else None
        super().__init__(f"{label} HTTP {status_code}")
        self.status_code = status_code
        retry_after = (headers or {}).get("Retry-After", (headers or {}).get("retry-after"))
        self.headers = {} if retry_after is None else {"Retry-After": retry_after}


def _sdk_error(label, exc):
    # Keep the SDK optional, even for clients using Inspect's tool conversion.
    if (status := getattr(exc, "status_code", None)) is not None:
        return ProviderError(label, status, getattr(getattr(exc, "response", None), "headers", None))
    if isinstance(exc, TimeoutError) or type(exc).__name__ == "APITimeoutError":
        return TimeoutError(f"{label} timeout")
    if isinstance(exc, ConnectionError) or type(exc).__name__ == "APIConnectionError":
        return ConnectionError(f"{label} connection failed")
    return RuntimeError(f"{label} {type(exc).__name__}")


class ChatClient(Protocol):
    """Anything that can complete a chat turn with optional tools."""

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]],
        model: str,
        temperature: float | None,
        max_tokens: int,
    ) -> dict[str, Any]: ...


def _chat_body(
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]],
    model: str,
    temperature: float | None,
    max_tokens: int,
) -> dict[str, Any]:
    body = {
        "model": model,
        "messages": messages,
        "tools": tools,
        "tool_choice": "required",
        "parallel_tool_calls": False,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if model == "anthropic/claude-fable-5.2":
        # Fable rejects forced tool use and temperature. A missing tool still costs a decision.
        body["tool_choice"] = "auto"
        del body["temperature"]
    return body


def _timeout_s() -> float:
    return float(
        os.environ.get("DEPLOYBENCH_AGENT_TIMEOUT_S") or os.environ.get("DEPLOYBENCH_OPENROUTER_TIMEOUT_S") or "120"
    )


def provider_from_env() -> str:
    raw = os.environ.get("DEPLOYBENCH_AGENT_PROVIDER", "openrouter").strip().lower()
    if raw not in {"openrouter", "openai", "anthropic"}:
        raise RuntimeError(f"DEPLOYBENCH_AGENT_PROVIDER must be 'openrouter', 'anthropic' or 'openai', got {raw!r}")
    return raw


def transport_from_env(provider: str | None = None) -> str:
    default = "responses" if (provider or provider_from_env()) == "openai" else "http"
    raw = os.environ.get("DEPLOYBENCH_AGENT_TRANSPORT", default).strip().lower()
    if raw not in {"http", "sdk", "responses"}:
        raise RuntimeError(f"DEPLOYBENCH_AGENT_TRANSPORT must be 'http', 'sdk' or 'responses', got {raw!r}")
    return raw


def default_model_for_provider(provider: str) -> str:
    shared = os.environ.get("DEPLOYBENCH_AGENT_MODEL", "").strip()
    if shared:
        return shared
    if provider == "anthropic":
        return "claude-fable-5-2"
    if provider == "openai":
        return os.environ.get("DEPLOYBENCH_OPENAI_MODEL", "gpt-6.3-astra").strip() or "gpt-6.3-astra"
    return (
        os.environ.get("DEPLOYBENCH_OPENROUTER_MODEL", "anthropic/claude-fable-5.2").strip()
        or "anthropic/claude-fable-5.2"
    )


def _openrouter_settings() -> tuple[str, str, dict[str, str]]:
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is required when DEPLOYBENCH_AGENT_PROVIDER=openrouter "
            "(create a key at https://openrouter.ai/)"
        )
    base = os.environ.get("DEPLOYBENCH_OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/")
    headers: dict[str, str] = {}
    site = os.environ.get("DEPLOYBENCH_OPENROUTER_SITE_URL") or None
    app = os.environ.get("DEPLOYBENCH_OPENROUTER_APP_NAME", "deploybench") or None
    if site:
        headers["HTTP-Referer"] = site
    if app:
        headers["X-Title"] = app
    return key, base, headers


def _openai_settings() -> tuple[str, str]:
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "OPENAI_API_KEY is required when DEPLOYBENCH_AGENT_PROVIDER=openai "
            "(create a key at https://platform.openai.com/)"
        )
    base = os.environ.get("DEPLOYBENCH_OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    return key, base


@dataclass
class HttpChatClient:
    """POST /chat/completions against any OpenAI-compatible HTTP endpoint."""

    api_key: str = field(repr=False)
    base_url: str
    label: str = "chat"
    extra_headers: dict[str, str] | None = None
    timeout_s: float = 120.0

    @classmethod
    def from_env(cls) -> HttpChatClient:
        """OpenRouter over HTTP (kept for older call sites)."""
        key, base, headers = _openrouter_settings()
        return cls(
            api_key=key,
            base_url=base,
            label="OpenRouter",
            extra_headers=headers or None,
            timeout_s=_timeout_s(),
        )

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]],
        model: str,
        temperature: float | None,
        max_tokens: int,
    ) -> dict[str, Any]:
        body = _chat_body(messages, tools=tools, model=model, temperature=temperature, max_tokens=max_tokens)
        data = json.dumps(body | OPENROUTER_OPTIONS.get(model, {})).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if self.extra_headers:
            headers.update(self.extra_headers)
        request = urllib.request.Request(
            f"{self.base_url.rstrip('/')}/chat/completions",
            data=data,
            headers=headers,
            method="POST",
        )
        return _send(request, self.timeout_s, self.label)


def _send(request, timeout_s, label):
    # OpenRouter sends blank lines while a model works, which keeps resetting the socket timeout.
    deadline = time.monotonic() + timeout_s
    body = bytearray()
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            while chunk := response.read1():
                body += chunk
                if time.monotonic() > deadline:
                    raise TimeoutError(f"{label} reply exceeded {timeout_s:g} s")
        payload = json.loads(body)
    except urllib.error.HTTPError as exc:
        raise ProviderError(label, exc.code, exc.headers) from None
    except (http.client.HTTPException, ValueError):
        raise ConnectionError(f"{label} sent an incomplete reply") from None
    except urllib.error.URLError as exc:
        error = TimeoutError if isinstance(exc.reason, TimeoutError) else ConnectionError
        raise error(f"{label} request failed") from None
    if not isinstance(payload, dict):
        raise RuntimeError(f"{label} returned non-object JSON: {type(payload)!r}")
    if isinstance(payload.get("error"), dict):
        raise ProviderError(label, payload["error"].get("code"))
    return payload


def _anthropic_part(part):
    if part["type"] == "text":
        return part
    header, _, data = part["image_url"]["url"].partition(",")
    if header not in {"data:image/png;base64", "data:image/jpeg;base64"} or not data:
        raise ValueError("expected an inline camera image")
    return dict(type="image", source=dict(type="base64", media_type=header[5:-7], data=data))


def _anthropic_messages(messages):
    # The sliding window drops old pixels, invalidating any signed thinking
    # blocks. Only reconstruct the public text, actions and their results.
    turns = []
    for msg in messages:
        role, content = msg["role"], msg["content"]
        if role == "tool":
            role = "user"
            blocks = [dict(type="tool_result", tool_use_id=msg["tool_call_id"], content=content)]
        elif isinstance(content, list):
            blocks = [_anthropic_part(part) for part in content]
        else:
            blocks = [dict(type="text", text=content)] if content else []
        for call in msg.get("tool_calls", []):
            fn = call["function"]
            blocks.append(dict(type="tool_use", id=call["id"], name=fn["name"], input=json.loads(fn["arguments"])))
        if not blocks:
            continue
        if turns and turns[-1]["role"] == role:
            turns[-1]["content"].extend(blocks)
        else:
            turns.append(dict(role=role, content=blocks))
    return turns


@dataclass
class AnthropicClient:
    """Native Messages API for the Inspect agent. No SDK retries or prompt caching."""

    api_key: str = field(repr=False)
    timeout_s: float = 120.0

    def complete(self, messages, *, tools, model, temperature, max_tokens):
        body = dict(
            model=model,
            max_tokens=max_tokens,
            output_config={"effort": "low"},
            tools=[
                dict(name=f["name"], description=f["description"], input_schema=f["parameters"])
                for f in (tool["function"] for tool in tools)
            ],
            tool_choice=dict(type="auto", disable_parallel_tool_use=True),
        )
        if messages and messages[0]["role"] == "system":
            body["system"] = messages[0]["content"]
            messages = messages[1:]
        body["messages"] = _anthropic_messages(messages)
        request = urllib.request.Request(
            "https://api.anthropic.com/v1/messages",
            data=json.dumps(body).encode(),
            headers={"x-api-key": self.api_key, "anthropic-version": "2023-06-01", "Content-Type": "application/json"},
        )
        result = _send(request, self.timeout_s, "Anthropic")
        usage = result["usage"]
        tokens = usage["input_tokens"] + usage["output_tokens"]
        message = {"content": ""}
        if result["stop_reason"] == "tool_use":
            message["tool_calls"] = [
                dict(id=b["id"], type="function", function=dict(name=b["name"], arguments=json.dumps(b["input"])))
                for b in result["content"]
                if b["type"] == "tool_use"
            ]
        if result["stop_reason"] in {"tool_use", "end_turn"}:
            message["content"] = "".join(b["text"] for b in result["content"] if b["type"] == "text")
        return dict(
            model=result["model"],
            choices=[dict(message=message)],
            usage=dict(input_tokens=usage["input_tokens"], output_tokens=usage["output_tokens"], total_tokens=tokens),
        )


@dataclass
class OpenAISdkClient:
    """Chat completions via the official ``openai`` Python SDK."""

    api_key: str = field(repr=False)
    base_url: str
    label: str = "openai"
    timeout_s: float = 120.0
    default_headers: dict[str, str] | None = None

    def __post_init__(self) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError(
                "DEPLOYBENCH_AGENT_TRANSPORT=sdk requires the openai package "
                '(install with: pip install "deploybench[llm]" or pip install openai)'
            ) from exc
        kwargs: dict[str, Any] = {
            "api_key": self.api_key,
            "base_url": self.base_url.rstrip("/"),
            "timeout": self.timeout_s,
            "max_retries": 0,
        }
        if self.default_headers:
            kwargs["default_headers"] = self.default_headers
        self._client = OpenAI(**kwargs)

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]],
        model: str,
        temperature: float | None,
        max_tokens: int,
    ) -> dict[str, Any]:
        try:
            response = self._client.chat.completions.create(
                **_chat_body(messages, tools=tools, model=model, temperature=temperature, max_tokens=max_tokens),
                extra_body=OPENROUTER_OPTIONS.get(model),
            )
        except Exception as exc:
            # Inspect persists error messages. Provider bodies can echo credentials.
            raise _sdk_error(f"{self.label} SDK", exc) from None
        if hasattr(response, "model_dump"):
            payload = response.model_dump()
        else:
            payload = json.loads(response.model_dump_json())
        if not isinstance(payload, dict):
            raise RuntimeError(f"{self.label} SDK returned non-object: {type(payload)!r}")
        return payload


class OpenAIResponsesClient(OpenAISdkClient):
    """Use Inspect's chat translation and preserve reasoning items across tool calls."""

    def __post_init__(self):
        super().__post_init__()
        self._outputs = {}
        self.cache_task = False

    def complete(self, messages, *, tools, model, temperature, max_tokens):
        from inspect_robots_agent._responses import (
            _history_call_ids,
            _parse_response,
            _translate_messages,
            _translate_tools,
        )

        ids = _history_call_ids(messages)
        self._outputs = {k: v for k, v in self._outputs.items() if k in ids}
        try:
            items = _translate_messages(messages, self._outputs)
            cache = {}
            if self.cache_task:
                # Only the system instructions, tools and task are stable across decisions.
                items[1]["content"] = [
                    dict(type="input_text", text=messages[1]["content"], prompt_cache_breakpoint={"mode": "explicit"})
                ]
                cache = {"prompt_cache_options": {"mode": "explicit", "ttl": "30m"}}
            result = self._client.responses.create(
                **cache,
                model=model,
                input=items,
                tools=_translate_tools(tools),
                tool_choice="required",
                parallel_tool_calls=False,
                max_output_tokens=max_tokens,
                reasoning={"effort": "low"},
                store=False,
                include=["reasoning.encrypted_content"],
            ).model_dump(by_alias=True, exclude_none=True)
        except Exception as exc:
            raise _sdk_error("OpenAI Responses", exc) from None
        metadata = {"model": result.get("model"), "usage": result.get("usage")}
        if result.get("status") == "incomplete":
            # A valid response that ran out of tokens cannot grant a free resample.
            return {"choices": [{"message": {"content": ""}}], **metadata}
        if result.get("status") != "completed":
            raise RuntimeError("Incomplete OpenAI response. Check the output token budget.")
        message, output = _parse_response(result)
        for call in message.tool_calls:
            self._outputs[call.id] = output
        return {"choices": [{"message": message.raw()}], **metadata}


# Older imports expect this name.
OpenRouterClient = HttpChatClient


def client_from_env(
    *, provider: str | None = None, transport: str | None = None, timeout_s: float | None = None
) -> ChatClient:
    """Build the chat client selected by ``DEPLOYBENCH_AGENT_PROVIDER`` / ``_TRANSPORT``."""
    provider = (provider or provider_from_env()).lower()
    transport = (transport or transport_from_env(provider)).lower()
    timeout = _timeout_s() if timeout_s is None else timeout_s
    if transport == "responses":
        if provider != "openai":
            raise ValueError("responses transport requires OpenAI")
        key, base = _openai_settings()
        return OpenAIResponsesClient(api_key=key, base_url=base, label="OpenAI", timeout_s=timeout)
    if provider == "anthropic":
        if transport != "http":
            raise ValueError("Anthropic requires http transport")
        key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
        if not key:
            raise RuntimeError("ANTHROPIC_API_KEY is required for Anthropic")
        return AnthropicClient(key, timeout)
    if provider == "openrouter":
        key, base, headers = _openrouter_settings()
        label = "OpenRouter"
        if transport == "sdk":
            return OpenAISdkClient(
                api_key=key, base_url=base, label=label, timeout_s=timeout, default_headers=headers or None
            )
        return HttpChatClient(api_key=key, base_url=base, label=label, extra_headers=headers or None, timeout_s=timeout)
    if provider == "openai":
        key, base = _openai_settings()
        label = "OpenAI"
        if transport == "sdk":
            return OpenAISdkClient(api_key=key, base_url=base, label=label, timeout_s=timeout)
        return HttpChatClient(api_key=key, base_url=base, label=label, timeout_s=timeout)
    raise RuntimeError(f"unknown provider {provider!r}")


def assistant_message(completion: dict[str, Any]) -> dict[str, Any]:
    """Pull the first assistant message from a chat completion payload."""
    choices = completion.get("choices")
    if not isinstance(choices, list) or not choices:
        raise RuntimeError("chat completion missing choices")
    message = choices[0].get("message") if isinstance(choices[0], dict) else None
    if not isinstance(message, dict):
        raise RuntimeError("chat choice missing message")
    return message
