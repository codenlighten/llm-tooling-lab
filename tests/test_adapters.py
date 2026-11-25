"""Offline checks of the optional adapters' request/response translation. A mock transport stands
in for the network: nothing here contacts a provider, so none of it shows the adapters work live."""

import json

import httpx
import pytest

from llm_tooling_lab import Message, ModelError, Request, ToolCall, TransientModelError
from llm_tooling_lab.adapters import anthropic, openai_compat
from llm_tooling_lab.types import ConfigError, ModelTimeout, ToolSpec

REQ = Request(
    model="m",
    system="sys",
    messages=(
        Message("user", "go"),
        Message("assistant", "", (ToolCall("a", "add", {"a": 1}), ToolCall("b", "add", {"a": 2}))),
        Message("tool", "1", tool_call_id="a"),
        Message("tool", "2", tool_call_id="b"),
    ),
    tools=(ToolSpec("add", "adds", {"type": "object"}),),
)


def test_missing_key_error_names_the_variable() -> None:
    with pytest.raises(ConfigError, match="ANTHROPIC_API_KEY"):
        anthropic.AnthropicClient(environ={})
    with pytest.raises(ConfigError, match="OPENAI_API_KEY"):
        openai_compat.OpenAICompatClient(environ={})


def test_anthropic_payload_groups_tool_results_into_one_user_turn() -> None:
    p = anthropic.build_payload(REQ)
    assert p["system"] == "sys" and p["tools"][0]["input_schema"] == {"type": "object"}
    assert [m["role"] for m in p["messages"]] == ["user", "assistant", "user"]
    assert [b["tool_use_id"] for b in p["messages"][2]["content"]] == ["a", "b"]


def test_anthropic_parse() -> None:
    body = {
        "model": "m",
        "content": [
            {"type": "text", "text": "hi"},
            {"type": "tool_use", "id": "t", "name": "add", "input": {"a": 1}},
        ],
        "usage": {"input_tokens": 7, "output_tokens": 3},
    }
    r = anthropic.parse_response(body)
    assert r.text == "hi" and r.tool_calls[0].arguments == {"a": 1} and r.usage.total == 10
    with pytest.raises(ModelError, match="unexpected response shape"):
        anthropic.parse_response({"content": []})


def test_openai_payload_and_parse() -> None:
    p = openai_compat.build_payload(REQ)
    assert p["messages"][0] == {"role": "system", "content": "sys"}
    assert json.loads(p["messages"][2]["tool_calls"][0]["function"]["arguments"]) == {"a": 1}
    assert p["messages"][3]["role"] == "tool"
    body = {
        "choices": [
            {
                "message": {
                    "content": None,
                    "tool_calls": [
                        {"id": "t", "function": {"name": "add", "arguments": '{"a": 2}'}}
                    ],
                }
            }
        ],
        "usage": {"prompt_tokens": 5, "completion_tokens": 2},
    }
    r = openai_compat.parse_response(body)
    assert r.tool_calls[0].arguments == {"a": 2} and r.usage.input_tokens == 5
    body["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = "[1]"  # type: ignore[index]
    with pytest.raises(ModelError):
        openai_compat.parse_response(body)


@pytest.mark.parametrize(
    ("status", "expected"),
    [(429, TransientModelError), (503, TransientModelError), (401, ModelError)],
)
def test_http_status_maps_to_retryable_or_permanent(status: int, expected: type[Exception]) -> None:
    http = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(status, text="x")))
    client = openai_compat.OpenAICompatClient(environ={"OPENAI_API_KEY": "k"}, http=http)
    with pytest.raises(expected) as info:
        client.complete(REQ, timeout=1)
    assert (status == 401) == (type(info.value) is ModelError)


def test_timeout_maps_to_model_timeout_and_key_never_in_errors() -> None:
    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    client = anthropic.AnthropicClient(
        environ={"ANTHROPIC_API_KEY": "sekrit"},
        http=httpx.Client(transport=httpx.MockTransport(boom)),
    )
    with pytest.raises(ModelTimeout) as info:
        client.complete(REQ, timeout=1)
    assert "sekrit" not in str(info.value)


def test_headers_carry_the_key_from_the_environment() -> None:
    seen: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(request.headers)
        return httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": "ok"}],
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )

    client = anthropic.AnthropicClient(
        environ={"ANTHROPIC_API_KEY": "abc"},
        http=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    assert client.complete(REQ, timeout=1).text == "ok"
    assert seen["x-api-key"] == "abc"
