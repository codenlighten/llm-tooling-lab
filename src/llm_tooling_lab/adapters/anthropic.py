"""Adapter for the Anthropic Messages API over plain httpx.

NOT TESTED AGAINST THE LIVE SERVICE. The request and response shapes follow the public API
documentation and are checked offline against hand-written fixtures only.
Reads ANTHROPIC_API_KEY from the environment; never from code or files.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import httpx

from llm_tooling_lab.adapters._http import post_json, read_key
from llm_tooling_lab.types import (
    JsonObject,
    ModelError,
    ModelResponse,
    Request,
    ToolCall,
    Usage,
)


def build_payload(request: Request) -> JsonObject:
    messages: list[JsonObject] = []
    for m in request.messages:
        if m.role == "tool":
            block = {"type": "tool_result", "tool_use_id": m.tool_call_id, "content": m.content}
            last = messages[-1] if messages else None
            if (
                last
                and isinstance(last["content"], list)
                and last["content"][0]["type"] == "tool_result"
            ):
                last["content"].append(block)
            else:
                messages.append({"role": "user", "content": [block]})
        elif m.role == "assistant":
            blocks: list[JsonObject] = []
            if m.content:
                blocks.append({"type": "text", "text": m.content})
            blocks += [
                {"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments}
                for c in m.tool_calls
            ]
            messages.append({"role": "assistant", "content": blocks})
        else:
            messages.append({"role": "user", "content": m.content})
    payload: JsonObject = {
        "model": request.model,
        "max_tokens": request.max_tokens,
        "temperature": request.temperature,
        "messages": messages,
    }
    if request.system:
        payload["system"] = request.system
    if request.tools:
        payload["tools"] = [
            {"name": t.name, "description": t.description, "input_schema": t.input_schema}
            for t in request.tools
        ]
    return payload


# Anything else (such as "max_tokens", "refusal" or "pause_turn") is not a finished reply.
_FINISHED = (None, "end_turn", "tool_use", "stop_sequence")


def _incomplete(reason: object, has_calls: bool) -> str | None:
    if reason is None and has_calls:
        return "no stop reason given for tool calls"
    return None if reason in _FINISHED else str(reason)


def parse_response(body: Mapping[str, Any]) -> ModelResponse:
    try:
        blocks = body["content"]
        text = "".join(b["text"] for b in blocks if b["type"] == "text")
        calls = tuple(
            ToolCall(b["id"], b["name"], dict(b["input"]))
            for b in blocks
            if b["type"] == "tool_use"
        )
        usage = Usage(int(body["usage"]["input_tokens"]), int(body["usage"]["output_tokens"]))
        reason = body.get("stop_reason")
        return ModelResponse(
            text,
            calls,
            usage,
            str(body.get("model", "")),
            incomplete=_incomplete(reason, bool(calls)),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ModelError(f"unexpected response shape from provider: {exc!r}") from exc


class AnthropicClient:
    def __init__(
        self,
        *,
        api_key_env: str = "ANTHROPIC_API_KEY",
        base_url: str = "https://api.anthropic.com",
        environ: Mapping[str, str] | None = None,
        http: httpx.Client | None = None,
    ) -> None:
        self._key = read_key(api_key_env, environ)
        self._url = base_url.rstrip("/") + "/v1/messages"
        self._http = http or httpx.Client()

    def complete(self, request: Request, *, timeout: float) -> ModelResponse:
        headers = {"x-api-key": self._key, "anthropic-version": "2023-06-01"}
        return parse_response(
            post_json(self._http, self._url, headers, build_payload(request), timeout)
        )
