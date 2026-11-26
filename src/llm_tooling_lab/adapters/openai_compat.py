"""Adapter for OpenAI-compatible chat-completions endpoints over plain httpx.

NOT TESTED AGAINST ANY LIVE SERVICE. Shapes follow the widely used chat-completions format and
are checked offline against hand-written fixtures only. Compatible servers differ in details.
Reads the key from an environment variable (OPENAI_API_KEY by default); never from code or files.
"""

from __future__ import annotations

import json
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
    if request.system:
        messages.append({"role": "system", "content": request.system})
    for m in request.messages:
        if m.role == "tool":
            messages.append({"role": "tool", "tool_call_id": m.tool_call_id, "content": m.content})
        elif m.role == "assistant":
            msg: JsonObject = {"role": "assistant", "content": m.content or None}
            if m.tool_calls:
                msg["tool_calls"] = [
                    {
                        "id": c.id,
                        "type": "function",
                        "function": {"name": c.name, "arguments": json.dumps(c.arguments)},
                    }
                    for c in m.tool_calls
                ]
            messages.append(msg)
        else:
            messages.append({"role": "user", "content": m.content})
    payload: JsonObject = {
        "model": request.model,
        "messages": messages,
        "max_tokens": request.max_tokens,
        "temperature": request.temperature,
    }
    if request.tools:
        payload["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.input_schema,
                },
            }
            for t in request.tools
        ]
    return payload


# Anything else (such as "length" or "content_filter") means the reply was cut off or withheld.
# Some compatible servers send no reason at all. A text reply is then taken as finished, but tool
# calls are not run unless the provider says the reply is complete.
_FINISHED = (None, "stop", "tool_calls", "function_call")


def _incomplete(reason: object, has_calls: bool) -> str | None:
    if reason is None and has_calls:
        return "no finish reason given for tool calls"
    return None if reason in _FINISHED else str(reason)


def parse_response(body: Mapping[str, Any]) -> ModelResponse:
    try:
        msg = body["choices"][0]["message"]
        calls = []
        for c in msg.get("tool_calls") or []:
            args = json.loads(c["function"]["arguments"])
            if not isinstance(args, dict):
                raise ValueError("tool arguments must be a JSON object")
            calls.append(ToolCall(c["id"], c["function"]["name"], args))
        usage = Usage(int(body["usage"]["prompt_tokens"]), int(body["usage"]["completion_tokens"]))
        reason = body["choices"][0].get("finish_reason")
        return ModelResponse(
            msg.get("content") or "",
            tuple(calls),
            usage,
            str(body.get("model", "")),
            incomplete=_incomplete(reason, bool(calls)),
        )
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise ModelError(f"unexpected response shape from provider: {exc!r}") from exc


class OpenAICompatClient:
    def __init__(
        self,
        *,
        base_url: str = "https://api.openai.com/v1",
        api_key_env: str = "OPENAI_API_KEY",
        environ: Mapping[str, str] | None = None,
        http: httpx.Client | None = None,
    ) -> None:
        self._key = read_key(api_key_env, environ)
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._http = http or httpx.Client()

    def complete(self, request: Request, *, timeout: float) -> ModelResponse:
        headers = {"Authorization": f"Bearer {self._key}"}
        return parse_response(
            post_json(self._http, self._url, headers, build_payload(request), timeout)
        )
