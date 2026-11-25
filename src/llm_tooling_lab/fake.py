"""Deterministic stand-ins for a model, so everything is testable offline with no keys."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from llm_tooling_lab.types import ModelResponse, Request, ToolCall, Usage


class ScriptExhausted(AssertionError):
    """The FakeModel was called more times than it has scripted steps."""


def text_reply(text: str, *, input_tokens: int = 10, output_tokens: int = 5) -> ModelResponse:
    return ModelResponse(text=text, usage=Usage(input_tokens, output_tokens), model="fake")


def tool_reply(
    name: str,
    arguments: dict[str, object],
    *,
    call_id: str = "call_1",
    input_tokens: int = 10,
    output_tokens: int = 5,
) -> ModelResponse:
    return ModelResponse(
        tool_calls=(ToolCall(call_id, name, dict(arguments)),),
        usage=Usage(input_tokens, output_tokens),
        model="fake",
    )


class FakeModel:
    """Plays back a fixed script. A step that is an Exception is raised instead of returned.
    Every request and timeout it receives is recorded for assertions."""

    def __init__(self, script: Sequence[ModelResponse | Exception]) -> None:
        self._script = list(script)
        self.requests: list[Request] = []
        self.timeouts: list[float] = []

    def complete(self, request: Request, *, timeout: float) -> ModelResponse:
        self.requests.append(request)
        self.timeouts.append(timeout)
        if len(self.requests) > len(self._script):
            raise ScriptExhausted(
                f"FakeModel has {len(self._script)} steps; call {len(self.requests)} has none"
            )
        step = self._script[len(self.requests) - 1]
        if isinstance(step, Exception):
            raise step
        return step


class FunctionModel:
    """A fake whose reply is computed from the request, for evals with many cases."""

    def __init__(self, fn: Callable[[Request], ModelResponse]) -> None:
        self._fn = fn
        self.calls = 0

    def complete(self, request: Request, *, timeout: float) -> ModelResponse:
        self.calls += 1
        return self._fn(request)
