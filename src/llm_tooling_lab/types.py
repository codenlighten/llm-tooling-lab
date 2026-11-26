"""Core data types and the ModelClient protocol, implemented by the adapters and the fakes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Protocol

JsonObject = dict[str, Any]


class ModelError(Exception):
    """A model call failed and retrying will not help (bad request, bad key, bad response)."""


class TransientModelError(ModelError):
    """A model call failed in a way that may succeed on retry (rate limit, 5xx, network)."""


class ModelTimeout(TransientModelError):
    """A model call did not finish within its timeout."""


class ConfigError(ValueError):
    """Missing or invalid configuration, with a message that says what to set."""


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: JsonObject


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass(frozen=True)
class Message:
    role: Literal["user", "assistant", "tool"]
    content: str
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_schema: JsonObject


@dataclass(frozen=True)
class Request:
    model: str
    messages: tuple[Message, ...]
    system: str = ""
    tools: tuple[ToolSpec, ...] = ()
    temperature: float = 0.0
    max_tokens: int = 512


@dataclass(frozen=True)
class ModelResponse:
    text: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    usage: Usage = Usage()
    model: str = ""
    cached: bool = False
    incomplete: str | None = None
    """The provider's reason when the reply was cut off or withheld; None for a finished reply."""


class ModelClient(Protocol):
    def complete(self, request: Request, *, timeout: float) -> ModelResponse:
        """Return one model response, or raise ModelError / TransientModelError."""
        ...
