"""Tool registry: JSON-Schema-validated arguments, typed results, optional approval gate."""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError

from llm_tooling_lab.types import JsonObject, ToolSpec

Handler = Callable[[JsonObject], Any]
Approver = Callable[[str, JsonObject], bool]

_NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


@dataclass(frozen=True)
class ToolResult:
    """Outcome of one tool call. `value` is JSON-serialisable when ok, `error` says what to fix.

    `detail` is the text of an exception the handler raised. It is for the caller's own logs and is
    never part of what the model sees: such messages can carry secrets.
    """

    ok: bool
    value: Any = None
    error: str | None = None
    detail: str | None = None

    def as_text(self) -> str:
        if self.ok:
            return _encode(self.value)
        return f"ERROR: {self.error}"


def _encode(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False)


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    input_schema: JsonObject
    handler: Handler
    requires_approval: bool = True
    """Safe by default: the library cannot know what a handler does, so a tool runs without an
    approval callback only if it is declared with requires_approval=False."""


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}
        self._validators: dict[str, Draft202012Validator] = {}

    def register(self, tool: Tool) -> None:
        if not _NAME.match(tool.name):
            raise ValueError(f"tool name {tool.name!r} must match {_NAME.pattern}")
        if tool.name in self._tools:
            raise ValueError(f"tool {tool.name!r} is already registered")
        try:
            Draft202012Validator.check_schema(tool.input_schema)
        except SchemaError as exc:
            raise ValueError(
                f"tool {tool.name!r} has an invalid input schema: {exc.message}"
            ) from exc
        self._tools[tool.name] = tool
        self._validators[tool.name] = Draft202012Validator(tool.input_schema)

    def specs(self) -> tuple[ToolSpec, ...]:
        return tuple(ToolSpec(t.name, t.description, t.input_schema) for t in self._tools.values())

    def call(
        self, name: str, arguments: JsonObject, *, approve: Approver | None = None
    ) -> ToolResult:
        tool = self._tools.get(name)
        if tool is None:
            known = ", ".join(sorted(self._tools)) or "none"
            return ToolResult(False, error=f"unknown tool {name!r}; available tools: {known}")
        problems = sorted(
            f"{'/'.join(str(p) for p in e.absolute_path) or '(root)'}: {e.message}"
            for e in self._validators[name].iter_errors(arguments)
        )
        if problems:
            return ToolResult(False, error="invalid arguments: " + "; ".join(problems))
        # The approver and the handler each get their own copy: neither can change what the other
        # sees, or rewrite the call as it stands in the conversation.
        if tool.requires_approval and not (
            approve is not None and approve(name, copy.deepcopy(arguments))
        ):
            return ToolResult(False, error=f"tool {name!r} requires approval and was not approved")
        try:
            value = tool.handler(copy.deepcopy(arguments))
            _encode(value)
        except Exception as exc:
            return ToolResult(
                False, error=f"tool {name!r} failed: {type(exc).__name__}", detail=str(exc)
            )
        return ToolResult(True, value=value)
