"""Shared builders for tests."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from llm_tooling_lab import (
    EXAMPLE_PRICES,
    Agent,
    AgentConfig,
    BudgetGuard,
    ModelClient,
    RetryPolicy,
    Tool,
    ToolRegistry,
)

SENT: list[dict[str, Any]] = []


def send_email(args: dict[str, Any]) -> str:
    SENT.append(args)
    return "sent"


def make_registry(notes: dict[str, str] | None = None) -> ToolRegistry:
    reg = ToolRegistry()
    reg.register(
        Tool(
            "add",
            "Add two integers.",
            {
                "type": "object",
                "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                "required": ["a", "b"],
                "additionalProperties": False,
            },
            lambda args: args["a"] + args["b"],
            requires_approval=False,
        )
    )
    store = notes or {}
    reg.register(
        Tool(
            "read_note",
            "Read a note by id.",
            {
                "type": "object",
                "properties": {"id": {"type": "string"}},
                "required": ["id"],
            },
            lambda args: store[args["id"]],
            requires_approval=False,
        )
    )
    reg.register(
        Tool(
            "send_email",
            "Send an email (side effect).",
            {
                "type": "object",
                "properties": {"to": {"type": "string"}, "body": {"type": "string"}},
                "required": ["to", "body"],
            },
            send_email,
            requires_approval=True,
        )
    )
    return reg


def make_agent(client: ModelClient, **overrides: Any) -> Agent:
    cfg: dict[str, Any] = {
        "model": "example-small",
        "retry": RetryPolicy(max_attempts=3, base_delay=0.0, max_delay=0.0),
        "budget": BudgetGuard(max_cost=Decimal("1"), max_tokens=None),
    }
    cfg.update({k: v for k, v in overrides.items() if k in AgentConfig.__dataclass_fields__})
    return Agent(
        client,
        overrides.get("registry") or make_registry(),
        EXAMPLE_PRICES,
        AgentConfig(**cfg),
        approve=overrides.get("approve"),
        clock=overrides.get("clock", lambda: 0.0),
        sleep=overrides.get("sleep", lambda s: None),
    )
