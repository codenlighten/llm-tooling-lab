"""The agent loop: max turns, budget guard, deadlines, bounded retries and explicit stop reasons."""

from __future__ import annotations

import functools
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from decimal import Decimal
from enum import StrEnum

from llm_tooling_lab.canonical import request_json
from llm_tooling_lab.cost import (
    BudgetExceeded,
    BudgetGuard,
    CostTracker,
    PriceTable,
    estimate_tokens,
)
from llm_tooling_lab.retry import RetryPolicy, call_with_retry
from llm_tooling_lab.safety import INJECTION_POLICY, wrap_untrusted
from llm_tooling_lab.tools import Approver, ToolRegistry
from llm_tooling_lab.types import (
    Message,
    ModelClient,
    ModelError,
    Request,
    Usage,
)


class StopReason(StrEnum):
    FINAL = "final"
    MAX_TURNS = "max_turns"
    BUDGET = "budget"
    TIMEOUT = "timeout"
    MODEL_ERROR = "model_error"
    INCOMPLETE = "incomplete"


@dataclass(frozen=True)
class AgentConfig:
    model: str
    system: str = "You are a careful assistant. Use the tools when they help."
    max_turns: int = 8
    max_tokens: int = 512
    temperature: float = 0.0
    call_timeout: float = 30.0
    run_timeout: float = 120.0
    retry: RetryPolicy = field(default_factory=RetryPolicy)
    budget: BudgetGuard = field(default_factory=BudgetGuard)

    def __post_init__(self) -> None:
        if self.max_turns < 1 or self.max_tokens < 1:
            raise ValueError("max_turns and max_tokens must be at least 1")
        if self.call_timeout <= 0 or self.run_timeout <= 0:
            raise ValueError("call_timeout and run_timeout must be positive seconds")


@dataclass(frozen=True)
class RunResult:
    stop_reason: StopReason
    final_text: str
    detail: str
    turns: int
    messages: tuple[Message, ...]
    cost: Decimal
    tokens: int
    calls: int
    cached_calls: int


class Agent:
    def __init__(
        self,
        client: ModelClient,
        registry: ToolRegistry,
        prices: PriceTable,
        config: AgentConfig,
        *,
        approve: Approver | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not prices.has(config.model):
            raise ValueError(
                f"model {config.model!r} is not in the price table; add a price before running"
            )
        self._client = client
        self._registry = registry
        self._prices = prices
        self._config = config
        self._approve = approve
        self._clock = clock
        self._sleep = sleep

    def run(self, prompt: str) -> RunResult:
        cfg = self._config
        tracker = CostTracker(self._prices)
        messages: list[Message] = [Message("user", prompt)]
        deadline = self._clock() + cfg.run_timeout
        system = f"{cfg.system}\n\n{INJECTION_POLICY}"

        def finish(reason: StopReason, text: str, detail: str, turns: int) -> RunResult:
            return RunResult(
                reason, text, detail, turns, tuple(messages), tracker.total_cost,
                tracker.total_tokens, tracker.calls, tracker.cached_calls,
            )  # fmt: skip

        for turn in range(1, cfg.max_turns + 1):
            remaining = deadline - self._clock()
            if remaining <= 0:
                return finish(
                    StopReason.TIMEOUT, "", f"run timeout of {cfg.run_timeout}s reached", turn - 1
                )
            request = Request(
                model=cfg.model,
                messages=tuple(messages),
                system=system,
                tools=self._registry.specs(),
                temperature=cfg.temperature,
                max_tokens=cfg.max_tokens,
            )
            in_tokens = estimate_tokens(request_json(request))
            try:
                cfg.budget.check(
                    tracker,
                    self._prices.cost(cfg.model, Usage(in_tokens, cfg.max_tokens)),
                    in_tokens + cfg.max_tokens,
                )
            except BudgetExceeded as exc:
                return finish(StopReason.BUDGET, "", str(exc), turn - 1)
            timeout = min(cfg.call_timeout, remaining)
            try:
                response = call_with_retry(
                    functools.partial(self._client.complete, request, timeout=timeout),
                    cfg.retry,
                    self._sleep,
                )
            except ModelError as exc:
                return finish(StopReason.MODEL_ERROR, "", f"{type(exc).__name__}: {exc}", turn - 1)
            tracker.record(cfg.model, response.usage, cached=response.cached)
            messages.append(Message("assistant", response.text, response.tool_calls))
            if response.incomplete is not None:
                # Half an answer is not an answer, and half-written tool calls must not run.
                return finish(
                    StopReason.INCOMPLETE,
                    response.text,
                    f"the model's reply was not finished: {response.incomplete}",
                    turn,
                )
            if not response.tool_calls:
                return finish(StopReason.FINAL, response.text, "model gave a final answer", turn)
            for call in response.tool_calls:
                result = self._registry.call(call.name, call.arguments, approve=self._approve)
                messages.append(
                    Message(
                        "tool", wrap_untrusted(call.name, result.as_text()), tool_call_id=call.id
                    )
                )
        return finish(
            StopReason.MAX_TURNS, "", f"no final answer within {cfg.max_turns} turns", cfg.max_turns
        )
