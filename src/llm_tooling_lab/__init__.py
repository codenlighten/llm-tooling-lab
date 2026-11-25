"""A small typed library for tool-using LLM agents, testable offline."""

from llm_tooling_lab.agent import Agent, AgentConfig, RunResult, StopReason
from llm_tooling_lab.cache import CacheStats, CachingClient, canonical_key
from llm_tooling_lab.cost import (
    EXAMPLE_PRICES,
    BudgetExceeded,
    BudgetGuard,
    CostTracker,
    Price,
    PriceTable,
)
from llm_tooling_lab.evals import (
    Case,
    EvalReport,
    Grade,
    compare,
    contains,
    custom,
    exact,
    json_schema,
    run_eval,
    wilson_interval,
)
from llm_tooling_lab.fake import FakeModel, FunctionModel, text_reply, tool_reply
from llm_tooling_lab.retry import RetryPolicy
from llm_tooling_lab.tools import Tool, ToolRegistry, ToolResult
from llm_tooling_lab.types import (
    Message,
    ModelClient,
    ModelError,
    ModelResponse,
    Request,
    ToolCall,
    TransientModelError,
    Usage,
)

__all__ = [
    "EXAMPLE_PRICES",
    "Agent",
    "AgentConfig",
    "BudgetExceeded",
    "BudgetGuard",
    "CacheStats",
    "CachingClient",
    "Case",
    "CostTracker",
    "EvalReport",
    "FakeModel",
    "FunctionModel",
    "Grade",
    "Message",
    "ModelClient",
    "ModelError",
    "ModelResponse",
    "Price",
    "PriceTable",
    "Request",
    "RetryPolicy",
    "RunResult",
    "StopReason",
    "Tool",
    "ToolCall",
    "ToolRegistry",
    "ToolResult",
    "TransientModelError",
    "Usage",
    "canonical_key",
    "compare",
    "contains",
    "custom",
    "exact",
    "json_schema",
    "run_eval",
    "text_reply",
    "tool_reply",
    "wilson_interval",
]
