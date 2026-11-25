from decimal import Decimal

from llm_tooling_lab import (
    BudgetGuard,
    FakeModel,
    ModelError,
    RetryPolicy,
    StopReason,
    TransientModelError,
    text_reply,
    tool_reply,
)
from llm_tooling_lab.types import ModelTimeout
from tests.helpers import make_agent


def test_final_answer_without_tools() -> None:
    result = make_agent(FakeModel([text_reply("hello")])).run("hi")
    assert result.stop_reason is StopReason.FINAL and result.final_text == "hello"
    assert result.turns == 1 and result.calls == 1 and result.cost > 0


def test_tool_loop_feeds_wrapped_result_back_then_finishes() -> None:
    model = FakeModel([tool_reply("add", {"a": 2, "b": 3}), text_reply("5")])
    result = make_agent(model).run("2+3?")
    assert result.stop_reason is StopReason.FINAL and result.turns == 2
    tool_msg = model.requests[1].messages[-1]
    assert tool_msg.role == "tool" and tool_msg.tool_call_id == "call_1"
    assert tool_msg.content.startswith('<tool_result name="add" trust="untrusted-data">')
    assert "5" in tool_msg.content


def test_invalid_tool_arguments_are_reported_to_the_model_and_loop_continues() -> None:
    model = FakeModel([tool_reply("add", {"a": "x", "b": 1}), text_reply("sorry")])
    result = make_agent(model).run("go")
    assert result.stop_reason is StopReason.FINAL
    assert "invalid arguments" in model.requests[1].messages[-1].content


def test_unknown_tool_does_not_crash_the_loop() -> None:
    model = FakeModel([tool_reply("ghost", {}), text_reply("done")])
    assert make_agent(model).run("go").stop_reason is StopReason.FINAL


def test_max_turns_stops_a_looping_model() -> None:
    model = FakeModel([tool_reply("add", {"a": 1, "b": 1}, call_id=f"c{i}") for i in range(10)])
    result = make_agent(model, max_turns=3).run("loop")
    assert result.stop_reason is StopReason.MAX_TURNS and result.turns == 3
    assert len(model.requests) == 3


def test_budget_stops_before_the_call_is_made() -> None:
    model = FakeModel([text_reply("never")])
    agent = make_agent(model, budget=BudgetGuard(max_cost=Decimal("0.0000001")))
    result = agent.run("hi")
    assert result.stop_reason is StopReason.BUDGET and result.cost == 0
    assert model.requests == []


def test_budget_stops_mid_run_without_overspending() -> None:
    # each scripted call really costs about 0.0041 USD (1000 output tokens at 4.00/M plus a little
    # input); the budget fits two calls, and the third is refused before it is made
    model = FakeModel(
        [tool_reply("add", {"a": 1, "b": 1}, input_tokens=100, output_tokens=1000)] * 5
    )
    agent = make_agent(model, max_tokens=1000, budget=BudgetGuard(max_cost=Decimal("0.009")))
    result = agent.run("x")
    assert result.stop_reason is StopReason.BUDGET
    assert result.cost <= Decimal("0.009") and len(model.requests) == 2


def test_transient_errors_are_retried_with_backoff() -> None:
    sleeps: list[float] = []
    model = FakeModel([TransientModelError("429"), ModelTimeout("slow"), text_reply("ok")])
    agent = make_agent(
        model,
        retry=RetryPolicy(max_attempts=3, base_delay=1.0, factor=2.0, max_delay=4.0),
        sleep=sleeps.append,
    )
    result = agent.run("hi")
    assert result.stop_reason is StopReason.FINAL and sleeps == [1.0, 2.0]
    assert result.calls == 1  # only the successful call is billed


def test_exhausted_retries_stop_with_model_error() -> None:
    model = FakeModel([TransientModelError("down")] * 3)
    result = make_agent(model).run("hi")
    assert result.stop_reason is StopReason.MODEL_ERROR and "TransientModelError" in result.detail


def test_permanent_model_error_is_not_retried() -> None:
    model = FakeModel([ModelError("bad key"), text_reply("unused")])
    result = make_agent(model).run("hi")
    assert result.stop_reason is StopReason.MODEL_ERROR and len(model.requests) == 1


def test_run_timeout_stops_and_call_timeout_is_clamped_to_time_left() -> None:
    now = [0.0]

    def clock() -> float:
        return now[0]

    class Slow(FakeModel):
        def complete(self, request, *, timeout):  # type: ignore[no-untyped-def]
            now[0] += 6.0
            return super().complete(request, timeout=timeout)

    model = Slow(
        [tool_reply("add", {"a": 1, "b": 1}), tool_reply("add", {"a": 1, "b": 1}, call_id="c2")]
    )
    result = make_agent(model, run_timeout=10.0, call_timeout=30.0, clock=clock).run("x")
    assert result.stop_reason is StopReason.TIMEOUT
    assert model.timeouts == [10.0, 4.0]


def test_unpriced_model_is_rejected_at_construction() -> None:
    import pytest

    with pytest.raises(ValueError, match="price table"):
        make_agent(FakeModel([]), model="no-price")
