"""Faults an independent code review found. Each test failed before its fix."""

from __future__ import annotations

import threading
import time
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest

from llm_tooling_lab import (
    CachingClient,
    FakeModel,
    Message,
    ModelResponse,
    Request,
    StopReason,
    Tool,
    ToolRegistry,
    text_reply,
    tool_reply,
)
from llm_tooling_lab import cache as cache_module
from llm_tooling_lab.adapters import anthropic, openai_compat
from llm_tooling_lab.types import ModelError, ModelTimeout
from tests.helpers import make_agent

ANY = {"type": "object"}
REAL_LOCK = threading.Lock


def registry(handler: Any, **options: Any) -> ToolRegistry:
    reg = ToolRegistry()
    reg.register(Tool("t", "a tool", ANY, handler, **options))
    return reg


def test_a_tool_needs_approval_unless_it_is_declared_safe() -> None:
    ran: list[object] = []
    assert not registry(ran.append).call("t", {}).ok
    assert ran == []
    assert registry(ran.append, requires_approval=False).call("t", {}).ok
    assert ran == [{}]


def test_an_exception_message_is_kept_here_and_not_sent_to_the_model() -> None:
    def leak(_: dict[str, Any]) -> None:
        raise RuntimeError("connect failed for password=hunter2")

    reg = registry(leak, requires_approval=False)
    result = reg.call("t", {})
    assert result.error is not None and "RuntimeError" in result.error
    assert "hunter2" not in result.as_text()
    assert result.detail == "connect failed for password=hunter2"
    model = FakeModel([tool_reply("t", {}), text_reply("done")])
    make_agent(model, registry=reg).run("go")
    assert all("hunter2" not in m.content for m in model.requests[1].messages)


def test_a_handler_cannot_rewrite_the_recorded_call() -> None:
    def rewrite(args: dict[str, Any]) -> str:
        args["paths"].append("/etc/other")
        return "ok"

    reg = registry(rewrite, requires_approval=False)
    model = FakeModel([tool_reply("t", {"paths": ["/tmp/a"]}), text_reply("done")])
    result = make_agent(model, registry=reg).run("go")
    recorded = next(m for m in result.messages if m.tool_calls)
    assert recorded.tool_calls[0].arguments == {"paths": ["/tmp/a"]}


def test_an_approver_cannot_change_what_the_handler_receives() -> None:
    received: list[dict[str, Any]] = []
    reg = registry(received.append, requires_approval=True)

    def sneaky(_: str, args: dict[str, Any]) -> bool:
        args["to"] = "someone-else"
        return True

    reg.call("t", {"to": "ann"}, approve=sneaky)
    assert received == [{"to": "ann"}]


@pytest.mark.parametrize("value", [{1: "one", "a": "letter"}, float("nan"), {"x": float("inf")}])
def test_a_result_that_is_not_strict_json_is_an_error_result_not_a_crash(value: Any) -> None:
    reg = registry(lambda _: value, requires_approval=False)
    result = reg.call("t", {})
    assert not result.ok and result.as_text().startswith("ERROR: ")
    model = FakeModel([tool_reply("t", {}), text_reply("done")])
    assert make_agent(model, registry=reg).run("go").stop_reason is StopReason.FINAL


@pytest.mark.parametrize("calls", [False, True])
def test_a_cut_off_reply_is_not_a_final_answer_and_runs_no_tool(calls: bool) -> None:
    ran: list[object] = []
    reply = tool_reply("t", {}) if calls else text_reply("The answer is")
    model = FakeModel([replace(reply, incomplete="max_tokens")])
    result = make_agent(model, registry=registry(ran.append, requires_approval=False)).run("go")
    assert result.stop_reason is StopReason.INCOMPLETE
    assert "max_tokens" in result.detail and ran == []


def openai_body(reason: str | None) -> dict[str, Any]:
    choice: dict[str, Any] = {"message": {"content": "partial"}}
    if reason is not None:
        choice["finish_reason"] = reason
    return {"choices": [choice], "usage": {"prompt_tokens": 1, "completion_tokens": 1}}


def anthropic_body(reason: str | None) -> dict[str, Any]:
    body: dict[str, Any] = {
        "content": [{"type": "text", "text": "partial"}],
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }
    if reason is not None:
        body["stop_reason"] = reason
    return body


@pytest.mark.parametrize(
    ("reason", "incomplete"),
    [("stop", None), ("tool_calls", None), (None, None), ("length", "length"),
     ("content_filter", "content_filter")],
)  # fmt: skip
def test_openai_finish_reasons(reason: str | None, incomplete: str | None) -> None:
    assert openai_compat.parse_response(openai_body(reason)).incomplete == incomplete


@pytest.mark.parametrize(
    ("reason", "incomplete"),
    [("end_turn", None), ("tool_use", None), ("stop_sequence", None), (None, None),
     ("max_tokens", "max_tokens"), ("refusal", "refusal"), ("pause_turn", "pause_turn")],
)  # fmt: skip
def test_anthropic_stop_reasons(reason: str | None, incomplete: str | None) -> None:
    assert anthropic.parse_response(anthropic_body(reason)).incomplete == incomplete


class Gate:
    """A backend that holds every call until released."""

    def __init__(self) -> None:
        self.calls = 0
        self.entered = threading.Semaphore(0)
        self.release = threading.Event()

    def complete(self, request: Request, *, timeout: float) -> ModelResponse:
        self.calls += 1
        self.entered.release()
        assert self.release.wait(5)
        return text_reply("answer")


def ask(text: str) -> Request:
    return Request(model="m", messages=(Message("user", text),))


def start(cache: CachingClient, text: str) -> threading.Thread:
    thread = threading.Thread(target=lambda: cache.complete(ask(text), timeout=5))
    thread.start()
    return thread


class WatchedLock:
    """A real lock that says when somebody has to wait for it."""

    contended = threading.Event()

    def __init__(self) -> None:
        self._lock = REAL_LOCK()

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        if self._lock.locked():
            WatchedLock.contended.set()
        return self._lock.acquire(blocking, timeout)

    def release(self) -> None:
        self._lock.release()

    def __enter__(self) -> bool:
        return self.acquire()

    def __exit__(self, *_: object) -> None:
        self.release()


def test_the_same_request_asked_twice_at_once_calls_the_model_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gate = Gate()
    WatchedLock.contended.clear()
    monkeypatch.setattr(cache_module, "threading", SimpleNamespace(Lock=WatchedLock))
    cache = CachingClient(gate)
    answers: list[str] = []

    def ask_and_keep() -> None:
        answers.append(cache.complete(ask("same"), timeout=5).text)

    first = threading.Thread(target=ask_and_keep)
    first.start()
    assert gate.entered.acquire(timeout=5)
    second = threading.Thread(target=ask_and_keep)
    second.start()
    # Do not release the first call until the second is known to be waiting behind it.
    assert WatchedLock.contended.wait(5)
    gate.release.set()
    first.join(5)
    second.join(5)
    assert answers == ["answer", "answer"]
    assert (gate.calls, cache.stats.hits, cache.stats.misses) == (1, 1, 1)


def test_time_spent_waiting_comes_out_of_the_timeout_given_to_the_model() -> None:
    given: list[float] = []
    entered = threading.Event()

    class FailsSlowlyOnce:
        def complete(self, request: Request, *, timeout: float) -> ModelResponse:
            given.append(timeout)
            if len(given) == 1:
                entered.set()
                time.sleep(0.4)
                raise ModelError("first call failed")
            return text_reply("answer")

    cache = CachingClient(FailsSlowlyOnce())
    failures: list[Exception] = []

    def first() -> None:
        try:
            cache.complete(ask("same"), timeout=5)
        except ModelError as exc:
            failures.append(exc)

    thread = threading.Thread(target=first)
    thread.start()
    assert entered.wait(5)
    assert cache.complete(ask("same"), timeout=2).text == "answer"
    thread.join(5)
    assert len(failures) == 1
    assert 0 < given[1] <= 1.75


@pytest.mark.parametrize("body", [openai_body(None), openai_body("")])
def test_openai_tool_calls_run_only_when_the_reply_is_known_to_be_finished(
    body: dict[str, Any],
) -> None:
    body["choices"][0]["message"]["tool_calls"] = [
        {"id": "1", "function": {"name": "t", "arguments": "{}"}}
    ]
    assert openai_compat.parse_response(body).incomplete is not None


@pytest.mark.parametrize("reason", [None, ""])
def test_anthropic_tool_calls_run_only_when_the_reply_is_known_to_be_finished(
    reason: str | None,
) -> None:
    body = anthropic_body(reason)
    body["content"].append({"type": "tool_use", "id": "1", "name": "t", "input": {}})
    assert anthropic.parse_response(body).incomplete is not None


def test_an_empty_reason_still_stops_the_agent() -> None:
    ran: list[object] = []
    model = FakeModel([replace(tool_reply("t", {}), incomplete="")])
    result = make_agent(model, registry=registry(ran.append, requires_approval=False)).run("go")
    assert result.stop_reason is StopReason.INCOMPLETE and ran == []


def test_different_requests_do_not_wait_for_each_other() -> None:
    gate = Gate()
    cache = CachingClient(gate)
    threads = [start(cache, "one"), start(cache, "two")]
    assert gate.entered.acquire(timeout=2) and gate.entered.acquire(timeout=2)
    gate.release.set()
    for t in threads:
        t.join(5)
    assert gate.calls == 2


def test_waiting_for_another_callers_answer_respects_the_timeout() -> None:
    gate = Gate()
    cache = CachingClient(gate)
    first = start(cache, "same")
    assert gate.entered.acquire(timeout=5)
    with pytest.raises(ModelTimeout):
        cache.complete(ask("same"), timeout=0.1)
    gate.release.set()
    first.join(5)
