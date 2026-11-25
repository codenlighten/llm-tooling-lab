from collections.abc import Callable

import pytest

from llm_tooling_lab import ModelError, RetryPolicy, TransientModelError
from llm_tooling_lab.retry import call_with_retry


def flaky(failures: int, error: Exception) -> tuple[list[int], Callable[[], str]]:
    calls: list[int] = []

    def fn() -> str:
        calls.append(1)
        if len(calls) <= failures:
            raise error
        return "ok"

    return calls, fn


def test_succeeds_after_transient_failures_and_sleeps_between() -> None:
    sleeps: list[float] = []
    calls, fn = flaky(2, TransientModelError("429"))
    assert (
        call_with_retry(fn, RetryPolicy(max_attempts=3, base_delay=1, factor=2), sleeps.append)
        == "ok"
    )
    assert len(calls) == 3 and sleeps == [1.0, 2.0]


def test_gives_up_after_max_attempts_with_no_trailing_sleep() -> None:
    sleeps: list[float] = []
    calls, fn = flaky(99, TransientModelError("down"))
    with pytest.raises(TransientModelError):
        call_with_retry(fn, RetryPolicy(max_attempts=3, base_delay=1), sleeps.append)
    assert len(calls) == 3 and len(sleeps) == 2


def test_permanent_errors_are_not_retried() -> None:
    calls, fn = flaky(99, ModelError("bad key"))
    with pytest.raises(ModelError):
        call_with_retry(fn, RetryPolicy(max_attempts=5), lambda s: None)
    assert len(calls) == 1


def test_backoff_delay_is_capped() -> None:
    policy = RetryPolicy(max_attempts=12, base_delay=1.0, factor=2.0, max_delay=8.0)
    delays = [policy.delay(i) for i in range(11)]
    assert delays[:4] == [1.0, 2.0, 4.0, 8.0]
    assert max(delays) == 8.0


def test_policy_rejects_nonsense() -> None:
    with pytest.raises(ValueError):
        RetryPolicy(max_attempts=0)
    with pytest.raises(ValueError):
        RetryPolicy(factor=0.5)
