"""Bounded retries with capped exponential backoff."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from llm_tooling_lab.types import TransientModelError


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 3
    base_delay: float = 0.5
    factor: float = 2.0
    max_delay: float = 8.0

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        if self.base_delay < 0 or self.max_delay < 0 or self.factor < 1:
            raise ValueError("base_delay and max_delay must be >= 0 and factor >= 1")

    def delay(self, attempt: int) -> float:
        """Seconds to wait after failed attempt `attempt` (0-based); never above max_delay."""
        return min(self.max_delay, self.base_delay * self.factor**attempt)


def call_with_retry[T](
    fn: Callable[[], T], policy: RetryPolicy, sleep: Callable[[float], None]
) -> T:
    """Call fn; retry only TransientModelError, at most policy.max_attempts calls in total."""
    for attempt in range(policy.max_attempts):
        try:
            return fn()
        except TransientModelError:
            if attempt == policy.max_attempts - 1:
                raise
            sleep(policy.delay(attempt))
    raise AssertionError("unreachable: max_attempts >= 1")
