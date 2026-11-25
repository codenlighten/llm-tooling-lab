"""Price table, cost tracker and budget guard.

Prices are in USD per million tokens and are values YOU set. The shipped table is an example.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

from llm_tooling_lab.types import ConfigError, Usage


@dataclass(frozen=True)
class Price:
    input_per_mtok: Decimal
    output_per_mtok: Decimal


class PriceTable:
    def __init__(self, prices: Mapping[str, Price]) -> None:
        self._prices = dict(prices)

    def has(self, model: str) -> bool:
        return model in self._prices

    def cost(self, model: str, usage: Usage) -> Decimal:
        price = self._prices.get(model)
        if price is None:
            raise ConfigError(
                f"no price for model {model!r}. Add it to the price table "
                f"(known: {', '.join(sorted(self._prices)) or 'none'})."
            )
        return (
            usage.input_tokens * price.input_per_mtok + usage.output_tokens * price.output_per_mtok
        ) / Decimal(1_000_000)

    @classmethod
    def from_json(cls, path: Path) -> PriceTable:
        """Load {"model": {"input_per_mtok": "1.0", "output_per_mtok": "5.0"}, ...}."""
        raw = json.loads(path.read_text())
        try:
            return cls(
                {
                    model: Price(
                        Decimal(str(p["input_per_mtok"])), Decimal(str(p["output_per_mtok"]))
                    )
                    for model, p in raw.items()
                }
            )
        except (KeyError, TypeError, ArithmeticError) as exc:
            raise ConfigError(
                f"{path}: each model needs numeric input_per_mtok and output_per_mtok"
            ) from exc


# EXAMPLE VALUES ONLY. These are made-up numbers so the demo has something to compute with.
# They are not any provider's pricing. Set your own with PriceTable or PriceTable.from_json.
EXAMPLE_PRICES = PriceTable(
    {
        "example-small": Price(Decimal("1.00"), Decimal("4.00")),
        "example-large": Price(Decimal("10.00"), Decimal("40.00")),
    }
)


def estimate_tokens(text: str) -> int:
    """Crude upper-ish estimate (4 characters per token), used only to project spend."""
    return -(-len(text) // 4)


@dataclass(frozen=True)
class CallRecord:
    model: str
    usage: Usage
    cost: Decimal
    cached: bool


class CostTracker:
    """Per-call records and per-run totals. A cached response costs zero."""

    def __init__(self, prices: PriceTable) -> None:
        self._prices = prices
        self.records: list[CallRecord] = []

    def record(self, model: str, usage: Usage, *, cached: bool = False) -> CallRecord:
        cost = Decimal(0) if cached else self._prices.cost(model, usage)
        rec = CallRecord(model, usage, cost, cached)
        self.records.append(rec)
        return rec

    @property
    def total_cost(self) -> Decimal:
        return sum((r.cost for r in self.records), Decimal(0))

    @property
    def total_tokens(self) -> int:
        return sum(r.usage.total for r in self.records if not r.cached)

    @property
    def calls(self) -> int:
        return len(self.records)

    @property
    def cached_calls(self) -> int:
        return sum(1 for r in self.records if r.cached)


class BudgetExceeded(Exception):
    pass


@dataclass(frozen=True)
class BudgetGuard:
    """Refuses a call whose worst-case cost would push the run past a limit. Spending exactly the
    limit is allowed. None means no limit on that axis."""

    max_cost: Decimal | None = Decimal("0.05")
    max_tokens: int | None = None

    def check(self, tracker: CostTracker, projected_cost: Decimal, projected_tokens: int) -> None:
        if self.max_cost is not None and tracker.total_cost + projected_cost > self.max_cost:
            raise BudgetExceeded(
                f"cost budget {self.max_cost} USD would be exceeded: spent {tracker.total_cost}, "
                f"next call could cost {projected_cost}. Raise max_cost or shorten the task."
            )
        if (
            self.max_tokens is not None
            and tracker.total_tokens + projected_tokens > self.max_tokens
        ):
            raise BudgetExceeded(
                f"token budget {self.max_tokens} would be exceeded: used {tracker.total_tokens}, "
                f"next call could use {projected_tokens}. Raise max_tokens or shorten the task."
            )
