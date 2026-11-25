from decimal import Decimal
from pathlib import Path

import pytest

from llm_tooling_lab import (
    EXAMPLE_PRICES,
    BudgetExceeded,
    BudgetGuard,
    CostTracker,
    Price,
    PriceTable,
    Usage,
)
from llm_tooling_lab.types import ConfigError


def test_cost_arithmetic_is_exact() -> None:
    table = PriceTable({"m": Price(Decimal("2"), Decimal("10"))})
    assert table.cost("m", Usage(500_000, 100_000)) == Decimal("2.0")


def test_unknown_model_error_says_what_to_do() -> None:
    with pytest.raises(ConfigError, match="Add it to the price table"):
        EXAMPLE_PRICES.cost("mystery", Usage(1, 1))


def test_prices_load_from_user_file(tmp_path: Path) -> None:
    f = tmp_path / "prices.json"
    f.write_text('{"mine": {"input_per_mtok": "3", "output_per_mtok": "9"}}')
    assert PriceTable.from_json(f).cost("mine", Usage(1_000_000, 0)) == Decimal("3")
    f.write_text('{"mine": {"input_per_mtok": "3"}}')
    with pytest.raises(ConfigError, match="output_per_mtok"):
        PriceTable.from_json(f)


def test_tracker_records_per_call_and_per_run_totals() -> None:
    t = CostTracker(EXAMPLE_PRICES)
    a = t.record("example-small", Usage(1_000_000, 0))
    b = t.record("example-small", Usage(0, 1_000_000))
    assert (a.cost, b.cost) == (Decimal("1.00"), Decimal("4.00"))
    assert t.total_cost == Decimal("5.00") and t.total_tokens == 2_000_000 and t.calls == 2


def test_cached_call_costs_zero_and_uses_no_tokens() -> None:
    t = CostTracker(EXAMPLE_PRICES)
    t.record("example-small", Usage(1000, 1000), cached=True)
    assert t.total_cost == 0 and t.total_tokens == 0 and t.cached_calls == 1


def test_budget_allows_spend_exactly_at_the_limit() -> None:
    t = CostTracker(EXAMPLE_PRICES)
    t.record("example-small", Usage(1_000_000, 0))  # spent 1.00
    BudgetGuard(max_cost=Decimal("3.00")).check(t, Decimal("2.00"), 0)  # 1.00 + 2.00 == limit


def test_budget_refuses_one_unit_over_the_limit() -> None:
    t = CostTracker(EXAMPLE_PRICES)
    t.record("example-small", Usage(1_000_000, 0))
    with pytest.raises(BudgetExceeded, match="cost budget"):
        BudgetGuard(max_cost=Decimal("3.00")).check(t, Decimal("2.01"), 0)


def test_token_budget_boundary() -> None:
    t = CostTracker(EXAMPLE_PRICES)
    t.record("example-small", Usage(60, 40))
    BudgetGuard(max_cost=None, max_tokens=150).check(t, Decimal(0), 50)
    with pytest.raises(BudgetExceeded, match="token budget"):
        BudgetGuard(max_cost=None, max_tokens=150).check(t, Decimal(0), 51)
