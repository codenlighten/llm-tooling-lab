from decimal import Decimal

import pytest

from llm_tooling_lab import (
    BudgetGuard,
    CachingClient,
    Case,
    EvalReport,
    FunctionModel,
    ModelResponse,
    Request,
    Usage,
    compare,
    contains,
    custom,
    exact,
    json_schema,
    run_eval,
    wilson_interval,
)
from tests.helpers import make_agent

ANSWERS = {"capital": "Paris", "colour": "The sky is blue", "json": '{"n": 3}', "bad": "nope"}


def answer(req: Request) -> ModelResponse:
    prompt = req.messages[0].content
    return ModelResponse(text=ANSWERS[prompt], usage=Usage(100, 20), model="fake")


CASES = [
    Case("capital", "capital", exact("Paris")),
    Case("colour", "colour", contains("blue")),
    Case("json", "json", json_schema({"type": "object", "required": ["n"]})),
    Case("bad", "bad", custom(lambda a: a.startswith("yes"), "starts with yes")),
]


def test_graders_pass_and_fail_with_reasons() -> None:
    assert exact("a")(" a\n").passed and not exact("a")("b").passed
    assert contains("BLUE", case_sensitive=False)("blue").passed
    assert not contains("x")("abc").passed
    schema = json_schema({"type": "object", "required": ["n"]})
    assert schema('{"n": 1}').passed
    assert "not JSON" in schema("nope").detail
    assert "required" in schema("{}").detail


def test_wilson_interval_matches_hand_calculation() -> None:
    lo, hi = wilson_interval(8, 10)
    assert lo == pytest.approx(0.4902, abs=1e-3) and hi == pytest.approx(0.9433, abs=1e-3)
    assert wilson_interval(0, 0) == (0.0, 1.0)
    lo0, hi0 = wilson_interval(10, 10)
    assert hi0 == 1.0 and lo0 < 1.0
    with pytest.raises(ValueError):
        wilson_interval(5, 4)


def test_report_has_pass_rate_interval_and_cost() -> None:
    report = run_eval(make_agent(FunctionModel(answer)), CASES, label="a")
    assert (report.n, report.passed, report.pass_rate) == (4, 3, 0.75)
    lo, hi = report.interval
    assert lo < 0.75 < hi
    assert report.total_cost > 0
    assert "FAIL bad" in report.to_text() and "Wilson" in report.to_text()


def test_non_final_run_fails_the_case_with_the_stop_reason() -> None:
    broke = make_agent(FunctionModel(answer), budget=BudgetGuard(max_cost=Decimal(0)))
    report = run_eval(broke, CASES[:1])
    assert not report.results[0].passed and report.results[0].stop_reason == "budget"


def test_duplicate_case_ids_rejected() -> None:
    with pytest.raises(ValueError, match="unique"):
        run_eval(make_agent(FunctionModel(answer)), [CASES[0], CASES[0]])


def test_report_round_trips_through_json() -> None:
    report = run_eval(make_agent(FunctionModel(answer)), CASES)
    assert EvalReport.from_json(report.to_json()) == report


def test_compare_finds_regressions_improvements_and_set_changes() -> None:
    base = run_eval(make_agent(FunctionModel(answer)), CASES, label="base")

    def worse(req: Request) -> ModelResponse:
        prompt = req.messages[0].content
        text = {"capital": "Lyon", "bad": "yes please"}.get(prompt, ANSWERS[prompt])
        return ModelResponse(text=text, usage=Usage(100, 20), model="fake")

    new = run_eval(
        make_agent(FunctionModel(worse)), [*CASES[:4], Case("extra", "capital", exact("Paris"))]
    )
    diff = compare(base, new)
    assert diff.regressions == ("capital",) and diff.improvements == ("bad",)
    assert diff.added == ("extra",) and diff.removed == ()
    assert diff.has_regression and "regressions ['capital']" in diff.to_text()


def test_repeated_eval_run_costs_zero_on_second_pass() -> None:
    inner = FunctionModel(answer)
    cached = CachingClient(inner)
    agent = make_agent(cached)
    first = run_eval(agent, CASES, label="pass1")
    second = run_eval(agent, CASES, label="pass2")
    assert first.total_cost > 0 and first.cached_calls == 0
    assert second.total_cost == 0
    assert second.cached_calls == second.total_calls == len(CASES)
    assert inner.calls == len(CASES)  # the second pass never reached the model
    assert (cached.stats.hits, cached.stats.misses) == (len(CASES), len(CASES))
    assert [r.passed for r in first.results] == [r.passed for r in second.results]
