"""Evaluation harness: cases, graders, a report with a Wilson interval, and a regression compare."""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from jsonschema import Draft202012Validator

from llm_tooling_lab.agent import Agent, StopReason


@dataclass(frozen=True)
class Grade:
    passed: bool
    detail: str


Grader = Callable[[str], Grade]


def exact(expected: str) -> Grader:
    """Pass when the answer equals `expected` after stripping surrounding whitespace."""

    def grade(answer: str) -> Grade:
        ok = answer.strip() == expected
        return Grade(ok, "exact match" if ok else f"expected {expected!r}, got {answer.strip()!r}")

    return grade


def contains(needle: str, *, case_sensitive: bool = True) -> Grader:
    def grade(answer: str) -> Grade:
        hay, n = (answer, needle) if case_sensitive else (answer.lower(), needle.lower())
        ok = n in hay
        return Grade(ok, f"contains {needle!r}" if ok else f"{needle!r} not found in answer")

    return grade


def json_schema(schema: dict[str, Any]) -> Grader:
    """Pass when the answer parses as JSON and validates against `schema`."""
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)

    def grade(answer: str) -> Grade:
        try:
            doc = json.loads(answer)
        except json.JSONDecodeError as exc:
            return Grade(False, f"answer is not JSON: {exc.msg}")
        errors = sorted(e.message for e in validator.iter_errors(doc))
        return Grade(not errors, "schema valid" if not errors else "; ".join(errors))

    return grade


def custom(fn: Callable[[str], bool], name: str = "custom check") -> Grader:
    def grade(answer: str) -> Grade:
        ok = fn(answer)
        return Grade(ok, f"{name} passed" if ok else f"{name} failed")

    return grade


@dataclass(frozen=True)
class Case:
    id: str
    prompt: str
    grader: Grader


@dataclass(frozen=True)
class CaseResult:
    case_id: str
    passed: bool
    detail: str
    stop_reason: str
    cost: Decimal
    tokens: int
    calls: int
    cached_calls: int


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (z=1.96 is about 95%)."""
    if n == 0:
        return (0.0, 1.0)
    if not 0 <= successes <= n:
        raise ValueError("successes must be between 0 and n")
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - margin), min(1.0, centre + margin))


@dataclass(frozen=True)
class EvalReport:
    label: str
    results: tuple[CaseResult, ...]

    @property
    def n(self) -> int:
        return len(self.results)

    @property
    def passed(self) -> int:
        return sum(1 for r in self.results if r.passed)

    @property
    def pass_rate(self) -> float:
        return self.passed / self.n if self.n else 0.0

    @property
    def interval(self) -> tuple[float, float]:
        return wilson_interval(self.passed, self.n)

    @property
    def total_cost(self) -> Decimal:
        return sum((r.cost for r in self.results), Decimal(0))

    @property
    def total_calls(self) -> int:
        return sum(r.calls for r in self.results)

    @property
    def cached_calls(self) -> int:
        return sum(r.cached_calls for r in self.results)

    def to_text(self) -> str:
        lo, hi = self.interval
        lines = [
            f"eval {self.label}: {self.passed}/{self.n} passed ({self.pass_rate:.0%}), "
            f"95% Wilson interval [{lo:.2f}, {hi:.2f}]",
            f"cost {self.total_cost:.6f} USD (example prices), "
            f"model calls {self.total_calls} of which cached {self.cached_calls}",
        ]
        for r in self.results:
            lines.append(
                f"  {'PASS' if r.passed else 'FAIL'} {r.case_id}: {r.detail} [{r.stop_reason}]"
            )
        return "\n".join(lines)

    def to_json(self) -> str:
        return json.dumps(
            {
                "label": self.label,
                "results": [{**r.__dict__, "cost": str(r.cost)} for r in self.results],
            },
            indent=2,
            sort_keys=True,
        )

    @classmethod
    def from_json(cls, text: str) -> EvalReport:
        raw = json.loads(text)
        return cls(
            raw["label"],
            tuple(CaseResult(**{**r, "cost": Decimal(r["cost"])}) for r in raw["results"]),
        )


def run_eval(agent: Agent, cases: list[Case], *, label: str = "run") -> EvalReport:
    ids = [c.id for c in cases]
    if len(set(ids)) != len(ids):
        raise ValueError("case ids must be unique")
    results = []
    for case in cases:
        run = agent.run(case.prompt)
        if run.stop_reason is StopReason.FINAL:
            grade = case.grader(run.final_text)
        else:
            grade = Grade(False, f"run stopped: {run.detail}")
        results.append(
            CaseResult(
                case.id,
                grade.passed,
                grade.detail,
                run.stop_reason.value,
                run.cost,
                run.tokens,
                run.calls,
                run.cached_calls,
            )  # fmt: skip
        )
    return EvalReport(label, tuple(results))


@dataclass(frozen=True)
class Comparison:
    regressions: tuple[str, ...]
    improvements: tuple[str, ...]
    added: tuple[str, ...]
    removed: tuple[str, ...]
    pass_rate_delta: float
    cost_delta: Decimal

    @property
    def has_regression(self) -> bool:
        return bool(self.regressions)

    def to_text(self) -> str:
        return (
            f"regressions {list(self.regressions)}, improvements {list(self.improvements)}, "
            f"added {list(self.added)}, removed {list(self.removed)}; "
            f"pass rate {self.pass_rate_delta:+.0%}, cost {self.cost_delta:+.6f} USD"
        )


def compare(base: EvalReport, new: EvalReport) -> Comparison:
    """Per-case diff of two runs. A regression is a case that passed in base and fails in new."""
    old = {r.case_id: r for r in base.results}
    cur = {r.case_id: r for r in new.results}
    shared = sorted(old.keys() & cur.keys())
    return Comparison(
        regressions=tuple(i for i in shared if old[i].passed and not cur[i].passed),
        improvements=tuple(i for i in shared if not old[i].passed and cur[i].passed),
        added=tuple(sorted(cur.keys() - old.keys())),
        removed=tuple(sorted(old.keys() - cur.keys())),
        pass_rate_delta=new.pass_rate - base.pass_rate,
        cost_delta=new.total_cost - base.total_cost,
    )
