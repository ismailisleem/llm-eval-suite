"""Compare two runs of the same suite (regression checks against a baseline)."""

import math
from enum import Enum

from pydantic import BaseModel, ConfigDict

from llm_eval_suite.core.errors import LLMEvalError
from llm_eval_suite.core.models import CaseResult, Run, RunStatus


class CaseChange(str, Enum):
    REGRESSED = "regressed"  # passed in the baseline, fails now
    FIXED = "fixed"  # failed in the baseline, passes now
    UNCHANGED = "unchanged"
    NEW = "new"  # only in the current run
    REMOVED = "removed"  # only in the baseline


class EvaluatorDelta(BaseModel):
    model_config = ConfigDict(extra="forbid")

    evaluator: str
    baseline: float | None
    current: float | None
    delta: float | None
    tolerance: float
    regressed: bool


class Comparison(BaseModel):
    model_config = ConfigDict(extra="forbid")

    baseline_id: str
    current_id: str
    passed: bool
    pass_rate_baseline: float
    pass_rate_current: float
    pass_rate_delta: float
    evaluators: list[EvaluatorDelta]
    cases: dict[str, CaseChange]
    notes: list[str] = []

    @property
    def regressions(self) -> list[str]:
        """Names of regressed evaluators and ids of regressed cases."""
        return [e.evaluator for e in self.evaluators if e.regressed] + [
            case_id for case_id, change in self.cases.items() if change is CaseChange.REGRESSED
        ]


def _evaluator_means(run: Run) -> dict[str, float]:
    scores: dict[str, list[float]] = {}
    for case in run.case_results:
        for result in case.results:
            scores.setdefault(result.evaluator, []).append(result.score)
    return {name: sum(values) / len(values) for name, values in scores.items()}


def _case_change(before: CaseResult | None, after: CaseResult | None) -> CaseChange:
    if before is None:
        return CaseChange.NEW
    if after is None:
        return CaseChange.REMOVED
    if before.passed and not after.passed:
        return CaseChange.REGRESSED
    if not before.passed and after.passed:
        return CaseChange.FIXED
    return CaseChange.UNCHANGED


def parse_tolerances(items: list[str]) -> dict[str, float]:
    """Parse "NAME=VALUE" strings into a dict."""
    result = {}
    for item in items:
        if "=" not in item:
            raise LLMEvalError(f"invalid tolerance '{item}': missing '='")
        name, value_str = item.split("=", 1)
        if not name:
            raise LLMEvalError(f"invalid tolerance '{item}': empty name")
        try:
            value = float(value_str)
        except ValueError:
            raise LLMEvalError(f"invalid tolerance '{item}': non-number value '{value_str}'")
        result[name] = value
    return result


def compare_runs(
    baseline: Run,
    current: Run,
    tolerance: float = 0.0,
    tolerances: dict[str, float] | None = None,
    fail_on_case_regression: bool = False,
    pass_rate_tolerance: float | None = None,
    min_pass_rate: float | None = None,
) -> Comparison:
    """Compare ``current`` with ``baseline``.

    An evaluator regresses when its mean score drops by more than its tolerance
    (``tolerances[name]`` or the default ``tolerance``), or when it is missing from the
    current run. The comparison fails if any evaluator regresses, the pass rate drops by
    more than ``pass_rate_tolerance`` (default: ``tolerance``), or (optionally) any single case regressed.
    """
    if baseline.suite_name != current.suite_name:
        raise LLMEvalError(
            f"cannot compare runs of different suites: '{baseline.suite_name}' vs '{current.suite_name}'"
        )
    rate_tolerance = tolerance if pass_rate_tolerance is None else pass_rate_tolerance
    if not all(math.isfinite(x) for x in [tolerance, rate_tolerance, *(tolerances or {}).values()]):
        raise LLMEvalError("tolerance must be finite")
    if min([tolerance, rate_tolerance, *(tolerances or {}).values()]) < 0:
        raise LLMEvalError("tolerance must not be negative")
    if min_pass_rate is not None and not 0.0 <= min_pass_rate <= 1.0:
        raise LLMEvalError(f"min_pass_rate must be between 0 and 1, got {min_pass_rate}")

    before, after = _evaluator_means(baseline), _evaluator_means(current)
    deltas: list[EvaluatorDelta] = []
    for name in sorted(set(before) | set(after)):
        allowed = (tolerances or {}).get(name, tolerance)
        old, new = before.get(name), after.get(name)
        delta = None if old is None or new is None else new - old
        missing = old is not None and new is None
        regressed = missing or (delta is not None and delta < -allowed - 1e-12)
        deltas.append(
            EvaluatorDelta(
                evaluator=name,
                baseline=old,
                current=new,
                delta=delta,
                tolerance=allowed,
                regressed=regressed,
            )
        )

    old_cases = {c.case_id: c for c in baseline.case_results}
    new_cases = {c.case_id: c for c in current.case_results}
    cases = {
        cid: _case_change(old_cases.get(cid), new_cases.get(cid))
        for cid in sorted(set(old_cases) | set(new_cases))
    }

    rate_before, rate_after = baseline.pass_rate(), current.pass_rate()
    rate_delta = rate_after - rate_before
    notes: list[str] = []
    if current.status is not RunStatus.COMPLETED:
        notes.append(f"current run {current.id} is not completed (status {current.status.value})")
    if min_pass_rate is not None and rate_after < min_pass_rate - 1e-12:
        notes.append(f"pass rate {rate_after:.0%} is below the minimum {min_pass_rate:.0%}")
    failed = (
        bool(notes)
        or any(d.regressed for d in deltas)
        or rate_delta < -rate_tolerance - 1e-12
        or (fail_on_case_regression and CaseChange.REGRESSED in cases.values())
    )
    return Comparison(
        baseline_id=baseline.id,
        current_id=current.id,
        passed=not failed,
        pass_rate_baseline=rate_before,
        pass_rate_current=rate_after,
        pass_rate_delta=rate_delta,
        evaluators=deltas,
        cases=cases,
        notes=notes,
    )
