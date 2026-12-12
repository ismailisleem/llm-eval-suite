"""End-to-end tests for run comparison (R-CMP-01..05)."""

import pytest

from llm_eval_suite.core.errors import LLMEvalError
from llm_eval_suite.core.models import CaseResult, EvalResult, Run, RunStatus, TargetOutput
from llm_eval_suite.services.compare import CaseChange, compare_runs


def ev(name: str, score: float, passed: bool = True) -> EvalResult:
    return EvalResult(evaluator=name, score=score, passed=passed)


def case(case_id: str, *results: EvalResult, error: str | None = None) -> CaseResult:
    return CaseResult(
        case_id=case_id,
        output=TargetOutput(text="out", error=error),
        results=list(results),
    )


def run(
    run_id: str,
    cases: list[CaseResult],
    suite: str = "suite-a",
    status: RunStatus = RunStatus.COMPLETED,
) -> Run:
    return Run(
        id=run_id,
        suite_name=suite,
        target="t",
        status=status,
        case_results=cases,
    )


# ---------------------------------------------------------------- R-CMP-01


# REQ: R-CMP-01
def test_identical_runs_pass_with_no_changes():
    base = run("b", [case("c1", ev("q", 0.8)), case("c2", ev("q", 0.6))])
    cur = run("c", [case("c1", ev("q", 0.8)), case("c2", ev("q", 0.6))])

    comparison = compare_runs(base, cur)

    assert comparison.passed is True
    assert comparison.regressions == []
    assert comparison.pass_rate_delta == 0


# REQ: R-CMP-01
def test_improvements_pass_and_have_positive_deltas():
    base = run(
        "b", [case("c1", ev("q", 0.5, passed=False)), case("c2", ev("q", 0.5, passed=False))]
    )
    cur = run("c", [case("c1", ev("q", 0.75)), case("c2", ev("q", 0.75))])

    comparison = compare_runs(base, cur)

    assert comparison.passed is True
    (delta,) = comparison.evaluators
    assert delta.delta == pytest.approx(0.25)
    assert delta.delta > 0
    assert delta.regressed is False
    assert comparison.pass_rate_baseline == pytest.approx(0.0)
    assert comparison.pass_rate_current == pytest.approx(1.0)
    assert comparison.pass_rate_delta == pytest.approx(1.0)


# ---------------------------------------------------------------- R-CMP-02


# REQ: R-CMP-02
def test_evaluator_drop_beyond_tolerance_fails():
    base = run("b", [case("c1", ev("q", 1.0))])
    cur = run("c", [case("c1", ev("q", 0.5))])

    comparison = compare_runs(base, cur, tolerance=0.25)

    assert comparison.passed is False
    (delta,) = comparison.evaluators
    assert delta.regressed is True
    assert "q" in comparison.regressions


# REQ: R-CMP-02
def test_evaluator_drop_within_tolerance_passes():
    base = run("b", [case("c1", ev("q", 1.0))])
    cur = run("c", [case("c1", ev("q", 0.9))])

    comparison = compare_runs(base, cur, tolerance=0.25)

    assert comparison.passed is True
    (delta,) = comparison.evaluators
    assert delta.regressed is False


# REQ: R-CMP-02
def test_evaluator_drop_exactly_at_tolerance_passes():
    base = run("b", [case("c1", ev("q", 1.0))])
    cur = run("c", [case("c1", ev("q", 0.75))])

    comparison = compare_runs(base, cur, tolerance=0.25)

    assert comparison.passed is True
    assert comparison.evaluators[0].regressed is False


# REQ: R-CMP-02
def test_per_evaluator_tolerance_overrides_default():
    base = run("b", [case("c1", ev("strict", 1.0), ev("loose", 1.0))])
    cur = run("c", [case("c1", ev("strict", 0.75), ev("loose", 0.75))])

    comparison = compare_runs(base, cur, tolerance=0.5, tolerances={"strict": 0.0})

    by_name = {d.evaluator: d for d in comparison.evaluators}
    assert by_name["strict"].regressed is True
    assert by_name["strict"].tolerance == 0.0
    assert by_name["loose"].regressed is False
    assert by_name["loose"].tolerance == 0.5
    assert comparison.passed is False


# REQ: R-CMP-02
def test_delta_and_baseline_current_values_are_correct_for_regression():
    base = run("b", [case("c1", ev("q", 1.0))])
    cur = run("c", [case("c1", ev("q", 0.5))])

    comparison = compare_runs(base, cur, tolerance=0.1)

    (delta,) = comparison.evaluators
    assert delta.baseline == pytest.approx(1.0)
    assert delta.current == pytest.approx(0.5)
    assert delta.delta == pytest.approx(-0.5)
    assert delta.regressed is True


# REQ: R-CMP-02
def test_evaluator_missing_in_current_run_regresses():
    base = run("b", [case("c1", ev("a", 1.0), ev("gone", 1.0))])
    cur = run("c", [case("c1", ev("a", 1.0))])

    comparison = compare_runs(base, cur)

    assert comparison.passed is False
    by_name = {d.evaluator: d for d in comparison.evaluators}
    assert by_name["gone"].regressed is True
    assert by_name["gone"].current is None
    assert by_name["gone"].delta is None
    assert "gone" in comparison.regressions


# ---------------------------------------------------------------- R-CMP-03


def _classification_runs() -> tuple[Run, Run]:
    # keep: passes in both; regress: passes -> fails; fixed: fails -> passes;
    # gone: only in baseline; newcase: only in current.
    # Evaluator "q" mean rises or stays, so scores alone never regress.
    base = run(
        "b",
        [
            case("keep", ev("q", 1.0)),
            case("regress", ev("q", 1.0)),
            case("fixed", ev("q", 0.0, passed=False)),
            case("gone", ev("q", 1.0)),
        ],
    )
    cur = run(
        "c",
        [
            case("keep", ev("q", 1.0)),
            case("regress", ev("q", 1.0, passed=False)),
            case("fixed", ev("q", 1.0)),
            case("newcase", ev("q", 1.0)),
        ],
    )
    return base, cur


# REQ: R-CMP-03
def test_case_changes_are_classified_for_all_five_kinds():
    base, cur = _classification_runs()

    comparison = compare_runs(base, cur, pass_rate_tolerance=1.0)

    assert comparison.cases["keep"] is CaseChange.UNCHANGED
    assert comparison.cases["regress"] is CaseChange.REGRESSED
    assert comparison.cases["fixed"] is CaseChange.FIXED
    assert comparison.cases["newcase"] is CaseChange.NEW
    assert comparison.cases["gone"] is CaseChange.REMOVED


# REQ: R-CMP-03
def test_case_regression_alone_passes_by_default_and_fails_with_flag():
    base, cur = _classification_runs()

    lenient = compare_runs(base, cur, pass_rate_tolerance=1.0)
    strict = compare_runs(base, cur, pass_rate_tolerance=1.0, fail_on_case_regression=True)

    assert lenient.passed is True
    assert strict.passed is False


# REQ: R-CMP-03
def test_regressions_property_lists_regressed_case_ids():
    base, cur = _classification_runs()

    comparison = compare_runs(base, cur, pass_rate_tolerance=1.0)

    assert comparison.regressions == ["regress"]


# ---------------------------------------------------------------- R-CMP-04


# REQ: R-CMP-04
def test_pass_rate_numbers_are_reported():
    base = run(
        "b",
        [
            case("a", ev("q", 1.0)),
            case("b", ev("q", 1.0)),
            case("c", ev("q", 1.0)),
            case("d", ev("q", 1.0)),
        ],
    )
    cur = run(
        "c",
        [
            case("a", ev("q", 1.0)),
            case("b", ev("q", 1.0)),
            case("c", ev("q", 1.0, passed=False)),
            case("d", ev("q", 1.0)),
        ],
    )

    comparison = compare_runs(base, cur, tolerance=1.0)

    assert comparison.pass_rate_baseline == pytest.approx(1.0)
    assert comparison.pass_rate_current == pytest.approx(0.75)
    assert comparison.pass_rate_delta == pytest.approx(-0.25)


# REQ: R-CMP-04
def test_pass_rate_drop_beyond_tolerance_fails_even_when_evaluator_mean_unchanged():
    # One evaluator, mean stays 1.0 in both runs; case "b" flips from pass to fail.
    base = run("b", [case("a", ev("q", 1.0)), case("b", ev("q", 1.0))])
    cur = run("c", [case("a", ev("q", 1.0)), case("b", ev("q", 1.0, passed=False))])

    comparison = compare_runs(base, cur, tolerance=0.0)

    assert comparison.evaluators[0].regressed is False
    assert comparison.pass_rate_delta == pytest.approx(-0.5)
    assert comparison.passed is False


# REQ: R-CMP-04
def test_pass_rate_drop_within_tolerance_passes():
    base = run("b", [case("a", ev("q", 1.0)), case("b", ev("q", 1.0))])
    cur = run("c", [case("a", ev("q", 1.0)), case("b", ev("q", 1.0, passed=False))])

    comparison = compare_runs(base, cur, tolerance=0.5)

    assert comparison.passed is True


# REQ: R-CMP-04
def test_empty_runs_compare_equal():
    base = run("b", [])
    cur = run("c", [])

    comparison = compare_runs(base, cur)

    assert comparison.passed is True
    assert comparison.pass_rate_baseline == comparison.pass_rate_current
    assert comparison.pass_rate_delta == 0


# ---------------------------------------------------------------- R-CMP-05


# REQ: R-CMP-05
def test_different_suites_are_rejected():
    base = run("b", [case("a", ev("q", 1.0))], suite="suite-a")
    cur = run("c", [case("a", ev("q", 1.0))], suite="suite-b")

    with pytest.raises(LLMEvalError):
        compare_runs(base, cur)


# REQ: R-CMP-05
def test_negative_tolerance_is_rejected():
    base = run("b", [case("a", ev("q", 1.0))])
    cur = run("c", [case("a", ev("q", 1.0))])

    with pytest.raises(LLMEvalError):
        compare_runs(base, cur, tolerance=-0.1)


# REQ: R-CMP-05
def test_negative_per_evaluator_tolerance_is_rejected():
    base = run("b", [case("a", ev("q", 1.0))])
    cur = run("c", [case("a", ev("q", 1.0))])

    with pytest.raises(LLMEvalError):
        compare_runs(base, cur, tolerances={"q": -0.1})


# REQ: R-CMP-05
def test_unicode_evaluator_names_and_case_ids_work_for_pass_and_regression():
    name = "الدقة"
    base = run("b", [case("حالة-١", ev(name, 1.0)), case("حالة-٢", ev(name, 1.0))])
    same = run("c", [case("حالة-١", ev(name, 1.0)), case("حالة-٢", ev(name, 1.0))])
    worse = run("d", [case("حالة-١", ev(name, 0.2)), case("حالة-٢", ev(name, 0.2))])

    ok = compare_runs(base, same)
    bad = compare_runs(base, worse)

    assert ok.passed is True
    assert set(ok.cases) == {"حالة-١", "حالة-٢"}
    assert bad.passed is False
    assert name in bad.regressions
