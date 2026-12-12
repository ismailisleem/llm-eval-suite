import pytest

from llm_eval_suite.core.errors import LLMEvalError
from llm_eval_suite.core.models import CaseResult, EvalResult, Run, RunStatus, TargetOutput
from llm_eval_suite.services.compare import CaseChange, compare_runs


def make_run(run_id, scores, suite="s"):
    """scores: {case_id: {evaluator: score}}; a case passes when every score >= 0.5."""
    cases = [
        CaseResult(
            case_id=cid,
            output=TargetOutput(text="x"),
            results=[
                EvalResult(evaluator=name, score=value, passed=value >= 0.5)
                for name, value in evals.items()
            ],
        )
        for cid, evals in scores.items()
    ]
    return Run(
        id=run_id, suite_name=suite, target="t", status=RunStatus.COMPLETED, case_results=cases
    )


BASE = {"a": {"faith": 0.9, "rel": 0.8}, "b": {"faith": 0.7, "rel": 0.6}}


def test_identical_runs_pass_with_no_changes():
    result = compare_runs(make_run("b", BASE), make_run("c", BASE))
    assert result.passed and result.pass_rate_delta == 0.0
    assert all(change is CaseChange.UNCHANGED for change in result.cases.values())
    assert result.regressions == []


def test_score_drop_beyond_tolerance_fails_within_passes():
    worse = {"a": {"faith": 0.8, "rel": 0.8}, "b": {"faith": 0.6, "rel": 0.6}}  # faith mean -0.1
    strict = compare_runs(make_run("b", BASE), make_run("c", worse))
    assert not strict.passed and strict.regressions == ["faith"]
    delta = next(e for e in strict.evaluators if e.evaluator == "faith")
    assert delta.delta == pytest.approx(-0.1) and delta.regressed
    assert compare_runs(make_run("b", BASE), make_run("c", worse), tolerance=0.1).passed
    assert not compare_runs(make_run("b", BASE), make_run("c", worse), tolerance=0.05).passed


def test_per_evaluator_tolerance_overrides_default():
    worse = {"a": {"faith": 0.8, "rel": 0.8}, "b": {"faith": 0.6, "rel": 0.6}}
    result = compare_runs(make_run("b", BASE), make_run("c", worse), tolerances={"faith": 0.2})
    assert result.passed


def test_improvement_is_not_a_regression():
    better = {"a": {"faith": 1.0, "rel": 1.0}, "b": {"faith": 1.0, "rel": 1.0}}
    assert compare_runs(make_run("b", BASE), make_run("c", better)).passed


def test_case_changes_are_classified():
    current = {"a": {"faith": 0.1, "rel": 0.8}, "c": {"faith": 0.9, "rel": 0.9}}
    baseline = {"a": {"faith": 0.9, "rel": 0.8}, "b": {"faith": 0.2, "rel": 0.6}}
    result = compare_runs(make_run("b", baseline), make_run("c", current), tolerance=1.0)
    assert result.cases == {
        "a": CaseChange.REGRESSED,
        "b": CaseChange.REMOVED,
        "c": CaseChange.NEW,
    }
    fixed = compare_runs(make_run("b", {"a": {"e": 0.1}}), make_run("c", {"a": {"e": 0.9}}))
    assert fixed.cases["a"] is CaseChange.FIXED and fixed.passed


def test_fail_on_case_regression_flag_and_pass_rate_drop():
    base = {"a": {"e": 0.9}, "b": {"e": 0.9}}
    cur = {"a": {"e": 0.9}, "b": {"e": 0.4}}
    loose = compare_runs(make_run("b", base), make_run("c", cur), tolerance=0.5)
    assert loose.pass_rate_delta == pytest.approx(-0.5) and loose.passed
    strict = compare_runs(
        make_run("b", base), make_run("c", cur), tolerance=0.5, fail_on_case_regression=True
    )
    assert not strict.passed and strict.regressions == ["b"]


def test_missing_evaluator_in_current_run_is_a_regression():
    cur = {"a": {"faith": 0.9}, "b": {"faith": 0.7}}
    result = compare_runs(make_run("b", BASE), make_run("c", cur), tolerance=1.0)
    rel = next(e for e in result.evaluators if e.evaluator == "rel")
    assert rel.regressed and rel.current is None and not result.passed


def test_input_validation():
    with pytest.raises(LLMEvalError, match="different suites"):
        compare_runs(make_run("b", BASE, suite="x"), make_run("c", BASE, suite="y"))
    with pytest.raises(LLMEvalError, match="negative"):
        compare_runs(make_run("b", BASE), make_run("c", BASE), tolerance=-0.1)
    with pytest.raises(LLMEvalError, match="negative"):
        compare_runs(make_run("b", BASE), make_run("c", BASE), tolerances={"faith": -1})


def test_pass_rate_tolerance_is_separate_from_evaluator_tolerance():
    base = make_run("b", {"a": {"e": 0.9}, "b": {"e": 0.9}})
    cur = make_run("c", {"a": {"e": 0.9}, "b": {"e": 0.4}})
    assert not compare_runs(base, cur, tolerances={"e": 1.0}).passed
    assert compare_runs(base, cur, tolerances={"e": 1.0}, pass_rate_tolerance=0.5).passed
    with pytest.raises(LLMEvalError, match="negative"):
        compare_runs(base, cur, pass_rate_tolerance=-0.1)
