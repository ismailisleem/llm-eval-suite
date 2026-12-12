"""End to end: run a suite twice through the runner and storage, then compare the stored runs."""

import pytest

from llm_eval_suite.core.errors import LLMEvalError
from llm_eval_suite.core.models import Case, EvalResult, EvaluatorSpec, Suite, TargetOutput
from llm_eval_suite.runner import EvaluatorBinding, run_suite
from llm_eval_suite.services.compare import CaseChange, compare_runs
from llm_eval_suite.storage.sqlite import SqliteStorage


class Answers:
    """A provider that answers from a fixed table: question -> answer."""

    name = "answers"

    def __init__(self, table):
        self.table = table

    def generate(self, prompt, *, system=None, **params):
        return TargetOutput(text=self.table.get(prompt, "i do not know"))


class ExactMatch:
    name = "exact"

    def evaluate(self, case, output, ctx):
        ok = output.text == case.expected
        return EvalResult(evaluator="exact", score=1.0 if ok else 0.0, passed=ok)


SUITE = Suite(
    name="qa",
    cases=[Case(id=f"q{i}", input=f"question {i}", expected=f"answer {i}") for i in range(4)],
    evaluators=[EvaluatorSpec(type="exact")],
)
GOOD = {f"question {i}": f"answer {i}" for i in range(4)}


def execute(storage, run_id, table, suite=SUITE):
    bindings = [EvaluatorBinding(suite.evaluators[0], ExactMatch())]
    run_suite(suite, Answers(table), bindings, storage, run_id=run_id)
    run = storage.get_run(run_id)
    assert run is not None
    return run


# REQ: R-CMP-01
def test_same_model_twice_has_no_regression(tmp_path):
    storage = SqliteStorage(tmp_path / "r.db")
    baseline = execute(storage, "base", GOOD)
    current = execute(storage, "cur", GOOD)
    result = compare_runs(baseline, current)
    assert result.passed and result.pass_rate_delta == 0.0
    assert set(result.cases.values()) == {CaseChange.UNCHANGED}


# REQ: R-CMP-02
def test_degraded_model_is_flagged_with_the_failing_cases(tmp_path):
    storage = SqliteStorage(tmp_path / "r.db")
    baseline = execute(storage, "base", GOOD)
    worse = {**GOOD, "question 1": "wrong", "question 3": "wrong"}
    current = execute(storage, "cur", worse)
    result = compare_runs(baseline, current)
    assert not result.passed
    assert result.pass_rate_delta == pytest.approx(-0.5)
    assert result.cases["q1"] is CaseChange.REGRESSED and result.cases["q3"] is CaseChange.REGRESSED
    assert result.cases["q0"] is CaseChange.UNCHANGED
    assert "exact" in result.regressions and "q1" in result.regressions
    exact = result.evaluators[0]
    assert exact.baseline == 1.0 and exact.current == 0.5 and exact.delta == pytest.approx(-0.5)


# REQ: R-CMP-02
def test_tolerance_accepts_small_drop_and_rejects_larger_one(tmp_path):
    storage = SqliteStorage(tmp_path / "r.db")
    baseline = execute(storage, "base", GOOD)
    one_wrong = execute(storage, "cur", {**GOOD, "question 0": "wrong"})  # mean 1.0 -> 0.75
    assert compare_runs(baseline, one_wrong, tolerance=0.25).passed  # exactly at tolerance
    assert not compare_runs(baseline, one_wrong, tolerance=0.2).passed
    assert compare_runs(
        baseline, one_wrong, tolerances={"exact": 0.3}, pass_rate_tolerance=0.3
    ).passed
    # without a pass-rate tolerance the 25% pass-rate drop still fails the comparison
    assert not compare_runs(baseline, one_wrong, tolerances={"exact": 0.3}).passed


# REQ: R-CMP-03
def test_improvement_and_fixed_cases(tmp_path):
    storage = SqliteStorage(tmp_path / "r.db")
    baseline = execute(storage, "base", {**GOOD, "question 2": "wrong"})
    current = execute(storage, "cur", GOOD)
    result = compare_runs(baseline, current)
    assert result.passed and result.cases["q2"] is CaseChange.FIXED
    assert result.pass_rate_delta == pytest.approx(0.25)


# REQ: R-CMP-03
def test_new_and_removed_cases_when_the_suite_changed(tmp_path):
    storage = SqliteStorage(tmp_path / "r.db")
    baseline = execute(storage, "base", GOOD)
    smaller = SUITE.model_copy(
        update={"cases": SUITE.cases[:3] + [Case(id="extra", input="e", expected="x")]}
    )
    current = execute(storage, "cur", {**GOOD, "e": "x"}, suite=smaller)
    result = compare_runs(baseline, current)
    assert result.cases["q3"] is CaseChange.REMOVED
    assert result.cases["extra"] is CaseChange.NEW
    assert result.passed


# REQ: R-CMP-03
def test_fail_on_case_regression_catches_hidden_regressions(tmp_path):
    storage = SqliteStorage(tmp_path / "r.db")
    baseline = execute(storage, "base", {**GOOD, "question 0": "wrong"})
    # q0 fixed but q1 broken: the mean score and pass rate stay identical
    current = execute(storage, "cur", {**GOOD, "question 1": "wrong"})
    assert compare_runs(baseline, current).passed
    strict = compare_runs(baseline, current, fail_on_case_regression=True)
    assert not strict.passed and strict.regressions == ["q1"]


# REQ: R-CMP-04
def test_comparing_different_suites_is_rejected(tmp_path):
    storage = SqliteStorage(tmp_path / "r.db")
    baseline = execute(storage, "base", GOOD)
    other = SUITE.model_copy(update={"name": "other"})
    current = execute(storage, "cur", GOOD, suite=other)
    with pytest.raises(LLMEvalError, match="different suites"):
        compare_runs(baseline, current)
    with pytest.raises(LLMEvalError, match="negative"):
        compare_runs(baseline, baseline, tolerance=-1)


# REQ: R-CMP-05
def test_unicode_case_ids_and_evaluator_names_survive_storage_and_compare(tmp_path):
    suite = Suite(
        name="عربي",
        cases=[Case(id="سؤال-1", input="مرحبا", expected="أهلا")],
        evaluators=[EvaluatorSpec(type="exact", name="تطابق")],
    )
    storage = SqliteStorage(tmp_path / "r.db")
    baseline = execute(storage, "b", {"مرحبا": "أهلا"}, suite=suite)
    current = execute(storage, "c", {"مرحبا": "خطأ"}, suite=suite)
    result = compare_runs(baseline, current)
    assert not result.passed
    assert result.cases["سؤال-1"] is CaseChange.REGRESSED
    assert result.evaluators[0].evaluator == "تطابق"
