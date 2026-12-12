import pytest

from llm_eval_suite.core.errors import LLMEvalError
from llm_eval_suite.core.models import CaseResult, EvalResult, Run, RunStatus, TargetOutput
from llm_eval_suite.services.compare import compare_runs, parse_tolerances


def make_run(run_id: str, passed: int, failed: int) -> Run:
    """A completed run with one evaluator "e" whose score mirrors the case outcome."""
    flags = [True] * passed + [False] * failed
    cases = [
        CaseResult(
            case_id=f"c{i}",
            output=TargetOutput(text="o"),
            results=[EvalResult(evaluator="e", score=1.0 if ok else 0.0, passed=ok)],
        )
        for i, ok in enumerate(flags)
    ]
    return Run(
        id=run_id, suite_name="s", target="t", status=RunStatus.COMPLETED, case_results=cases
    )


# parse_tolerances: list of "NAME=VALUE" strings -> dict[str, float]


def test_parse_tolerances_empty_list_gives_empty_dict():
    assert parse_tolerances([]) == {}


def test_parse_tolerances_single_pair():
    assert parse_tolerances(["relevance=0.1"]) == {"relevance": 0.1}


def test_parse_tolerances_multiple_pairs():
    assert parse_tolerances(["a=0.1", "b=0"]) == {"a": 0.1, "b": 0.0}


def test_parse_tolerances_accepts_unicode_names():
    assert parse_tolerances(["دقة=0.5"]) == {"دقة": 0.5}


def test_parse_tolerances_accepts_integer_and_zero_values():
    assert parse_tolerances(["a=1"]) == {"a": 1.0}
    assert parse_tolerances(["a=0"]) == {"a": 0.0}


def test_parse_tolerances_rejects_missing_equals():
    with pytest.raises(LLMEvalError, match="missing '='"):
        parse_tolerances(["relevance"])


def test_parse_tolerances_rejects_empty_name():
    with pytest.raises(LLMEvalError, match="empty name"):
        parse_tolerances(["=0.1"])


def test_parse_tolerances_rejects_non_number_value():
    with pytest.raises(LLMEvalError, match="non-number"):
        parse_tolerances(["relevance=abc"])


def test_parse_tolerances_rejects_empty_value():
    with pytest.raises(LLMEvalError, match="non-number"):
        parse_tolerances(["relevance="])


def test_parse_tolerances_splits_on_first_equals_only():
    # The value "b=0.1" is not a number, so the whole item is rejected.
    with pytest.raises(LLMEvalError, match="non-number"):
        parse_tolerances(["a=b=0.1"])


def test_parse_tolerances_fails_on_first_bad_item():
    with pytest.raises(LLMEvalError):
        parse_tolerances(["a=0.1", "broken", "c=0.2"])


# compare_runs: min_pass_rate gate


def test_min_pass_rate_none_adds_no_gate():
    # 3/10 passes with no minimum and no baseline drop: the comparison passes.
    baseline = make_run("baseline", 3, 7)
    current = make_run("current", 3, 7)

    result = compare_runs(baseline, current, min_pass_rate=None)

    assert result.passed
    assert result.notes == []


def test_min_pass_rate_fails_even_without_regression():
    # Baseline and current are identical, so nothing regressed, but 70% < 80%.
    baseline = make_run("baseline", 7, 3)
    current = make_run("current", 7, 3)

    result = compare_runs(baseline, current, min_pass_rate=0.8)

    assert not result.passed
    assert not any(e.regressed for e in result.evaluators)
    assert any("below the minimum" in note for note in result.notes)
    assert any("70%" in note and "80%" in note for note in result.notes)


def test_min_pass_rate_equal_to_current_rate_passes():
    baseline = make_run("baseline", 7, 3)
    current = make_run("current", 7, 3)

    result = compare_runs(baseline, current, min_pass_rate=0.7)

    assert result.passed
    assert result.notes == []


def test_min_pass_rate_checks_current_run_not_baseline():
    # Baseline is below the minimum, current is above it: the gate passes.
    baseline = make_run("baseline", 5, 5)
    current = make_run("current", 9, 1)

    result = compare_runs(baseline, current, min_pass_rate=0.8)

    assert result.passed
    assert result.notes == []


def test_min_pass_rate_one_requires_every_case_to_pass():
    baseline = make_run("baseline", 10, 0)
    current = make_run("current", 9, 1)

    result = compare_runs(baseline, current, min_pass_rate=1.0, pass_rate_tolerance=1.0)

    assert not result.passed
    assert any("below the minimum" in note for note in result.notes)


def test_min_pass_rate_zero_never_fails_the_gate():
    baseline = make_run("baseline", 0, 10)
    current = make_run("current", 0, 10)

    result = compare_runs(baseline, current, min_pass_rate=0.0)

    assert result.passed
    assert result.notes == []


@pytest.mark.parametrize("bad", [-0.1, 1.1])
def test_min_pass_rate_outside_unit_interval_is_an_error(bad):
    baseline = make_run("baseline", 5, 5)
    current = make_run("current", 5, 5)

    with pytest.raises(LLMEvalError, match="min_pass_rate must be between 0 and 1"):
        compare_runs(baseline, current, min_pass_rate=bad)


# compare_runs: pass_rate_tolerance gate


def test_pass_rate_tolerance_defaults_to_tolerance():
    # Pass rate drops 0.8 -> 0.7 (0.1). With tolerance=0.2 the rate gate allows it,
    # and the evaluator mean drop (also 0.1) is within 0.2 too.
    baseline = make_run("baseline", 8, 2)
    current = make_run("current", 7, 3)

    result = compare_runs(baseline, current, tolerance=0.2)

    assert result.passed


def test_pass_rate_tolerance_none_and_zero_tolerance_fail_on_drop():
    baseline = make_run("baseline", 8, 2)
    current = make_run("current", 7, 3)

    assert not compare_runs(baseline, current).passed
    assert not compare_runs(baseline, current, pass_rate_tolerance=0.0).passed


def test_pass_rate_drop_within_tolerance_passes():
    baseline = make_run("baseline", 8, 2)
    current = make_run("current", 7, 3)

    result = compare_runs(baseline, current, tolerance=0.1, pass_rate_tolerance=0.2)

    assert result.passed
    assert result.pass_rate_baseline == pytest.approx(0.8)
    assert result.pass_rate_current == pytest.approx(0.7)
    assert result.pass_rate_delta == pytest.approx(-0.1)


def test_pass_rate_drop_beyond_tolerance_fails():
    baseline = make_run("baseline", 8, 2)
    current = make_run("current", 7, 3)

    result = compare_runs(baseline, current, pass_rate_tolerance=0.05)

    assert not result.passed


def test_pass_rate_drop_exactly_at_tolerance_passes():
    baseline = make_run("baseline", 6, 4)
    current = make_run("current", 5, 5)

    result = compare_runs(baseline, current, tolerance=0.1, pass_rate_tolerance=0.1)

    assert result.passed


def test_pass_rate_identical_runs_pass_with_zero_tolerance():
    baseline = make_run("baseline", 5, 5)
    current = make_run("current", 5, 5)

    assert compare_runs(baseline, current, pass_rate_tolerance=0.0).passed


def test_pass_rate_improvement_passes_with_zero_tolerance():
    baseline = make_run("baseline", 5, 5)
    current = make_run("current", 9, 1)

    assert compare_runs(baseline, current, pass_rate_tolerance=0.0).passed


def test_pass_rate_tolerance_overrides_tolerance_for_rate_only():
    # Evaluator mean drops 0.1: within tolerance=0.5, so only the rate gate can fail.
    baseline = make_run("baseline", 8, 2)
    current = make_run("current", 7, 3)

    result = compare_runs(baseline, current, tolerance=0.5, pass_rate_tolerance=0.0)

    assert not result.passed
    assert not result.evaluators[0].regressed


def test_pass_rate_tolerance_does_not_govern_evaluator_mean_drop():
    # Pass rate drop (0.1) is within pass_rate_tolerance=1.0, but the evaluator mean
    # drop (0.1) exceeds its tolerance of 0.0, so the comparison fails on the evaluator.
    baseline = make_run("baseline", 8, 2)
    current = make_run("current", 7, 3)

    result = compare_runs(baseline, current, tolerance=0.0, pass_rate_tolerance=1.0)

    assert not result.passed
    assert result.evaluators[0].regressed
    assert result.evaluators[0].tolerance == 0.0


def test_evaluator_mean_drop_within_tolerance_passes_despite_zero_rate_tolerance():
    # tolerance governs the evaluator mean: 0.1 drop is allowed with tolerance=0.2,
    # and pass_rate_tolerance=0.2 covers the 0.1 pass-rate drop.
    baseline = make_run("baseline", 8, 2)
    current = make_run("current", 7, 3)

    result = compare_runs(baseline, current, tolerance=0.2, pass_rate_tolerance=0.2)

    assert result.passed
    assert not result.evaluators[0].regressed


def test_negative_pass_rate_tolerance_is_an_error():
    baseline = make_run("baseline", 5, 5)
    current = make_run("current", 5, 5)

    with pytest.raises(LLMEvalError, match="must not be negative"):
        compare_runs(baseline, current, pass_rate_tolerance=-0.1)


def test_empty_runs_compare_equal_and_pass():
    baseline = make_run("baseline", 0, 0)
    current = make_run("current", 0, 0)

    result = compare_runs(baseline, current, pass_rate_tolerance=0.0)

    assert result.passed
    assert result.pass_rate_delta == 0.0


# compare_runs: min_pass_rate and pass_rate_tolerance together


def test_min_gate_and_rate_tolerance_are_independent():
    # Rate drop 0.1 is allowed by pass_rate_tolerance=0.2, but current 0.7 < min 0.8.
    baseline = make_run("baseline", 8, 2)
    current = make_run("current", 7, 3)

    result = compare_runs(baseline, current, pass_rate_tolerance=0.2, min_pass_rate=0.8)

    assert not result.passed
    assert any("below the minimum" in note for note in result.notes)
