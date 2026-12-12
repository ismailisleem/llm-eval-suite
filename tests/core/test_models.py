import pytest
from pydantic import ValidationError

from llm_eval_suite.core.models import (
    Case,
    CaseResult,
    EvalResult,
    EvaluatorSpec,
    Run,
    Suite,
    TargetOutput,
)


def test_case_model():
    """Test Case model construction."""
    case = Case(id="test_case", input="test input")
    assert case.id == "test_case"
    assert case.input == "test input"


def test_evaluator_spec_model():
    """Test EvaluatorSpec model construction."""
    evaluator = EvaluatorSpec(type="test_type", name="test_name", threshold=0.5)
    assert evaluator.type == "test_type"
    assert evaluator.name == "test_name"
    assert evaluator.threshold == 0.5


def test_suite_model():
    """Test Suite model construction."""
    case = Case(id="test_case", input="test input")
    evaluator = EvaluatorSpec(type="test_type", name="test_name")

    suite = Suite(name="test_suite", cases=[case], evaluators=[evaluator])
    assert suite.name == "test_suite"
    assert len(suite.cases) == 1
    assert len(suite.evaluators) == 1


def test_target_output_model():
    """Test TargetOutput model construction."""
    output = TargetOutput(text="test text")
    assert output.text == "test text"


def test_eval_result_model():
    """Test EvalResult model construction."""
    result = EvalResult(evaluator="test_evaluator", score=0.8, passed=True)
    assert result.evaluator == "test_evaluator"
    assert result.score == 0.8
    assert result.passed is True


def test_case_result_model():
    """Test CaseResult model construction."""
    output = TargetOutput(text="test text")
    result = EvalResult(evaluator="test_evaluator", score=0.8, passed=True)

    case_result = CaseResult(case_id="test_case", output=output, results=[result])
    assert case_result.case_id == "test_case"
    assert len(case_result.results) == 1


def test_run_model():
    """Test Run model construction."""
    # Test basic run construction
    run = Run(id="test_run", suite_name="test_suite", target="test_target")
    assert run.id == "test_run"
    assert run.suite_name == "test_suite"
    assert run.target == "test_target"
    assert run.status == "pending"

    # Test with all fields
    run = Run(
        id="test_run",
        suite_name="test_suite",
        target="test_target",
        status="running",
        started_at=None,
        finished_at=None,
        case_results=[],
    )
    assert run.id == "test_run"
    assert run.suite_name == "test_suite"
    assert run.target == "test_target"
    assert run.status == "running"


def test_run_pass_rate():
    """Test Run pass rate calculation."""
    # Test empty run
    run = Run(id="test_run", suite_name="test_suite", target="test_target")
    assert run.pass_rate() == 0.0

    # Test run with case results
    output1 = TargetOutput(text="test text 1")
    result1 = EvalResult(evaluator="eval1", score=0.8, passed=True)
    case_result1 = CaseResult(case_id="case1", output=output1, results=[result1])

    output2 = TargetOutput(text="test text 2")
    result2 = EvalResult(evaluator="eval2", score=0.3, passed=False)
    case_result2 = CaseResult(case_id="case2", output=output2, results=[result2])

    run = Run(
        id="test_run",
        suite_name="test_suite",
        target="test_target",
        case_results=[case_result1, case_result2],
    )

    # 1 passed out of 2 cases -> pass rate should be 0.5
    assert run.pass_rate() == 0.5


def test_run_mean_score():
    """Test Run mean score calculation."""
    # Test empty run
    run = Run(id="test_run", suite_name="test_suite", target="test_target")
    assert run.mean_score() == 0.0

    # Test run with case results
    output1 = TargetOutput(text="test text 1")
    result1 = EvalResult(evaluator="eval1", score=0.8, passed=True)
    case_result1 = CaseResult(case_id="case1", output=output1, results=[result1])

    output2 = TargetOutput(text="test text 2")
    result2 = EvalResult(evaluator="eval2", score=0.3, passed=True)
    case_result2 = CaseResult(case_id="case2", output=output2, results=[result2])

    run = Run(
        id="test_run",
        suite_name="test_suite",
        target="test_target",
        case_results=[case_result1, case_result2],
    )

    # Mean of scores 0.8 and 0.3 -> 1.1 / 2 = 0.55
    assert run.mean_score() == pytest.approx(0.55)

    # Test per-evaluator filtering
    assert run.mean_score(evaluator="eval1") == pytest.approx(0.8)
    assert run.mean_score(evaluator="eval2") == pytest.approx(0.3)
    assert run.mean_score(evaluator="nonexistent") == 0.0


def test_run_json_serialization():
    """Test Run JSON serialization."""
    run = Run(id="test_run", suite_name="test_suite", target="test_target")
    json_data = run.model_dump()
    assert json_data["id"] == "test_run"
    assert json_data["suite_name"] == "test_suite"
    assert json_data["target"] == "test_target"

    # Test round-trip
    run2 = Run(**json_data)
    assert run2.id == "test_run"
    assert run2.suite_name == "test_suite"
    assert run2.target == "test_target"


def test_eval_result_score_validation():
    """Test EvalResult score validation."""
    # Test valid scores
    result = EvalResult(evaluator="test_evaluator", score=0.5, passed=True)
    assert result.score == 0.5

    # Test invalid scores (less than 0)
    with pytest.raises(ValidationError):
        EvalResult(evaluator="test_evaluator", score=-0.1, passed=True)

    # Test invalid scores (greater than 1)
    with pytest.raises(ValidationError):
        EvalResult(evaluator="test_evaluator", score=1.1, passed=True)
