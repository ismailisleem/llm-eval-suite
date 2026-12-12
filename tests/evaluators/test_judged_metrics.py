import pytest

from llm_eval_suite.core.errors import EvaluatorError
from llm_eval_suite.core.models import Case, EvaluatorSpec, TargetOutput
from llm_eval_suite.core.registry import registry
from llm_eval_suite.evaluators.base import EvalContext
from llm_eval_suite.evaluators.factory import create_evaluator
from llm_eval_suite.providers.fake import FakeProvider

METRICS = [
    "faithfulness",
    "answer_relevance",
    "context_relevance",
    "context_recall",
    "groundedness",
    "consistency",
]


def run(metric, reply='{"score": 9, "reason": "ok"}', case=None, **config):
    registry.discover()
    judge = FakeProvider(responses=[reply])
    evaluator = create_evaluator(EvaluatorSpec(type=metric, config=config))
    case = case or Case(
        id="c", input="Who wrote it?", expected="Alice", context=["Alice wrote it."]
    )
    return evaluator.evaluate(
        case, TargetOutput(text="Alice"), EvalContext(providers={"judge": judge})
    ), judge


@pytest.mark.parametrize("metric", METRICS)
def test_every_metric_scores_applies_threshold_and_sends_a_full_prompt(metric):
    result, judge = run(metric)
    assert result.evaluator == metric and result.passed and result.score == 0.9
    prompt = judge.calls[0]
    for needle in ("Who wrote it?", "Alice wrote it.", "Alice"):
        assert needle in prompt
    low, _ = run(metric, '{"score": 6}')
    assert not low.passed
    custom, _ = run(metric, '{"score": 6}', threshold=0.5)
    assert custom.passed


@pytest.mark.parametrize("metric", METRICS)
def test_every_metric_turns_judge_garbage_into_failed_result(metric):
    result, _ = run(metric, "no idea", retries=0)
    assert not result.passed and result.score == 0.0 and "Judge failed" in result.reason


@pytest.mark.parametrize("metric", ["faithfulness", "context_relevance", "context_recall"])
def test_context_metrics_need_context(metric):
    with pytest.raises(EvaluatorError, match="no context"):
        run(metric, case=Case(id="c", input="q", expected="a"))


def test_context_recall_needs_expected():
    with pytest.raises(EvaluatorError, match="no expected"):
        run("context_recall", case=Case(id="c", input="q", context=["c"]))


@pytest.mark.parametrize("metric", ["groundedness", "consistency"])
def test_hallucination_metrics_need_context_or_expected(metric):
    with pytest.raises(EvaluatorError, match="context or an expected"):
        run(metric, case=Case(id="c", input="q"))
    only_expected, _ = run(metric, case=Case(id="c", input="q", expected="a"))
    only_context, _ = run(metric, case=Case(id="c", input="q", context=["c"]))
    assert only_expected.passed and only_context.passed


def test_answer_relevance_works_without_context_or_expected():
    result, _ = run("answer_relevance", case=Case(id="c", input="q"))
    assert result.passed


@pytest.mark.parametrize("metric", METRICS)
def test_config_validation_and_missing_provider(metric):
    with pytest.raises(EvaluatorError):
        run(metric, threshold=1.2)
    with pytest.raises(EvaluatorError):
        run(metric, retries=-1)
    evaluator = create_evaluator(EvaluatorSpec(type=metric))
    case = Case(id="c", input="q", expected="a", context=["c"])
    with pytest.raises(EvaluatorError, match="no 'judge' provider"):
        evaluator.evaluate(case, TargetOutput(text="x"), EvalContext())


def test_all_metrics_are_registered_as_entry_points():
    registry.discover()
    assert set(METRICS) <= set(registry.names("evaluators"))
