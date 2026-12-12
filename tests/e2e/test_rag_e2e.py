import pytest

from llm_eval_suite.core.errors import EvaluatorError
from llm_eval_suite.core.models import Case, EvaluatorSpec, TargetOutput
from llm_eval_suite.evaluators.base import EvalContext
from llm_eval_suite.evaluators.factory import create_evaluator


class Scripted:
    """A judge provider that returns the given replies one by one (last one repeats) and records prompts."""

    name = "scripted"

    def __init__(self, *replies):
        self.replies = list(replies)
        self.prompts = []

    def generate(self, prompt, *, system=None, **params):
        self.prompts.append(prompt)
        index = min(len(self.prompts) - 1, len(self.replies) - 1)
        return TargetOutput(text=self.replies[index])


def metric(
    eval_type,
    reply,
    answer="Alice wrote it",
    question="Who wrote the book?",
    expected="Alice",
    context=("Alice wrote the book in 1999.",),
    **config,
):
    """Run one metric. Returns (EvalResult, scripted_judge)."""
    from llm_eval_suite.core.registry import registry

    registry.discover()
    judge = Scripted(reply)
    evaluator = create_evaluator(EvaluatorSpec(type=eval_type, config=config))
    case = Case(id="c1", input=question, expected=expected, context=list(context))
    result = evaluator.evaluate(
        case, TargetOutput(text=answer), EvalContext(providers={"judge": judge})
    )
    return result, judge


# REQ: R-RAG-01
def test_faithfulness_high_score_passes():
    result, judge = metric("faithfulness", '{"score": 9, "reason": "all claims supported"}')
    assert result.passed is True
    assert result.score == 0.9
    assert result.evaluator == "faithfulness"
    assert "Alice wrote the book in 1999." in judge.prompts[0]


# REQ: R-RAG-01
def test_faithfulness_score_boundary():
    result, _judge = metric("faithfulness", '{"score": 8, "reason": "supported claims"}')
    assert result.passed is True
    assert result.score == 0.8


# REQ: R-RAG-01
def test_faithfulness_score_below_threshold():
    result, _judge = metric("faithfulness", '{"score": 7, "reason": "insufficient support"}')
    assert result.passed is False
    assert result.score == 0.7


# REQ: R-RAG-01
def test_faithfulness_custom_threshold():
    result, _judge = metric(
        "faithfulness", '{"score": 7, "reason": "insufficient support"}', threshold=0.6
    )
    assert result.passed is True
    assert result.score == 0.7


# REQ: R-RAG-02
def test_answer_relevance_pass():
    result, _judge = metric("answer_relevance", '{"score": 9, "reason": "relevant answer"}')
    assert result.passed is True
    assert result.score == 0.9


# REQ: R-RAG-02
def test_answer_relevance_fail():
    result, _judge = metric("answer_relevance", '{"score": 6, "reason": "irrelevant answer"}')
    assert result.passed is False
    assert result.score == 0.6


# REQ: R-RAG-02
def test_answer_relevance_missing_context_and_expected():
    result, _judge = metric(
        "answer_relevance",
        '{"score": 8, "reason": "partially relevant answer"}',
        context=(),
        expected=None,
    )
    assert result.passed is True
    assert result.score == 0.8


# REQ: R-RAG-03
def test_context_relevance_pass():
    result, _judge = metric("context_relevance", '{"score": 9, "reason": "contextually relevant"}')
    assert result.passed is True
    assert result.score == 0.9


# REQ: R-RAG-03
def test_context_relevance_fail():
    result, _judge = metric("context_relevance", '{"score": 6, "reason": "ungrounded"}')
    assert result.passed is False
    assert result.score == 0.6


# REQ: R-RAG-03
def test_context_relevance_missing_context():
    with pytest.raises(EvaluatorError):
        metric(
            "context_relevance", '{"score": 8, "reason": "partially relevant context"}', context=()
        )


# REQ: R-RAG-04
def test_groundedness_pass():
    result, _judge = metric("groundedness", '{"score": 9, "reason": "well grounded"}')
    assert result.passed is True
    assert result.score == 0.9


# REQ: R-RAG-04
def test_groundedness_fail():
    result, _judge = metric("groundedness", '{"score": 6, "reason": "ungrounded"}')
    assert result.passed is False
    assert result.score == 0.6


# REQ: R-RAG-04
def test_groundedness_missing_context_and_expected():
    with pytest.raises(EvaluatorError):
        metric(
            "groundedness",
            '{"score": 8, "reason": "partially grounded"}',
            context=(),
            expected=None,
        )


# REQ: R-RAG-04
def test_consistency_pass():
    result, _ = metric("consistency", '{"score": 9, "reason": "consistent"}')
    assert result.passed is True  # a HIGH score means NO contradiction


# REQ: R-RAG-04
def test_consistency_fail():
    result, _ = metric("consistency", '{"score": 2, "reason": "contradicts the context"}')
    assert result.passed is False  # a LOW score means a contradiction was found


# REQ: R-RAG-04
def test_consistency_missing_context_and_expected():
    with pytest.raises(EvaluatorError):
        metric(
            "consistency",
            '{"score": 8, "reason": "some contradiction"}',
            context=(),
            expected=None,
        )


# REQ: R-RAG-05
def test_robustness_garbage_reply():
    result, _judge = metric("faithfulness", "garbage reply", retries=0)
    assert result.passed is False
    assert "Judge failed" in result.reason


# REQ: R-RAG-05
def test_robustness_high_score_clamp():
    result, _judge = metric("faithfulness", '{"score": 11, "reason": "overly supported"}')
    assert result.score == 1.0


# REQ: R-RAG-05
def test_robustness_prose_reply():
    result, _judge = metric("faithfulness", "The score is 8 out of 10. Reason: supported claims.")
    assert result.passed is True
    assert result.score == 0.8


# REQ: R-RAG-06
def test_config_validation_invalid_threshold():
    with pytest.raises(EvaluatorError):
        create_evaluator(EvaluatorSpec(type="faithfulness", config={"threshold": 1.5}))


# REQ: R-RAG-06
def test_config_validation_negative_retries():
    with pytest.raises(EvaluatorError):
        create_evaluator(EvaluatorSpec(type="faithfulness", config={"retries": -1}))


# REQ: R-RAG-06
def test_unicode_handling():
    result, judge = metric(
        "faithfulness",
        '{"score": 9, "reason": "all claims supported"}',
        answer="كتبتها عليه",
        question="من كتب الكتاب؟",
        expected="عليه",
        context=("كتبت عليه الكتاب في 1999.",),
    )
    assert result.passed is True
    assert result.score == 0.9
    assert "كتبت عليه الكتاب في 1999." in judge.prompts[0]
