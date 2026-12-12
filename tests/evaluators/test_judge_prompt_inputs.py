from llm_eval_suite.core.models import Case, TargetOutput
from llm_eval_suite.evaluators.judged_metrics import (
    AnswerRelevance,
    Consistency,
    ContextRecall,
    ContextRelevance,
    Faithfulness,
    Groundedness,
)

# Test data
case = Case(id="c", input="Q_MARK", context=["CTX_MARK"], expected="EXP_MARK")
output = TargetOutput(text="ANS_MARK")


def test_faithfulness():
    metric = Faithfulness()
    prompt = metric.build_prompt(case, output)
    assert "Q_MARK" in prompt
    assert "CTX_MARK" in prompt
    assert "EXP_MARK" in prompt
    assert "ANS_MARK" in prompt


def test_answer_relevance():
    metric = AnswerRelevance()
    prompt = metric.build_prompt(case, output)
    assert "Q_MARK" in prompt
    assert "CTX_MARK" in prompt
    assert "EXP_MARK" in prompt
    assert "ANS_MARK" in prompt


def test_context_relevance():
    metric = ContextRelevance()
    prompt = metric.build_prompt(case, output)
    assert "Q_MARK" in prompt
    assert "CTX_MARK" in prompt
    assert "EXP_MARK" not in prompt  # No expected answer for this metric
    assert "ANS_MARK" not in prompt  # No assistant answer for this metric


def test_context_recall():
    metric = ContextRecall()
    prompt = metric.build_prompt(case, output)
    assert "Q_MARK" in prompt
    assert "CTX_MARK" in prompt
    assert "EXP_MARK" in prompt
    assert "ANS_MARK" not in prompt  # No assistant answer for this metric


def test_groundedness():
    metric = Groundedness()
    prompt = metric.build_prompt(case, output)
    assert "Q_MARK" in prompt
    assert "CTX_MARK" in prompt
    assert "EXP_MARK" in prompt
    assert "ANS_MARK" in prompt


def test_consistency():
    metric = Consistency()
    prompt = metric.build_prompt(case, output)
    assert "Q_MARK" in prompt
    assert "CTX_MARK" in prompt
    assert "EXP_MARK" in prompt
    assert "ANS_MARK" in prompt
