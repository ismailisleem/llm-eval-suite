# Scaffold
from llm_eval_suite.core.models import Case, EvaluatorSpec, TargetOutput
from llm_eval_suite.core.registry import registry
from llm_eval_suite.evaluators.base import EvalContext
from llm_eval_suite.evaluators.factory import create_evaluator


class Scripted:
    name = "scripted"

    def __init__(self, reply):
        self.reply = reply

    def generate(self, prompt, *, system=None, **params):
        return TargetOutput(text=self.reply)


def _run(kind, reply, **config):
    registry.discover()
    evaluator = create_evaluator(EvaluatorSpec(type=kind, config=config))
    case = Case(id="c1", input="q", expected="a", context=["ctx"])
    return evaluator.evaluate(
        case, TargetOutput(text="a"), EvalContext(providers={"judge": Scripted(reply)})
    )


def judge(reply):
    return _run("llm_judge", reply, rubric="Be correct")


def metric(
    name, reply
):  # name: faithfulness, answer_relevance, context_relevance, context_recall, groundedness, consistency
    return _run(name, reply)


import pytest


# REQ: R-JDG-08
def test_judge_valid_reply():
    # Valid reply
    result = judge('{"score": 7, "reason": "ok"}')
    assert result.score == 0.7
    assert result.details["raw_score"] == 7.0
    assert "rubric" in result.details


# REQ: R-JDG-08
def test_judge_unparseable_reply():
    # Unparseable reply
    result = judge("garbage")
    assert not result.passed
    assert "raw_score" not in result.details


# REQ: R-JDG-08
@pytest.mark.parametrize(
    "name,reply",
    [
        ("faithfulness", '{"score": 8, "reason": "good"}'),
        ("answer_relevance", '{"score": 6, "reason": "average"}'),
        ("context_relevance", '{"score": 9, "reason": "excellent"}'),
        ("context_recall", '{"score": 5, "reason": "below average"}'),
        ("groundedness", '{"score": 7, "reason": "ok"}'),
        ("consistency", '{"score": 10, "reason": "perfect"}'),
    ],
)
def test_metric_valid_reply(name, reply):
    # Valid reply
    result = metric(name, reply)
    expected_score = float(reply.split('"score":')[1].split(",")[0])
    assert result.score == expected_score / 10
    assert result.details["raw_score"] == expected_score


# REQ: R-JDG-08
@pytest.mark.parametrize(
    "name",
    [
        "faithfulness",
        "answer_relevance",
        "context_relevance",
        "context_recall",
        "groundedness",
        "consistency",
    ],
)
def test_metric_unparseable_reply(name):
    # Unparseable reply
    result = metric(name, "garbage")
    assert not result.passed
    assert "raw_score" not in result.details
