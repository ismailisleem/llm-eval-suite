import pytest

from llm_eval_suite.core.errors import EvaluatorError
from llm_eval_suite.core.models import Case, EvaluatorSpec, TargetOutput
from llm_eval_suite.core.registry import registry
from llm_eval_suite.evaluators.base import EvalContext
from llm_eval_suite.evaluators.factory import create_evaluator


# SCAFFOLD START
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


class Vectors:
    """An embedding provider returning fixed vectors [output_vector, reference_vector]."""

    name = "vectors"

    def __init__(self, output_vec, reference_vec):
        self.pair = [output_vec, reference_vec]

    def embed(self, texts):
        return self.pair


def judge(text, replies, expected=None, context=None, **config):
    """Run the llm_judge evaluator; returns (EvalResult, scripted_provider)."""
    registry.discover()
    provider = Scripted(*replies)
    evaluator = create_evaluator(EvaluatorSpec(type="llm_judge", config=config))
    case = Case(id="c1", input="What is 2+2?", expected=expected, context=context or [])
    result = evaluator.evaluate(
        case, TargetOutput(text=text), EvalContext(providers={"judge": provider})
    )
    return result, provider


# REQ: R-JDG-01
def test_json_reply_parsing():
    result, _ = judge("4", ['{"score": 5, "reason": "barely"}'], rubric="Answer must be correct")
    assert result.passed is False  # 0.5 is below the default threshold of 0.7
    assert result.score == 0.5
    assert result.reason == "barely"


# REQ: R-JDG-01 string score reply parsing: parse a string with score and reason
def test_string_score_reply_parsing():
    result, _ = judge("4", ["Score: 8, Reason: better"], rubric="Answer must be correct")
    assert result.passed is True
    assert result.score == 0.8
    assert result.reason == "better"


# REQ: R-JDG-01 string score reply parsing: parse a string with score and reason
def test_string_score_reply_parsing_high_score():
    result, _ = judge("4", ["Score: 10, Reason: perfect"], rubric="Answer must be correct")
    assert result.passed is True
    assert result.score == 1.0
    assert result.reason == "perfect"


# REQ: R-JDG-01 string score reply parsing: parse a string with score and reason
def test_string_score_reply_parsing_low_score():
    result, _ = judge("4", ["Score: 3, Reason: low"], rubric="Answer must be correct")
    assert result.passed is False  # 0.3 is below the default threshold of 0.7
    assert result.score == 0.3
    assert result.reason == "low"


# REQ: R-JDG-02 threshold and passed logic: parse a string with score and reason
def test_threshold_logic_at_default():
    result, _ = judge("4", ['{"score": 5, "reason": "barely"}'], rubric="Answer must be correct")
    assert result.passed is False  # Default threshold is 6


# REQ: R-JDG-02 threshold and passed logic: parse a string with score and reason
def test_threshold_logic_at_custom():
    result, _ = judge(
        "4", ['{"score": 5, "reason": "barely"}'], rubric="Answer must be correct", threshold=0.5
    )
    assert result.passed is True


# REQ: R-JDG-02 threshold and passed logic: invalid threshold error
def test_invalid_threshold_error():
    with pytest.raises(EvaluatorError):
        judge(
            "4",
            ['{"score": 5, "reason": "barely"}'],
            rubric="Answer must be correct",
            threshold="high",
        )


# REQ: R-JDG-02 threshold and passed logic: blank rubric error
def test_blank_rubric_error():
    with pytest.raises(EvaluatorError):
        judge("4", ['{"score": 5, "reason": "barely"}'], rubric="")


# REQ: R-JDG-03 retries: first reply unparseable then valid
def test_retries_unparseable_then_valid():
    result, provider = judge(
        "4",
        ["invalid", '{"score": 8, "reason": "better"}'],
        rubric="Answer must be correct",
        retries=1,
    )
    assert result.passed is True
    assert result.score == 0.8
    assert result.reason == "better"
    assert len(provider.prompts) == 2


# REQ: R-JDG-03 retries: retries=0 with garbage
def test_retries_zero_with_garbage():
    result, provider = judge("4", ["garbage"], rubric="Answer must be correct", retries=0)
    assert result.passed is False
    assert result.score == 0.0
    assert result.reason == "Judge failed: judge reply could not be parsed: 'garbage'"
    assert len(provider.prompts) == 1


# REQ: R-JDG-03 retries: all garbage with retries=2
def test_retries_all_garbage():
    result, provider = judge(
        "4", ["garbage", "garbage"], rubric="Answer must be correct", retries=2
    )
    assert result.passed is False
    assert result.score == 0.0
    assert result.reason == "Judge failed: judge reply could not be parsed: 'garbage'"
    assert len(provider.prompts) == 3


# REQ: R-JDG-04 prompt contents: rubric, question, expected, context, answer
def test_prompt_contents():
    _, provider = judge(
        "4",
        ['{"score": 7, "reason": "good"}'],
        expected="4",
        context=["This is a context line."],
        rubric="Answer must be correct",
    )
    assert "Answer must be correct" in provider.prompts[0]
    assert "What is 2+2?" in provider.prompts[0]
    assert "4" in provider.prompts[0]
    assert "This is a context line." in provider.prompts[0]
    assert "4" in provider.prompts[0]


# REQ: R-JDG-04 prompt contents: include_expected False
def test_prompt_contents_include_expected_false():
    _, provider = judge(
        "4",
        ['{"score": 7, "reason": "good"}'],
        include_expected=False,
        rubric="Answer must be correct",
    )
    assert "Answer must be correct" in provider.prompts[0]
    assert "What is 2+2?" in provider.prompts[0]
    assert "4" in provider.prompts[0]
    assert "expected answer" not in provider.prompts[0]


# REQ: R-JDG-05 missing provider errors
def test_missing_provider_error():
    evaluator = create_evaluator(EvaluatorSpec(type="llm_judge", config={"rubric": "r"}))
    case = Case(id="c1", input="q")
    with pytest.raises(EvaluatorError, match="no 'judge' provider"):
        evaluator.evaluate(case, TargetOutput(text="a"), EvalContext())


# REQ: R-JDG-05 custom provider role
def test_custom_provider_role():
    evaluator = create_evaluator(
        EvaluatorSpec(
            type="llm_judge", config={"rubric": "Answer must be correct", "provider": "strong"}
        )
    )
    case = Case(id="c1", input="What is 2+2?", expected="4")
    with pytest.raises(EvaluatorError, match="no 'strong' provider"):
        evaluator.evaluate(case, TargetOutput(text="4"), EvalContext(providers={}))
