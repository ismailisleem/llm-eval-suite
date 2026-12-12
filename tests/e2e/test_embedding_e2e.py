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


class Vectors:
    """An embedding provider returning fixed vectors [output_vector, reference_vector]."""

    name = "vectors"

    def __init__(self, output_vec, reference_vec):
        self.pair = [output_vec, reference_vec]

    def embed(self, texts):
        return self.pair


def judge(text, replies, expected=None, context=None, **config):
    """Run the llm_judge evaluator; returns (EvalResult, scripted_provider)."""
    from llm_eval_suite.core.registry import registry

    registry.discover()
    provider = Scripted(*replies)
    evaluator = create_evaluator(EvaluatorSpec(type="llm_judge", config=config))
    case = Case(id="c1", input="What is 2+2?", expected=expected, context=context or [])
    result = evaluator.evaluate(
        case, TargetOutput(text=text), EvalContext(providers={"judge": provider})
    )
    return result, provider


# REQ: R-JDG-01
def test_json_reply_scores_and_passes():
    result, _ = judge("4", ['{"score": 9, "reason": "correct"}'], rubric="Answer must be correct")
    assert result.passed is True
    assert result.score == 0.9
    assert result.reason == "correct"


# REQ: R-JDG-06
def test_embedding_similarity_identical_vectors_pass():
    evaluator = create_evaluator(
        EvaluatorSpec(type="embedding_similarity", config={"threshold": 0.8})
    )
    result = evaluator.evaluate(
        Case(id="c2", input="Test case", expected="expected answer"),
        TargetOutput(text="test answer"),
        EvalContext(providers={"embedding": Vectors([1, 0], [1, 0])}),
    )
    assert result.passed is True
    assert result.score == 1.0


# REQ: R-JDG-06
def test_embedding_similarity_orthogonal_vectors_fail():
    evaluator = create_evaluator(
        EvaluatorSpec(type="embedding_similarity", config={"threshold": 0.8})
    )
    result = evaluator.evaluate(
        Case(id="c3", input="Test case", expected="expected answer"),
        TargetOutput(text="test answer"),
        EvalContext(providers={"embedding": Vectors([1, 0], [0, 1])}),
    )
    assert result.passed is False
    assert result.score == 0.0
    assert result.details["cosine"] == 0.0


# REQ: R-JDG-06
def test_embedding_similarity_opposite_vectors_score_zero():
    evaluator = create_evaluator(
        EvaluatorSpec(type="embedding_similarity", config={"threshold": 0.8})
    )
    result = evaluator.evaluate(
        Case(id="c4", input="Test case", expected="expected answer"),
        TargetOutput(text="test answer"),
        EvalContext(providers={"embedding": Vectors([1, 0], [-1, 0])}),
    )
    assert result.passed is False
    assert result.score == 0.0
    assert result.details["cosine"] == -1.0


# REQ: R-JDG-06
def test_embedding_similarity_reference_override():
    evaluator = create_evaluator(
        EvaluatorSpec(type="embedding_similarity", config={"threshold": 0.8, "reference": [1, 0]})
    )
    result = evaluator.evaluate(
        Case(id="c5", input="Test case", expected="expected answer"),
        TargetOutput(text="test answer"),
        EvalContext(providers={"embedding": Vectors([1, 0], [0, 1])}),
    )
    assert result.passed is False
    assert result.score == 0.0
    assert result.details["cosine"] == 0.0


# REQ: R-JDG-07
def test_embedding_similarity_no_reference_error():
    evaluator = create_evaluator(
        EvaluatorSpec(type="embedding_similarity", config={"threshold": 0.8})
    )
    with pytest.raises(EvaluatorError) as excinfo:
        evaluator.evaluate(
            Case(id="c6", input="Test case", expected=None),
            TargetOutput(text="test answer"),
            EvalContext(providers={"embedding": Vectors([1, 0], [1, 0])}),
        )
    assert "no reference (set 'reference' or give the case an expected text)" in str(excinfo.value)


# REQ: R-JDG-07
def test_embedding_similarity_no_provider_error():
    evaluator = create_evaluator(
        EvaluatorSpec(type="embedding_similarity", config={"threshold": 0.8})
    )
    with pytest.raises(EvaluatorError) as excinfo:
        evaluator.evaluate(
            Case(id="c7", input="Test case", expected="expected answer"),
            TargetOutput(text="test answer"),
            EvalContext(providers={}),
        )
    assert "no 'embedding' provider" in str(excinfo.value)


# REQ: R-JDG-07
def test_embedding_similarity_broken_provider_down():
    class BrokenVectors(Vectors):
        def embed(self, texts):
            raise RuntimeError("down")

    evaluator = create_evaluator(
        EvaluatorSpec(type="embedding_similarity", config={"threshold": 0.8})
    )
    result = evaluator.evaluate(
        Case(id="c8", input="Test case", expected="expected answer"),
        TargetOutput(text="test answer"),
        EvalContext(providers={"embedding": BrokenVectors([1, 0], [1, 0])}),
    )
    assert result.passed is False
    assert "down" in result.reason
