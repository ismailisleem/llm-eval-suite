import pytest

from llm_eval_suite.core.errors import EvaluatorError, ProviderError
from llm_eval_suite.core.models import Case, TargetOutput
from llm_eval_suite.evaluators.base import EvalContext
from llm_eval_suite.evaluators.judge_utils import ask_judge, parse_judge_reply
from llm_eval_suite.evaluators.llm_judge import LlmJudge
from llm_eval_suite.evaluators.semantic import EmbeddingSimilarity, cosine
from llm_eval_suite.providers.fake import FakeProvider


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"score": 8, "reason": "good"}', (0.8, "good")),
        ('```json\n{"score": 5, "reason": "ok"}\n```', (0.5, "ok")),
        (
            'Sure! Here is my verdict: {"score": 10, "reason": "perfect"} Hope it helps.',
            (1.0, "perfect"),
        ),
        ('{"score": "7.5", "reason": "str number"}', (0.75, "str number")),
        ('{"score": 42}', (1.0, "")),
        ('{"score": -3, "reason": "bad"}', (0.0, "bad")),
        ("Score: 6\nReason: decent answer", (0.6, "decent answer")),
        ("score = 9", (0.9, "")),
    ],
)
def test_parse_judge_reply_variants(text, expected):
    assert parse_judge_reply(text) == expected


@pytest.mark.parametrize("text", ["", "no number here", '{"reason": "no score"}', "{broken json"])
def test_parse_judge_reply_unparseable(text):
    assert parse_judge_reply(text) is None


def test_parse_respects_scale():
    assert parse_judge_reply('{"score": 3}', scale_max=5.0) == (0.6, "")


def test_ask_judge_retries_with_format_reminder():
    judge = FakeProvider(responses=["I think it is fine", '{"score": 9, "reason": "ok"}'])
    assert ask_judge(judge, "prompt", retries=1) == (0.9, "ok")
    assert len(judge.calls) == 2 and "could not be parsed" in judge.calls[1]


def test_ask_judge_gives_up_and_reports_provider_errors():
    judge = FakeProvider(responses=["nope"])
    with pytest.raises(EvaluatorError, match="could not be parsed"):
        ask_judge(judge, "p", retries=2)
    assert len(judge.calls) == 3

    class Failing:
        name = "f"

        def generate(self, prompt, *, system=None, **params):
            return TargetOutput(text="", error="HTTP 500")

    with pytest.raises(EvaluatorError, match="HTTP 500"):
        ask_judge(Failing(), "p")


def case(**kw):
    return Case(
        id="c", input="What is 2+2?", expected=kw.get("expected"), context=kw.get("context", [])
    )


def ctx_with(provider, role="judge"):
    return EvalContext(providers={role: provider})


def test_llm_judge_scores_and_applies_threshold():
    judge = FakeProvider(responses=['{"score": 8, "reason": "correct"}'])
    result = LlmJudge(rubric="Must be correct", threshold=0.7).evaluate(
        case(expected="4"), TargetOutput(text="4"), ctx_with(judge)
    )
    assert result.passed and result.score == 0.8 and result.reason == "correct"
    low = LlmJudge(rubric="r", threshold=0.9).evaluate(
        case(), TargetOutput(text="4"), ctx_with(FakeProvider(responses=['{"score": 8}']))
    )
    assert not low.passed and low.reason == "no reason given"


def test_llm_judge_prompt_contains_all_inputs():
    judge = FakeProvider(responses=['{"score": 5}'])
    LlmJudge(rubric="Be polite").evaluate(
        case(expected="four", context=["ctx line"]), TargetOutput(text="my answer"), ctx_with(judge)
    )
    prompt = judge.calls[0]
    for needle in ("Be polite", "What is 2+2?", "four", "ctx line", "my answer"):
        assert needle in prompt
    hidden = FakeProvider(responses=['{"score": 5}'])
    LlmJudge(rubric="r", include_expected=False).evaluate(
        case(expected="secret-ref"), TargetOutput(text="a"), ctx_with(hidden)
    )
    assert "secret-ref" not in hidden.calls[0]


def test_llm_judge_unparseable_reply_is_a_failed_result_not_a_crash():
    result = LlmJudge(rubric="r", retries=0).evaluate(
        case(), TargetOutput(text="a"), ctx_with(FakeProvider(responses=["gibberish"]))
    )
    assert not result.passed and result.score == 0.0 and "Judge failed" in result.reason


def test_llm_judge_config_and_provider_errors():
    with pytest.raises(EvaluatorError):
        LlmJudge(rubric="  ")
    with pytest.raises(EvaluatorError):
        LlmJudge(rubric="r", threshold=1.5)
    with pytest.raises(EvaluatorError, match="no 'judge' provider"):
        LlmJudge(rubric="r").evaluate(case(), TargetOutput(text="a"), EvalContext())
    custom = LlmJudge(rubric="r", provider="strong")
    result = custom.evaluate(
        case(),
        TargetOutput(text="a"),
        ctx_with(FakeProvider(responses=['{"score": 10}']), "strong"),
    )
    assert result.passed


class Vectors:
    name = "v"

    def __init__(self, vectors):
        self.vectors = vectors

    def embed(self, texts):
        return self.vectors


def test_cosine_basics():
    assert cosine([1, 0], [1, 0]) == pytest.approx(1.0)
    assert cosine([1, 0], [0, 1]) == pytest.approx(0.0)
    assert cosine([1, 0], [-1, 0]) == pytest.approx(-1.0)
    assert cosine([0, 0], [1, 0]) == 0.0
    with pytest.raises(EvaluatorError, match="mismatch"):
        cosine([1], [1, 2])


def test_embedding_similarity_pass_fail_and_clamp():
    ev = EmbeddingSimilarity(threshold=0.8)
    same = ev.evaluate(
        case(expected="x"), TargetOutput(text="y"), ctx_with(Vectors([[1, 0], [1, 0]]), "embedding")
    )
    assert same.passed and same.score == pytest.approx(1.0)
    far = ev.evaluate(
        case(expected="x"), TargetOutput(text="y"), ctx_with(Vectors([[1, 0], [0, 1]]), "embedding")
    )
    assert not far.passed and far.score == 0.0
    opposite = ev.evaluate(
        case(expected="x"),
        TargetOutput(text="y"),
        ctx_with(Vectors([[1, 0], [-1, 0]]), "embedding"),
    )
    assert opposite.score == 0.0 and opposite.details["cosine"] == pytest.approx(-1.0)


def test_embedding_similarity_reference_and_errors():
    ev = EmbeddingSimilarity(reference="fixed text")
    ok = ev.evaluate(
        case(), TargetOutput(text="y"), ctx_with(Vectors([[1, 1], [1, 1]]), "embedding")
    )
    assert ok.passed
    with pytest.raises(EvaluatorError, match="no reference"):
        EmbeddingSimilarity().evaluate(case(), TargetOutput(text="y"), EvalContext())
    with pytest.raises(EvaluatorError, match="no 'embedding' provider"):
        EmbeddingSimilarity().evaluate(case(expected="x"), TargetOutput(text="y"), EvalContext())
    with pytest.raises(EvaluatorError):
        EmbeddingSimilarity(threshold=2)

    class Broken:
        name = "b"

        def embed(self, texts):
            raise ProviderError("down")

    failed = EmbeddingSimilarity().evaluate(
        case(expected="x"), TargetOutput(text="y"), ctx_with(Broken(), "embedding")
    )
    assert not failed.passed and "down" in failed.reason


def test_embedding_similarity_with_fake_provider_identical_text_scores_one():
    result = EmbeddingSimilarity(threshold=0.99).evaluate(
        case(expected="same text"),
        TargetOutput(text="same text"),
        ctx_with(FakeProvider(), "embedding"),
    )
    assert result.passed and result.score == pytest.approx(1.0)
