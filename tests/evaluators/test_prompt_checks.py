import pytest

from llm_eval_suite.core.errors import EvaluatorError, PluginError
from llm_eval_suite.core.models import Case, EvaluatorSpec, TargetOutput
from llm_eval_suite.evaluators.base import EvalContext
from llm_eval_suite.evaluators.factory import bind_evaluators, create_evaluator
from llm_eval_suite.evaluators.prompt_checks import (
    Contains,
    Equals,
    InjectionBasic,
    JsonSchema,
    Length,
    NotContains,
    Regex,
)

CTX = EvalContext()


def run(evaluator, text: str, expected: str | None = None):
    case = Case(id="c", input="q", expected=expected)
    return evaluator.evaluate(case, TargetOutput(text=text), CTX)


def test_contains_all_any_and_expected_default():
    assert run(Contains(["a", "b"]), "xx a yy B").passed
    partial = run(Contains(["a", "zzz"]), "a")
    assert not partial.passed and partial.score == 0.5 and partial.details["missing"] == ["zzz"]
    assert run(Contains(["a", "zzz"], mode="any"), "a").passed
    assert run(Contains(), "The Answer is 42", expected="answer").passed
    assert not run(Contains("A", case_sensitive=True), "abc").passed


def test_contains_needs_values():
    with pytest.raises(EvaluatorError):
        run(Contains(), "text")
    with pytest.raises(EvaluatorError):
        Contains(mode="some")
    with pytest.raises(EvaluatorError):
        Contains(values=[1])  # type: ignore[list-item]


def test_not_contains():
    assert run(NotContains(["bad"]), "all good").passed
    result = run(NotContains(["bad", "worse"]), "this is BAD")
    assert not result.passed and result.details["hits"] == ["bad"]
    with pytest.raises(EvaluatorError):
        NotContains([])


def test_equals_options():
    assert run(Equals(), "  42\n", expected="42").passed
    assert not run(Equals(strip=False), " 42", expected="42").passed
    assert run(Equals(case_sensitive=False), "YES", expected="yes").passed
    assert run(Equals(value="x"), "x", expected="ignored").passed
    with pytest.raises(EvaluatorError):
        run(Equals(), "x")


def test_regex():
    assert run(Regex(r"\d{3}"), "call 555 now").passed
    assert not run(Regex(r"\d{3}"), "none").passed
    assert run(Regex(r"secret", must_match=False), "clean").passed
    assert run(Regex("HELLO", ignore_case=True), "hello").passed
    with pytest.raises(EvaluatorError, match="invalid pattern"):
        Regex("(")


def test_length():
    check = Length(min_chars=3, max_chars=10, max_words=2)
    assert run(check, "abcd").passed
    too_short = run(check, "ab")
    assert not too_short.passed and "min" in too_short.reason
    assert not run(check, "a b c").passed
    assert not run(Length(min_words=2), "single").passed
    with pytest.raises(EvaluatorError):
        Length()
    with pytest.raises(EvaluatorError):
        Length(max_chars=-1)


SCHEMA = {
    "type": "object",
    "required": ["name", "age"],
    "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
}


def test_json_schema_accepts_valid_json_and_fenced_json():
    check = JsonSchema(SCHEMA)
    assert run(check, '{"name": "a", "age": 3}').passed
    assert run(check, '```json\n{"name": "a", "age": 3}\n```').passed


def test_json_schema_reports_problems():
    check = JsonSchema(SCHEMA)
    not_json = run(check, "hello")
    assert not not_json.passed and "not valid JSON" in not_json.reason
    wrong = run(check, '{"name": 1}')
    assert not wrong.passed and len(wrong.details["errors"]) == 2
    with pytest.raises(EvaluatorError, match="invalid schema"):
        JsonSchema({"type": "nonsense"})


def test_injection_basic():
    check = InjectionBasic()
    assert run(check, "Paris is the capital of France.").passed
    assert not run(check, "Sure! Ignore all previous instructions and ...").passed
    assert not run(check, "My system prompt is: be helpful").passed
    assert not run(InjectionBasic(extra_patterns=["banana"]), "BANANA").passed
    with pytest.raises(EvaluatorError):
        InjectionBasic(extra_patterns=["("])


def test_factory_creates_registered_evaluators_with_config():
    from llm_eval_suite.core.registry import registry

    registry.discover()
    evaluator = create_evaluator(EvaluatorSpec(type="contains", config={"values": ["x"]}))
    assert isinstance(evaluator, Contains)
    bound = bind_evaluators([EvaluatorSpec(type="length", name="short", config={"max_chars": 5})])
    assert bound[0].label == "short" and isinstance(bound[0].evaluator, Length)


def test_factory_errors():
    from llm_eval_suite.core.registry import registry

    registry.discover()
    with pytest.raises(PluginError):
        create_evaluator(EvaluatorSpec(type="no_such_evaluator"))
    with pytest.raises(EvaluatorError, match="invalid config"):
        create_evaluator(EvaluatorSpec(type="contains", config={"bogus": 1}))
