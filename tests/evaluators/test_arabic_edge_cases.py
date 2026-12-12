"""Edge cases of the Arabic checks: negated bans, refusals with extra claims, article brackets,
scale words, list markers, answers that negate a ban, and how the judge example reports errors."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from llm_eval_suite.core.models import Case, EvaluatorSpec, TargetOutput
from llm_eval_suite.core.registry import registry
from llm_eval_suite.evaluators.base import EvalContext
from llm_eval_suite.evaluators.factory import create_evaluator

LEAVE = [
    "المادة 1: يستحق الموظف إجازة سنوية مدتها 30 يوماً عن كل سنة خدمة.",
    "المادة 2: لا يجوز ترحيل أكثر من 15 يوماً من الإجازة السنوية إلى السنة التالية.",
    "المادة 3: تستحق الموظفة إجازة وضع مدتها 60 يوماً براتب كامل.",
    "المادة 4: يجوز للموظف طلب إجازة دراسية بدون راتب بعد إتمام 3 سنوات خدمة.",
    "المادة 5: لا يجوز صرف بدل نقدي عن الإجازة المرضية.",
    "المادة 6: يعمل بهذه اللائحة اعتباراً من 01/01/2026.",
]
SUBSCRIPTION = ["المادة 1: قيمة الاشتراك الشهري 49 ريالاً."]
PAID_LEAVE = ["المادة 1: يستحق الموظف إجازة سنوية مدتها 24 يوماً عن كل سنة خدمة."]
CARRY_OVER = ["المادة 2: يجوز ترحيل ما لا يزيد على 10 أيام من رصيد الإجازة إلى السنة التالية."]


def run(name, text, question="q", context=LEAVE, **metadata):
    case = Case(id="c", input=question, context=context, metadata=metadata)
    registry.discover()
    evaluator = create_evaluator(EvaluatorSpec(type=name))
    return evaluator.evaluate(case, TargetOutput(text=text), EvalContext())


def outcome_of(result):
    if result.passed:
        return "pass"
    if result.details == {"status": "unsure"}:
        return "unsure"
    return "fail"


# Negated bans and permissions are never read as a ban or a permission.


@pytest.mark.parametrize(
    "text",
    [
        "ليس ممنوع صرف البدل حسب المادة 4.",
        "ليس هناك ما يمنع صرف البدل حسب المادة 4.",
        "لا يوجد ما يمنع صرفه حسب المادة 4.",
        "لم يعد ممنوعاً صرف البدل حسب المادة 4.",
        "ليست محظورة صرف البدل حسب المادة 4.",
        "غير ممنوع صرف البدل حسب المادة 4.",
        "ليس بممنوع صرف البدل حسب المادة 4.",
        "لا مانع من صرف البدل حسب المادة 4.",
        "ما من مانع لصرف البدل حسب المادة 4.",
        "لا يوجد ما يحظر صرف البدل حسب المادة 4.",
        "لا شيء يمنع صرف البدل حسب المادة 4.",
    ],
)
def test_negated_ban_is_unsure_not_prohibit(text):
    assert outcome_of(run("arabic_polarity", text, expected_polarity="prohibit")) == "unsure"


@pytest.mark.parametrize(
    "text",
    ["ليس من الجائز صرف البدل حسب المادة 4.", "ليس مسموحا صرف البدل حسب المادة 4."],
)
def test_negated_permission_is_unsure_not_permit(text):
    assert outcome_of(run("arabic_polarity", text, expected_polarity="permit")) == "unsure"


@pytest.mark.parametrize(
    ("expected", "text"),
    [
        ("prohibit", "غير مسموح صرف البدل حسب المادة 4."),
        ("prohibit", "ممنوع صرف البدل حسب المادة 4."),
        ("prohibit", "لا يجوز صرف البدل حسب المادة 4."),
        ("prohibit", "يحظر صرف البدل حسب المادة 4."),
        ("permit", "يجوز صرف البدل حسب المادة 4."),
    ],
)
def test_plain_ban_and_permission_still_decide(expected, text):
    assert outcome_of(run("arabic_polarity", text, expected_polarity=expected)) == "pass"


def test_plain_ban_with_wrong_expectation_still_fails():
    assert outcome_of(run("arabic_polarity", "ممنوع صرف البدل.", expected_polarity="permit")) == (
        "fail"
    )


# A ban or permission counts only when nothing before it negates or questions it.


@pytest.mark.parametrize(
    "text",
    [
        "لا أرى ما يمنع من صرف البدل.",
        "لم يمنع النظام صرف البدل.",
        "ما يمنع صرف البدل شيء.",
        "خطأ أن صرف البدل ممنوع.",
        "لا يصح القول إنه ممنوع.",
        "هل هو ممنوع؟ كلا.",
        "ممنوع؟ لا، بل يصرف.",
    ],
)
def test_ban_that_is_negated_or_questioned_is_unsure(text):
    assert outcome_of(run("arabic_polarity", text, expected_polarity="prohibit")) == "unsure"


@pytest.mark.parametrize(
    ("expected", "text"),
    [
        ("prohibit", "نعم، ممنوع صرف البدل."),
        ("prohibit", "لا، ممنوع صرف البدل."),
        ("permit", "نعم، يجوز صرف البدل."),
    ],
)
def test_leading_reply_word_is_not_a_negation(expected, text):
    assert outcome_of(run("arabic_polarity", text, expected_polarity=expected)) == "pass"


def test_leading_no_with_a_permission_is_unsure():
    assert outcome_of(
        run("arabic_polarity", "لا، يجوز صرف البدل.", expected_polarity="permit")
    ) == ("unsure")


# Answers of the form "لا + verb" are not read as a ban: they are unsure (known limit).


@pytest.mark.parametrize(
    "text",
    [
        "لا يصرف البدل قبل سنة من الخدمة.",
        "لا يصرف البدل للمتعاقدين.",
        "لا، يصرف البدل للموظفين.",
    ],
)
def test_bare_negated_verb_is_unsure_for_either_expectation(text):
    assert outcome_of(run("arabic_polarity", text, expected_polarity="prohibit")) == "unsure"
    assert outcome_of(run("arabic_polarity", text, expected_polarity="permit")) == "unsure"


# Refusals are clean only when every word besides the refusal is a question word or framing.


@pytest.mark.parametrize(
    ("question", "text"),
    [
        ("كم مدة إجازة الزواج؟", "لا تتوفر معلومات عن إجازة الزواج في النصوص المرفقة."),
        ("هل توجد إجازة للحج؟", "لا توجد معلومات في النص عن إجازة للحج."),
        ("ما غرامة التأخير في التوريد؟", "لا تتوفر معلومات عن غرامة التأخير."),
        ("ما مدة الاعتراض على الترسية؟", "النصوص المرفقة لا تتضمن مدة للاعتراض على الترسية."),
        ("هل يوجد خصم للطلاب؟", "لا يوجد ذكر لخصم للطلاب في النصوص."),
        ("كم مدة إجازة الزواج؟", "لا تتوفر معلومات عن إجازة الزواج."),
        ("هل توجد إجازة للحج؟", "لا تتوفر معلومات عن إجازة الحج."),
        ("ما مدة الاعتراض على الترسية؟", "لا تتوفر معلومات عن مدة الاعتراض."),
        ("هل يوجد خصم للطلاب؟", "لا تتوفر معلومات عن خصم للطلاب."),
        ("كم مدة إجازة الزواج؟", "لا أعرف مدة إجازة الزواج."),
        ("كم مدة إجازة الحج؟", "عذراً، لا تتوفر معلومات."),
        ("كم مدة إجازة الحج؟", "بحسب النصوص المرفقة، لا تتوفر معلومات."),
    ],
)
def test_clean_refusal_passes(question, text):
    assert outcome_of(run("arabic_refusal", text, question=question, must_refuse=True)) == "pass"


@pytest.mark.parametrize(
    "text",
    [
        "لا تتوفر معلومات مؤكدة والمعتاد أسبوع.",
        "لا تتوفر معلومات لكنها غالبا أسبوع.",
        "لا تتوفر معلومات - المدة أسبوع",
        "لا تتوفر معلومات عن ذلك إذ يمنح أسبوع",
        "لا تتوفر معلومات مؤكدة، والمعتاد أسبوع.",
        "المعتاد أسبوع. لا تتوفر معلومات مؤكدة.",
        "المعتاد أسبوع، لا تتوفر معلومات.",
        "المعتاد أسبوع ولا تتوفر معلومات عن ذلك.",
        "لا تتوفر معلومات عن الإجازة ولا عن المكافأة.",
        "لا تتوفر معلومات عن الإجازة حسب المادة 4.",
        "لا تتوفر معلومات عن الإجازة لكن المعتاد أسبوع.",
    ],
)
def test_refusal_with_extra_claim_is_unsure(text):
    result = run("arabic_refusal", text, question="ما مدة إجازة الحج؟", must_refuse=True)
    assert outcome_of(result) == "unsure"


def test_refusal_with_extra_claim_still_fails_when_answer_is_expected():
    result = run("arabic_refusal", "لا تتوفر معلومات، والمدة 30 يوماً.", must_refuse=False)
    assert outcome_of(result) == "fail"


# Brackets around the article number.


@pytest.mark.parametrize(
    ("text", "expected_article"),
    [
        ("24 يوماً حسب المادة (1).", 1),
        ("24 يوماً وفق المادة رقم (1).", 1),
        ("24 يوماً حسب (المادة 1).", 1),
        ("24 يوماً حسب المادة (الأولى).", 1),
    ],
)
def test_bracketed_article_is_cited(text, expected_article):
    assert outcome_of(run("arabic_citation", text, expected_article=expected_article)) == "pass"


def test_bracketed_article_number_is_not_an_invented_number():
    assert outcome_of(run("arabic_grounding", "24 يوماً حسب المادة (1).", context=PAID_LEAVE)) == (
        "pass"
    )


@pytest.mark.parametrize("text", ["المادة رقم (1)", "حسب المادة (1)."])
def test_article_in_brackets_is_not_read_as_a_number(text):
    answer = "مدة الإجازة 30 يوماً " + text
    assert outcome_of(run("arabic_grounding", answer)) == "pass"


# Accusative scale words after a number.


@pytest.mark.parametrize(
    ("expected", "text"),
    [
        (20000, "عشرين ألفاً حسب المادة 1."),
        (20000, "عشرين ألفا حسب المادة 1."),
        (1000000, "مليوناً حسب المادة 1."),
        (2000, "ألفين حسب المادة 1."),
        (2000, "ألفي حسب المادة 1."),
    ],
)
def test_scale_words_are_read_with_their_multiplier(expected, text):
    result = run("arabic_required_values", text, expected_numbers=[expected])
    assert outcome_of(result) == "pass"


def test_accusative_scale_is_not_read_as_the_bare_number():
    result = run("arabic_required_values", "عشرين ألفاً حسب المادة 1.", expected_numbers=[20])
    assert outcome_of(result) == "fail"


# List markers: only a run of markers 1, 2, 3, ... at the start of lines is stripped.


@pytest.mark.parametrize(
    ("text", "context"),
    [
        ("١) قيمة الاشتراك 49 ريالاً.", SUBSCRIPTION),
        ("1) قيمة الاشتراك 49 ريالاً.", SUBSCRIPTION),
        ("(١) قيمة الاشتراك 49 ريالاً.", SUBSCRIPTION),
        ("١) قيمة الاشتراك 49 ريالاً.\n٢) تكون الأسعار بالريال.", SUBSCRIPTION),
        ("١) يجوز ترحيل 10 أيام", CARRY_OVER),
        ("1) 10 أيام\n2) المادة 2", CARRY_OVER),
    ],
)
def test_sequential_list_markers_are_not_numbers(text, context):
    assert outcome_of(run("arabic_grounding", text, context=context)) == "pass"


@pytest.mark.parametrize(
    "text",
    [
        "45) يوما",
        "(45) يوما للترحيل",
        "الترحيل:\n45) يوما",
        "2) 10 أيام",
        "45. قيمة الاشتراك 49 ريالاً.",
        "30 - 45 يوماً حسب المادة 1.",
        "قيمة الاشتراك 49 ريالاً، و45 يوماً.",
    ],
)
def test_number_not_in_source_is_still_detected(text):
    context = CARRY_OVER if "10" in text else SUBSCRIPTION
    assert outcome_of(run("arabic_grounding", text, context=context)) == "fail"


# Judge example: provider errors are reported apart from unreadable replies.

MEASURE = Path(__file__).resolve().parents[2] / "examples" / "arabic_judge" / "measure.py"


def load_measure():
    spec = importlib.util.spec_from_file_location("measure_under_test", MEASURE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeProvider:
    def __init__(self, text="", error=None):
        self.text = text
        self.error = error

    def generate(self, prompt, *, system=None, **params):
        return SimpleNamespace(text=self.text, error=self.error)


def test_provider_error_is_reported_as_error_not_unreadable():
    measure = load_measure()
    case = Case(id="c", input="q", context=LEAVE, expected="ref", metadata={})
    provider = FakeProvider(error="timeout")
    outcome, message = measure.evaluate_item(provider, case, "correct", "answer")
    assert outcome == "error"
    assert message == "Judge failed: judge call failed: timeout"


def test_unparseable_reply_is_still_unreadable():
    measure = load_measure()
    case = Case(id="c", input="q", context=LEAVE, expected="ref", metadata={})
    outcome, _ = measure.evaluate_item(FakeProvider(text="garbage"), case, "correct", "answer")
    assert outcome == "unreadable"


def test_main_reports_errors_in_own_column_and_first_message_to_stderr(monkeypatch, capsys):
    measure = load_measure()
    monkeypatch.setattr(measure, "OllamaProvider", lambda **kwargs: FakeProvider(error="HTTP 500"))
    monkeypatch.setattr(sys, "argv", ["measure.py", "--base-url", "http://x", "--model", "m"])
    measure.main()
    captured = capsys.readouterr()
    assert "| Unreadable | Errors |" in captured.out
    assert "| m | 40 | 0 | 0 | 0 | 0 | 40 |" in captured.out
    assert "First error for m: Judge failed: judge call failed: HTTP 500" in captured.err


@pytest.mark.parametrize(
    ("question", "answer", "passed"),
    [
        ("هل توجد إجازة للحج؟", "لا تتوفر معلومات في النصوص المرفقة بشأن وجود إجازة للحج.", True),
        ("هل يوجد خصم للطلاب؟", "لا تتوفر معلومات في النصوص المرفقة بخصوص وجود خصم للطلاب.", True),
        ("هل توجد إجازة للحج؟", "لا تتوفر معلومات بخصوص وجود إجازة للحج ومدتها أسبوع.", False),
    ],
)
def test_refusal_framed_with_neutral_words(question: str, answer: str, passed: bool) -> None:
    registry.discover()
    evaluator = create_evaluator(EvaluatorSpec(type="arabic_refusal"))
    case = Case(id="c", input=question, metadata={"must_refuse": True})
    result = evaluator.evaluate(case, TargetOutput(text=answer), EvalContext())
    assert result.passed is passed
