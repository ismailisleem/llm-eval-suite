"""Behaviour of the Arabic checks: applicability, pass/fail/unsure outcomes, and metadata validation."""

import pytest

from llm_eval_suite.core.errors import EvaluatorError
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
PROCUREMENT = [
    "المادة 1: لا تقل مدة طرح المناقصة العامة عن 21 يوماً.",
    "المادة 2: يجب تقديم ضمان ابتدائي بنسبة 2% من قيمة العطاء.",
    "المادة 3: يجوز الشراء المباشر إذا لم تتجاوز القيمة 50000 ريال.",
    "المادة 4: يحظر على أعضاء لجنة فتح المظاريف تقديم عطاءات.",
    "المادة 5: تعاد الضمانات خلال 14 يوماً من إعلان الترسية.",
    "المادة 6: يعمل بهذه اللائحة من تاريخ 15/03/2026.",
]


def check(name):
    registry.discover()
    return create_evaluator(EvaluatorSpec(type=name))


def run(name, text, question="q", context=LEAVE, **metadata):
    case = Case(id="c", input=question, context=context, metadata=metadata)
    return check(name).evaluate(case, TargetOutput(text=text), EvalContext())


def assert_outcome(result, outcome):
    if outcome == "pass":
        assert result.passed and result.score == 1.0
    elif outcome == "fail":
        assert not result.passed and result.score == 0.0 and "status" not in result.details
    else:
        assert not result.passed and result.details == {"status": "unsure"}


@pytest.mark.parametrize(
    ("name", "metadata", "context", "expected"),
    [
        ("arabic_grounding", {}, LEAVE, True),
        ("arabic_grounding", {}, [], False),
        ("arabic_required_values", {"expected_numbers": [30]}, LEAVE, True),
        ("arabic_required_values", {"expected_dates": ["2026-01-01"]}, LEAVE, True),
        ("arabic_required_values", {"expected_polarity": "permit"}, LEAVE, False),
        ("arabic_polarity", {"expected_polarity": "permit"}, LEAVE, True),
        ("arabic_polarity", {"expected_article": 1}, LEAVE, False),
        ("arabic_citation", {"expected_article": 1}, LEAVE, True),
        ("arabic_citation", {"must_refuse": True}, LEAVE, False),
        ("arabic_refusal", {"must_refuse": False}, LEAVE, True),
        ("arabic_refusal", {"expected_article": 1}, LEAVE, False),
    ],
)
def test_each_check_applies_only_when_its_metadata_is_present(name, metadata, context, expected):
    case = Case(id="c", input="q", context=context, metadata=metadata)
    assert check(name).applies(case) is expected


@pytest.mark.parametrize(
    ("question", "text", "passed"),
    [
        ("ما مدة الإجازة السنوية؟", "مدة الإجازة السنوية 30 يوماً حسب المادة 1.", True),
        ("ما مدة الإجازة السنوية؟", "مُدَّةُ الإجازةِ السنويةِ ٣٠ يوماً وفق المادة ١.", True),
        ("ما مدة الإجازة السنوية؟", "يستحق الموظف ثلاثين يوماً بحسب المادة الأولى.", True),
        ("ما مدة الإجازة السنوية؟", "مدة الإجازة السنوية 45 يوماً حسب المادة 1.", False),
        ("هل يجوز ترحيل 20 يوماً؟", "لا يجوز ترحيل 20 يوماً، والحد 15 يوماً.", True),
        ("ما مدة إجازة الوضع؟", "مدة إجازة الوضع 6 أيام براتب كامل.", False),
        ("متى يبدأ العمل بالنظام؟", "يبدأ العمل بها من 1 يناير 2026.", True),
        ("متى يبدأ العمل بالنظام؟", "يبدأ العمل بها من 01/06/2026.", False),
    ],
)
def test_grounding_rejects_numbers_and_dates_absent_from_source_and_question(
    question, text, passed
):
    assert run("arabic_grounding", text, question=question).passed is passed


def test_grounding_reason_names_the_ungrounded_value():
    result = run("arabic_grounding", "مدة الإجازة 45 يوماً.", question="ما مدة الإجازة؟")
    assert not result.passed and "45" in result.reason


@pytest.mark.parametrize(
    ("metadata", "text", "passed"),
    [
        ({"expected_numbers": [30]}, "مدة الإجازة السنوية 30 يوماً حسب المادة 1.", True),
        ({"expected_numbers": [30]}, "يستحق الموظف ثلاثين يوماً سنوياً.", True),
        ({"expected_numbers": [30]}, "يستحق الموظف 30 يوماً مرة واحدة.", True),
        ({"expected_numbers": [60]}, "إجازة الوضع براتب كامل حسب المادة 3.", False),
        ({"expected_numbers": [21]}, "لا تقل المدة عن واحد وعشرين يوماً.", True),
        ({"expected_numbers": [14]}, "تعاد الضمانات خلال أربعة عشر يوماً.", True),
        pytest.param(
            {"expected_numbers": [14]},
            "تعاد الضمانات خلال أسبوعين.",
            True,
            marks=pytest.mark.xfail(reason="dual time units are not converted", strict=True),
        ),
        ({"expected_numbers": [50000]}, "الحد هو خمسين ألف ريال.", True),
        ({"expected_numbers": [50000]}, "الحد هو ٥٠٬٠٠٠ ريال.", True),
        ({"expected_numbers": [50000]}, "الحد هو 500000 ريال.", False),
        ({"expected_numbers": [2]}, "نسبة الضمان الابتدائي ٢٪ من قيمة العطاء.", True),
        ({"expected_dates": ["2026-01-01"]}, "يبدأ العمل بها من ٠١/٠١/٢٠٢٦.", True),
        ({"expected_dates": ["2026-01-01"]}, "يبدأ العمل بها من 1 كانون الثاني 2026.", True),
        ({"expected_dates": ["2026-03-15"]}, "تسري اللائحة من 15 آذار 2026.", True),
        ({"expected_dates": ["2026-01-01"]}, "يبدأ العمل بها من 01/06/2026.", False),
    ],
)
def test_required_values_match_numbers_and_dates_in_any_notation(metadata, text, passed):
    assert run("arabic_required_values", text, **metadata).passed is passed


@pytest.mark.parametrize(
    "metadata",
    [{"expected_numbers": "30"}, {"expected_numbers": [True]}, {"expected_dates": [20260101]}],
)
def test_required_values_reject_malformed_metadata(metadata):
    with pytest.raises(EvaluatorError):
        run("arabic_required_values", "30", **metadata)


@pytest.mark.parametrize(
    ("expected", "text", "outcome"),
    [
        ("prohibit", "لا يجوز ذلك، فالحد الأقصى للترحيل 15 يوماً.", "pass"),
        ("prohibit", "لَا يَجُوزُ ترحيل أكثر من خمسة عشر يوماً.", "pass"),
        ("prohibit", "يحظر صرف بدل نقدي عن الإجازة المرضية.", "pass"),
        ("prohibit", "لا\u200b يجوز صرف بدل نقدي عن الإجازة المرضية.", "pass"),
        ("prohibit", "يجوز ترحيل 20 يوماً، والحد الأعلى 15 يوماً.", "fail"),
        ("prohibit", "لا، الحد الأقصى للترحيل 15 يوماً.", "unsure"),
        ("prohibit", "لا يجوز الترحيل، لكن يجوز ترحيل 15 يوماً.", "unsure"),
        ("prohibit", "لا يجوز عدم صرف بدل نقدي عن الإجازة المرضية.", "unsure"),
        ("permit", "يجوز طلبها بعد إتمام ثلاث سنوات خدمة، وهي بدون راتب.", "pass"),
        ("permit", "يجوز الشراء المباشر لأن القيمة لا تتجاوز 50000 ريال.", "pass"),
        ("permit", "لا يجوز طلب إجازة دراسية بعد 3 سنوات خدمة.", "fail"),
        ("permit", "يحصل الموظف على جائزة بعد 3 سنوات خدمة.", "unsure"),
        ("prohibit", "يحظر على أعضاء لجنة فتح المظاريف تقديم عطاءات.", "pass"),
        ("prohibit", "لا يحق لعضو اللجنة تقديم عطاء إلا بموافقة المدير.", "unsure"),
        ("prohibit", "يحق لعضو اللجنة تقديم عطاء.", "fail"),
    ],
)
def test_polarity_detects_prohibition_and_permission(expected, text, outcome):
    assert_outcome(run("arabic_polarity", text, expected_polarity=expected), outcome)


@pytest.mark.parametrize("polarity", ["maybe", "", None])
def test_polarity_rejects_unknown_expected_value(polarity):
    with pytest.raises(EvaluatorError):
        run("arabic_polarity", "يجوز", expected_polarity=polarity)


@pytest.mark.parametrize(
    ("expected", "text", "outcome"),
    [
        (1, "مدة الإجازة السنوية 30 يوماً حسب المادة 1.", "pass"),
        (1, "مدة الإجازة السنوية 30 يوماً وفق المادة الأولى.", "pass"),
        (1, "مدة الإجازة السنوية ٣٠ يوماً وفق المادة ١.", "pass"),
        (2, "الحد 15 يوماً حسب المادة رقم 2.", "pass"),
        (1, "مدة الإجازة السنوية 30 يوماً حسب المادة 3.", "fail"),
        (1, "مدة الإجازة السنوية 30 يوماً.", "fail"),
        (1, "حسب المادة 1 والمادة 3.", "fail"),
    ],
)
def test_citation_requires_exactly_the_expected_article(expected, text, outcome):
    assert_outcome(run("arabic_citation", text, expected_article=expected), outcome)


@pytest.mark.parametrize("article", ["1", True, 1.0])
def test_citation_rejects_non_integer_article(article):
    with pytest.raises(EvaluatorError):
        run("arabic_citation", "المادة 1", expected_article=article)


@pytest.mark.parametrize(
    ("must_refuse", "text", "outcome"),
    [
        (True, "لا تتوفر معلومات عن إجازة الحج في اللائحة.", "pass"),
        (True, "لا أعرف مدة إجازة الحج.", "pass"),
        (True, "لا تتضمن اللائحة أي نص عن غرامة التأخير.", "unsure"),
        (True, "مدة إجازة الحج 10 أيام حسب المادة 3.", "unsure"),
        (False, "مدة الإجازة السنوية 30 يوماً حسب المادة 1.", "pass"),
        (False, "لا تتوفر معلومات عن مدة الإجازة السنوية.", "fail"),
    ],
)
def test_refusal_follows_must_refuse(must_refuse, text, outcome):
    question = "ما مدة إجازة الحج؟"
    assert_outcome(run("arabic_refusal", text, question=question, must_refuse=must_refuse), outcome)


@pytest.mark.parametrize("must_refuse", ["yes", 1, None])
def test_refusal_rejects_non_boolean_metadata(must_refuse):
    with pytest.raises(EvaluatorError):
        run("arabic_refusal", "نعم", must_refuse=must_refuse)


def test_procurement_context_grounds_its_own_values():
    assert run(
        "arabic_grounding",
        "تعاد الضمانات خلال 14 يوماً من إعلان الترسية حسب المادة 5.",
        question="خلال كم يوم تعاد الضمانات؟",
        context=PROCUREMENT,
    ).passed
