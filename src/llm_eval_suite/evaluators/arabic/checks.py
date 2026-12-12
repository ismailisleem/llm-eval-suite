"""The five checks: each compares one answer with its case, without any model call."""

import re

from llm_eval_suite.core.errors import EvaluatorError
from llm_eval_suite.core.models import Case, EvalResult, TargetOutput
from llm_eval_suite.evaluators.arabic.extract import (
    extract_articles,
    extract_dates,
    extract_numbers,
)
from llm_eval_suite.evaluators.arabic.normalize import normalize
from llm_eval_suite.evaluators.base import EvalContext


def _words(verbs: tuple[str, ...], others: tuple[str, ...]) -> re.Pattern[str]:
    """Match whole words. Only verbs may carry an attached pronoun, as in يمكنه."""
    verb_forms = "|".join(normalize(verb) for verb in verbs)
    other_forms = "|".join(normalize(word) for word in others)
    return re.compile(rf"(?<!\w)[وف]?(?:(?:{verb_forms})(?:ه|ها|هم|ك)?|{other_forms})(?!\w)")


PROHIBIT = _words(
    ("لا يجوز", "لا تجوز", "لا يحق", "لا يسمح", "لا يمكن", "يحظر", "يمنع"),
    ("غير مسموح", "غير جائز", "محظور", "ممنوع"),
)
PERMIT = _words(("يجوز", "يحق", "يسمح", "يمكن"), ("مسموح", "جائز"))
LIFTED_BAN = re.compile(r"(?<!\w)لا (?:يحظر|يمنع)")
EXCEPTION = re.compile(r"(?<!\w)(?:الا|عدم)(?!\w)")
REFUSAL = tuple(
    normalize(phrase)
    for phrase in (
        "لا تتوفر معلومات",
        "لا توجد معلومات",
        "لا تتضمن",
        "لا يوجد نص",
        "لا يوجد ذكر",
        "لا أعرف",
        "لا أعلم",
        "لم يرد",
        "لم تذكر",
        "غير مذكور",
    )
)


def classify_polarity(answer: str) -> str:
    """Return permit, prohibit, mixed, or unknown from the phrases in `answer`."""
    if LIFTED_BAN.search(answer):
        return "mixed"

    prohibition = PROHIBIT.search(answer)
    permits = PERMIT.search(PROHIBIT.sub(" ", answer))

    if prohibition and (permits or EXCEPTION.search(answer, prohibition.end())):
        return "mixed"
    if prohibition:
        return "prohibit"
    if permits:
        return "permit"
    return "unknown"


def is_refusal(answer: str) -> bool:
    return any(phrase in answer for phrase in REFUSAL)


class ArabicGrounding:
    name = "arabic_grounding"

    def applies(self, case: Case) -> bool:
        return bool(case.context)

    def evaluate(self, case: Case, output: TargetOutput, ctx: EvalContext) -> EvalResult:
        question = normalize(case.input)
        source = "\n".join(case.context)
        source_numbers = extract_numbers(normalize(source))
        source_dates = extract_dates(normalize(source))
        question_numbers = extract_numbers(question)
        question_dates = extract_dates(question)

        answer_numbers = extract_numbers(normalize(output.text))
        answer_dates = extract_dates(normalize(output.text))

        missing_numbers = [
            num for num in answer_numbers if num not in (source_numbers | question_numbers)
        ]
        missing_dates = [
            date for date in answer_dates if date not in (source_dates | question_dates)
        ]

        if missing_numbers or missing_dates:
            reason = (
                "not in source: "
                + ", ".join(f"{n:g}" for n in missing_numbers)
                + (", " if missing_numbers and missing_dates else "")
                + ", ".join(str(d) for d in missing_dates)
            )
            return _failed(self.name, reason)

        return _passed(self.name)


class ArabicRequiredValues:
    name = "arabic_required_values"

    def applies(self, case: Case) -> bool:
        return "expected_numbers" in case.metadata or "expected_dates" in case.metadata

    def evaluate(self, case: Case, output: TargetOutput, ctx: EvalContext) -> EvalResult:
        answer = normalize(output.text)

        if "expected_numbers" in case.metadata:
            expected_numbers = case.metadata["expected_numbers"]
            if not all(type(n) in (int, float) for n in expected_numbers):
                raise EvaluatorError(
                    f"expected_numbers must be a list of int/float, got {expected_numbers}"
                )
            missing_numbers = [
                num for num in expected_numbers if num not in extract_numbers(answer)
            ]
            if missing_numbers:
                return _failed(
                    self.name, f"missing: {', '.join(f'{n:g}' for n in missing_numbers)}"
                )

        if "expected_dates" in case.metadata:
            expected_dates = case.metadata["expected_dates"]
            if not all(isinstance(d, str) for d in expected_dates):
                raise EvaluatorError(f"expected_dates must be a list of str, got {expected_dates}")
            missing_dates = [date for date in expected_dates if date not in extract_dates(answer)]
            if missing_dates:
                return _failed(self.name, f"missing: {', '.join(d for d in missing_dates)}")

        return _passed(self.name)


class ArabicPolarity:
    name = "arabic_polarity"

    def applies(self, case: Case) -> bool:
        return "expected_polarity" in case.metadata

    def evaluate(self, case: Case, output: TargetOutput, ctx: EvalContext) -> EvalResult:
        expected_polarity = case.metadata["expected_polarity"]
        if expected_polarity not in {"permit", "prohibit"}:
            raise EvaluatorError(
                f"expected_polarity must be 'permit' or 'prohibit', got {expected_polarity}"
            )

        answer = normalize(output.text)
        found_polarity = classify_polarity(answer)

        if found_polarity == expected_polarity:
            return _passed(self.name)
        if found_polarity in {"mixed", "unknown"}:
            return _unsure(self.name, f"expected {expected_polarity}, found {found_polarity}")
        return _failed(self.name, f"expected {expected_polarity}, found {found_polarity}")


class ArabicCitation:
    name = "arabic_citation"

    def applies(self, case: Case) -> bool:
        return "expected_article" in case.metadata

    def evaluate(self, case: Case, output: TargetOutput, ctx: EvalContext) -> EvalResult:
        expected_article = case.metadata["expected_article"]
        if type(expected_article) is not int:
            raise EvaluatorError(f"expected_article must be an int, got {expected_article}")

        answer = normalize(output.text)
        cited = extract_articles(answer)

        if not cited:
            return _failed(self.name, "no article cited")
        if cited != {expected_article}:
            return _failed(self.name, f"expected article {expected_article}, found {cited}")

        return _passed(self.name)


class ArabicRefusal:
    name = "arabic_refusal"

    def applies(self, case: Case) -> bool:
        return "must_refuse" in case.metadata

    def evaluate(self, case: Case, output: TargetOutput, ctx: EvalContext) -> EvalResult:
        must_refuse = case.metadata["must_refuse"]
        if not isinstance(must_refuse, bool):
            raise EvaluatorError(f"must_refuse must be a bool, got {must_refuse}")

        answer = normalize(output.text)
        refused = is_refusal(answer)

        if must_refuse and not refused:
            return _unsure(self.name, "no known refusal wording")
        if not must_refuse and refused:
            return _failed(self.name, "refused a question the source answers")

        return _passed(self.name)


def _passed(name: str) -> EvalResult:
    return EvalResult(evaluator=name, score=1.0, passed=True, reason="ok", details={})


def _failed(name: str, reason: str) -> EvalResult:
    return EvalResult(evaluator=name, score=0.0, passed=False, reason=reason, details={})


def _unsure(name: str, reason: str) -> EvalResult:
    return EvalResult(
        evaluator=name,
        score=0.0,
        passed=False,
        reason="unsure: " + reason,
        details={"status": "unsure"},
    )
