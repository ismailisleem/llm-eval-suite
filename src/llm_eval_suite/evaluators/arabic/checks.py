"""The five checks: each compares one answer with its case, without any model call."""

import re

from llm_eval_suite.core.errors import EvaluatorError
from llm_eval_suite.core.models import Case, EvalResult, TargetOutput
from llm_eval_suite.evaluators.arabic.extract import (
    extract_articles,
    extract_dates,
    extract_numbers,
)
from llm_eval_suite.evaluators.arabic.normalize import normalize, strip_list_markers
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

# A ban or permission term, possibly with the article or a "ب" before it.
_TERM = r"(?:ب?(?:ال)?(?:ممنوع|محظور|مانع|مسموح|جائز)[اه]?|(?:يمنع|يحظر|يجوز|يحق|يسمح|يمكن)(?:ه|ها|هم|ك)?)"
_GAP = r"(?:\s+[^\s،,.;:؛!؟?()]+){0,2}?"
# Negated bans and permissions: "ليس ممنوعاً", "لا يوجد ما يمنع", "ليس من الجائز", "غير ممنوع".
# These never count as a ban or a permission, so they are reported as negated (unsure).
NEGATED = re.compile(
    rf"(?<!\w)(?:ليس|ليست|ليسوا|لم يعد|لم تعد|لا يوجد|لا شيء|ما من|لن){_GAP}\s+{_TERM}(?!\w)"
    rf"|(?<!\w)غير\s+ب?(?:ال)?(?:ممنوع|محظور)[اه]?(?!\w)"
    r"|(?<!\w)لا مانع(?!\w)"
)
EXCEPTION = re.compile(r"(?<!\w)(?:الا|عدم)(?!\w)")
# A negator or question word before a ban or permission term means the term is negated or questioned.
# "خطأ" appears in normalized form ("خطا").
NEGATOR = re.compile(r"(?<!\w)[وفبلك]?(?:لا|لم|لن|ما|ليس|ليست|ليسوا|غير|خطا|كلا|هل)(?!\w)")
# These words anywhere in the answer make a polarity reading unsafe.
FORBIDDEN = re.compile(r"[؟?]|(?<!\w)[وفبلك]?(?:بل|كلا|يصح|صحيح)(?!\w)")
# A leading reply word such as "لا،" or "نعم،" answers a question and is not a negation.
REPLY = re.compile(r"^(نعم|لا)\s*،\s*")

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
# Framing words a clean refusal may use besides the words of the question.
FRAMING_WORDS = frozenset(
    normalize(word)
    for word in (
        "عن",
        "في",
        "حول",
        "بشأن",
        "ذلك",
        "أي",
        "بخصوص",
        "وجود",
        "هذا",
        "الأمر",
        "النص",
        "النصوص",
        "المستند",
        "الوثيقة",
        "اللائحة",
        "المرفقة",
        "المواد",
        "بحسب",
        "حسب",
        "وفق",
        "عذرا",
    )
)
# Question words that carry no content of their own and are not copied into an allowed set.
QUESTION_STOPWORDS = frozenset(
    normalize(word) for word in ("هل", "ما", "كم", "من", "متى", "أين", "ماذا", "لماذا")
)
PUNCTUATION = "،,;؛:()؟?!."
SENTENCE_END = re.compile(r"[.!؟?\n]")


def classify_polarity(answer: str) -> str:
    """Return permit, prohibit, mixed, negated, or unknown from the phrases in `answer`.

    A ban or permission counts only when nothing before it negates or questions it. Any other
    negation of the phrase, a condition, or a contrast makes the reading unknown or mixed.
    """
    if FORBIDDEN.search(answer):
        return "unknown"

    reply = REPLY.match(answer)
    body = answer[reply.end() :] if reply else answer

    if NEGATED.search(body):
        return "negated"
    if LIFTED_BAN.search(body):
        return "mixed"

    prohibition = PROHIBIT.search(body)
    permits = PERMIT.search(PROHIBIT.sub(" ", body))

    if prohibition and (permits or EXCEPTION.search(body, prohibition.end())):
        return "mixed"

    starts = [match.start() for pattern in (PROHIBIT, PERMIT) for match in pattern.finditer(body)]
    if starts and NEGATOR.search(body[: min(starts)]):
        return "unknown"

    if prohibition:
        found = "prohibit"
    elif permits:
        found = "permit"
    else:
        return "unknown"
    if reply and reply[1] == "لا" and found == "permit":
        return "mixed"
    return found


def is_refusal(answer: str) -> bool:
    return any(phrase in answer for phrase in REFUSAL)


def _tokens(text: str) -> list[str]:
    return [word for word in (raw.strip(PUNCTUATION) for raw in text.split()) if word]


def _strip_prefix(word: str, prefix: str) -> str:
    rest = word[len(prefix) :]
    return rest if word.startswith(prefix) and len(rest) >= 2 else word


def _core(word: str) -> str:
    """Remove the و, ل, لل and ال prefixes, keeping at least two letters."""
    word = _strip_prefix(word, "و")
    for prefix in ("لل", "ال", "ل"):
        stripped = _strip_prefix(word, prefix)
        if stripped != word:
            return stripped
    return word


def _allowed_words(question: str) -> set[str]:
    content = {word for word in _tokens(normalize(question)) if word not in QUESTION_STOPWORDS}
    return content | {_core(word) for word in content} | FRAMING_WORDS


def _is_allowed(word: str, allowed: set[str]) -> bool:
    return word in allowed or _core(word) in allowed


def _is_clean_refusal(answer: str, question: str) -> bool:
    """True when the answer is one refusal and every other word is a word of the question
    or a framing word. Any number, article, or other word makes it not clean."""
    sentences = [s for s in SENTENCE_END.split(answer) if s.strip()]
    if len(sentences) != 1:
        return False
    clause = sentences[0]
    if extract_numbers(clause) or extract_articles(clause):
        return False
    allowed = _allowed_words(question)
    for phrase in REFUSAL:
        match = re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", clause)
        if match is None:
            continue
        rest = clause[: match.start()] + " " + clause[match.end() :]
        return all(_is_allowed(word, allowed) for word in _tokens(rest))
    return False


class ArabicGrounding:
    name = "arabic_grounding"

    def applies(self, case: Case) -> bool:
        return bool(case.context)

    def evaluate(self, case: Case, output: TargetOutput, ctx: EvalContext) -> EvalResult:
        question = normalize(case.input)
        source = "\n".join(strip_list_markers(part) for part in case.context)
        source_numbers = extract_numbers(normalize(source))
        source_dates = extract_dates(normalize(source))
        question_numbers = extract_numbers(question)
        question_dates = extract_dates(question)

        answer = normalize(strip_list_markers(output.text))
        answer_numbers = extract_numbers(answer)
        answer_dates = extract_dates(answer)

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
        answer = normalize(strip_list_markers(output.text))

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
        if found_polarity in {"mixed", "negated", "unknown"}:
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
        if must_refuse and not _is_clean_refusal(answer, case.input):
            return _unsure(self.name, "refusal with extra claims")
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
