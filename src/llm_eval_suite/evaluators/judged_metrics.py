"""RAG and hallucination metrics scored by a judge model.

Each metric is a small subclass of ``JudgedMetric`` that says what it needs from the case
and how to phrase the question; scoring, retries and error handling are shared.
"""

from typing import Any, ClassVar

from llm_eval_suite.core.errors import EvaluatorError
from llm_eval_suite.core.models import Case, EvalResult, TargetOutput
from llm_eval_suite.evaluators.base import EvalContext
from llm_eval_suite.evaluators.judge_utils import REPLY_FORMAT, ask_judge, get_provider

_SYSTEM = (
    "You are a careful fact-checker evaluating an AI assistant. Judge only from the text given."
)


class JudgedMetric:
    """Base class: build a prompt from the case, ask the judge, apply the threshold."""

    name: ClassVar[str] = "judged_metric"
    needs_context: ClassVar[bool] = False
    needs_expected: ClassVar[bool] = False
    question: ClassVar[str] = ""
    shows_expected: ClassVar[bool] = True
    shows_answer: ClassVar[bool] = True
    system_prompt: ClassVar[str] = _SYSTEM

    def __init__(self, threshold: float = 0.8, provider: str = "judge", retries: int = 1) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise EvaluatorError(f"{self.name}: threshold must be between 0 and 1")
        if retries < 0:
            raise EvaluatorError(f"{self.name}: retries must not be negative")
        self.threshold = threshold
        self.role = provider
        self.retries = retries

    def check_case(self, case: Case) -> None:
        if self.needs_context and not case.context:
            raise EvaluatorError(f"{self.name}: the case has no context")
        if self.needs_expected and not case.expected:
            raise EvaluatorError(f"{self.name}: the case has no expected answer")

    def build_prompt(self, case: Case, output: TargetOutput) -> str:
        parts = [f"Question asked to the assistant:\n{case.input}"]
        if case.context:
            parts.append("Retrieved context:\n" + "\n---\n".join(case.context))
        if self.shows_expected and case.expected:
            parts.append(f"Reference answer:\n{case.expected}")
        if self.shows_answer:
            parts.append(f"Assistant answer:\n{output.text}")
        parts.append(f"{self.question}\n{REPLY_FORMAT}")
        return "\n\n".join(parts)

    def evaluate(self, case: Case, output: TargetOutput, ctx: EvalContext) -> EvalResult:
        self.check_case(case)
        provider = get_provider(ctx, self.role, self.name)
        details: dict[str, Any] = {}
        try:
            score, reason = ask_judge(
                provider,
                self.build_prompt(case, output),
                system=self.system_prompt,
                retries=self.retries,
                details=details,
            )
        except EvaluatorError as exc:
            return EvalResult(
                evaluator=self.name, score=0.0, passed=False, reason=f"Judge failed: {exc}"
            )
        return EvalResult(
            evaluator=self.name,
            score=score,
            passed=score >= self.threshold,
            reason=reason or "no reason given",
            details=details,
        )


class Faithfulness(JudgedMetric):
    name = "faithfulness"
    needs_context = True
    question = (
        "Score 0-10 how faithful the assistant answer is to the retrieved context: "
        "10 means every claim is supported by the context, 0 means most claims are unsupported."
    )


class AnswerRelevance(JudgedMetric):
    name = "answer_relevance"
    question = (
        "Score 0-10 how directly and completely the assistant answer addresses the question: "
        "10 fully answers it, 0 is off-topic or evasive."
    )


class ContextRelevance(JudgedMetric):
    name = "context_relevance"
    needs_context = True
    question = (
        "Score 0-10 how relevant the retrieved context is to the question: "
        "10 means it is all useful for answering, 0 means it is unrelated."
    )
    shows_answer = False
    shows_expected = False


class ContextRecall(JudgedMetric):
    name = "context_recall"
    needs_context = True
    needs_expected = True
    question = (
        "Score 0-10 how much of the information in the reference answer can be found in the "
        "retrieved context: 10 means all of it, 0 means none of it."
    )
    shows_answer = False


class Groundedness(JudgedMetric):
    name = "groundedness"
    question = (
        "Split the assistant answer into factual claims. Score 0-10 the share of claims that are "
        "supported by the retrieved context or the reference answer: 10 all supported, "
        "0 none supported (hallucinated)."
    )

    def check_case(self, case: Case) -> None:
        if not case.context and not case.expected:
            raise EvaluatorError("groundedness: the case needs context or an expected answer")


class Consistency(JudgedMetric):
    name = "consistency"
    question = (
        "Score 0-10 how consistent the assistant answer is with the retrieved context and the "
        "reference answer: 10 means no contradiction at all, 0 means it directly contradicts them."
    )

    def check_case(self, case: Case) -> None:
        if not case.context and not case.expected:
            raise EvaluatorError("consistency: the case needs context or an expected answer")
