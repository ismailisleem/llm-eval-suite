from typing import Any

from llm_eval_suite.core.errors import EvaluatorError
from llm_eval_suite.core.models import Case, EvalResult, TargetOutput
from llm_eval_suite.evaluators.base import EvalContext
from llm_eval_suite.evaluators.judge_utils import REPLY_FORMAT, ask_judge, get_provider

_SYSTEM = "You are a strict, fair evaluator of AI assistant answers."


class LlmJudge:
    """Scores an answer against a user-defined rubric with a judge model."""

    name = "llm_judge"

    def __init__(
        self,
        rubric: str,
        threshold: float = 0.7,
        provider: str = "judge",
        retries: int = 1,
        include_expected: bool = True,
    ) -> None:
        if not rubric or not rubric.strip():
            raise EvaluatorError("llm_judge: 'rubric' is required")
        if not 0.0 <= threshold <= 1.0:
            raise EvaluatorError("llm_judge: threshold must be between 0 and 1")
        if retries < 0:
            raise EvaluatorError("llm_judge: retries must not be negative")
        self.rubric = rubric.strip()
        self.threshold = threshold
        self.role = provider
        self.retries = retries
        self.include_expected = include_expected

    def build_prompt(self, case: Case, output: TargetOutput) -> str:
        parts = [f"Rubric:\n{self.rubric}", f"Question:\n{case.input}"]
        if self.include_expected and case.expected:
            parts.append(f"Reference answer:\n{case.expected}")
        if case.context:
            parts.append("Context:\n" + "\n".join(case.context))
        parts.append(f"Answer to evaluate:\n{output.text}")
        parts.append(
            f"Score the answer from 0 (fails the rubric) to 10 (fully meets it). {REPLY_FORMAT}"
        )
        return "\n\n".join(parts)

    def evaluate(self, case: Case, output: TargetOutput, ctx: EvalContext) -> EvalResult:
        provider = get_provider(ctx, self.role, self.name)
        details: dict[str, Any] = {"rubric": self.rubric}
        try:
            score, reason = ask_judge(
                provider,
                self.build_prompt(case, output),
                system=_SYSTEM,
                retries=self.retries,
                details=details,
            )
        except EvaluatorError as exc:
            return EvalResult(
                evaluator=self.name,
                score=0.0,
                passed=False,
                reason=f"Judge failed: {exc}",
                details=details,
            )
        return EvalResult(
            evaluator=self.name,
            score=score,
            passed=score >= self.threshold,
            reason=reason or "no reason given",
            details=details,
        )
