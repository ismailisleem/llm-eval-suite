import math

from llm_eval_suite.core.errors import EvaluatorError
from llm_eval_suite.core.models import Case, EvalResult, TargetOutput
from llm_eval_suite.evaluators.base import EvalContext
from llm_eval_suite.evaluators.judge_utils import get_provider


def cosine(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        raise EvaluatorError(f"embedding size mismatch: {len(a)} vs {len(b)}")
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    if norm == 0.0:
        return 0.0
    return sum(x * y for x, y in zip(a, b, strict=True)) / norm


class EmbeddingSimilarity:
    """Cosine similarity between the output and the expected text (or a configured reference)."""

    name = "embedding_similarity"

    def __init__(
        self, threshold: float = 0.8, provider: str = "embedding", reference: str | None = None
    ) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise EvaluatorError("embedding_similarity: threshold must be between 0 and 1")
        self.threshold = threshold
        self.role = provider
        self.reference = reference

    def evaluate(self, case: Case, output: TargetOutput, ctx: EvalContext) -> EvalResult:
        reference = self.reference if self.reference is not None else case.expected
        if not reference:
            raise EvaluatorError(
                "embedding_similarity: no reference (set 'reference' or give the case an expected text)"
            )
        provider = get_provider(ctx, self.role, self.name)
        try:
            vectors = provider.embed([output.text, reference])
        except Exception as exc:  # noqa: BLE001 - provider failures become a failed result
            return EvalResult(
                evaluator=self.name,
                score=0.0,
                passed=False,
                reason=f"Embedding failed: {type(exc).__name__}: {exc}",
            )
        similarity = cosine(vectors[0], vectors[1])
        score = min(1.0, max(0.0, similarity))
        return EvalResult(
            evaluator=self.name,
            score=score,
            passed=score >= self.threshold,
            reason=f"cosine similarity {similarity:.3f} (threshold {self.threshold})",
            details={"cosine": similarity},
        )
