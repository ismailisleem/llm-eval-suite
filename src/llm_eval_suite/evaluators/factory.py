from llm_eval_suite.core.errors import EvaluatorError
from llm_eval_suite.core.models import EvaluatorSpec
from llm_eval_suite.core.registry import registry
from llm_eval_suite.evaluators.base import Evaluator
from llm_eval_suite.runner import EvaluatorBinding


def create_evaluator(spec: EvaluatorSpec) -> Evaluator:
    """Instantiate the evaluator registered under ``spec.type`` with ``spec.config``."""
    cls = registry.get("evaluators", spec.type)
    try:
        evaluator: Evaluator = cls(**spec.config)
    except TypeError as exc:
        raise EvaluatorError(f"{spec.type}: invalid config: {exc}") from exc
    return evaluator


def bind_evaluators(specs: list[EvaluatorSpec]) -> list[EvaluatorBinding]:
    """Create all evaluators of a suite, ready to pass to ``run_suite``."""
    return [EvaluatorBinding(spec, create_evaluator(spec)) for spec in specs]
