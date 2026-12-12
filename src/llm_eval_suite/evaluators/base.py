from dataclasses import dataclass, field
from typing import Any, Protocol

from llm_eval_suite.core.models import Case, EvalResult, TargetOutput


@dataclass
class EvalContext:
    providers: dict[str, Any] = field(default_factory=dict)  # judge/embedding providers by role
    config: dict[str, Any] = field(default_factory=dict)


class Evaluator(Protocol):
    name: str

    def evaluate(self, case: Case, output: TargetOutput, ctx: EvalContext) -> EvalResult: ...
