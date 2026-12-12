from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic.config import ConfigDict


class RunStatus(str, Enum):
    """Enumeration of run statuses."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class Case(BaseModel):
    """A test case for evaluation."""

    model_config = ConfigDict(extra="forbid")

    id: str
    input: str
    expected: str | None = None
    context: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvaluatorSpec(BaseModel):
    """Specification for an evaluator."""

    model_config = ConfigDict(extra="forbid")

    type: str
    name: str | None = None
    threshold: float | None = None
    config: dict[str, Any] = Field(default_factory=dict)

    @field_validator("threshold", mode="after")
    @classmethod
    def validate_threshold(cls, v: float | None) -> float | None:
        if v is not None and (v < 0 or v > 1):
            raise ValueError("Threshold must be between 0 and 1")
        return v


class Suite(BaseModel):
    """A test suite containing cases and evaluators."""

    model_config = ConfigDict(extra="forbid")

    name: str
    description: str | None = None
    cases: list[Case]
    evaluators: list[EvaluatorSpec]
    target: str | None = None
    include_context: bool = False
    context_instruction: str = "Answer the question using only the context passages below."
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("cases", mode="after")
    @classmethod
    def validate_cases(cls, v: list[Case]) -> list[Case]:
        if len(v) == 0:
            raise ValueError("Suite must have at least one case")

        # Check for unique case IDs
        case_ids = [case.id for case in v]
        if len(case_ids) != len(set(case_ids)):
            raise ValueError("Case IDs must be unique")
        return v

    @field_validator("evaluators", mode="after")
    @classmethod
    def validate_evaluators(cls, v: list[EvaluatorSpec]) -> list[EvaluatorSpec]:
        if len(v) == 0:
            raise ValueError("Suite must have at least one evaluator")
        return v


class TargetOutput(BaseModel):
    """Output from a target system."""

    model_config = ConfigDict(extra="forbid")

    text: str
    latency_ms: float | None = None
    raw: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


class EvalResult(BaseModel):
    """Result of a single evaluation."""

    model_config = ConfigDict(extra="forbid")

    evaluator: str
    score: float
    passed: bool
    reason: str = ""
    details: dict[str, Any] = Field(default_factory=dict)

    @field_validator("score")
    @classmethod
    def validate_score(cls, v: float) -> float:
        if v < 0 or v > 1:
            raise ValueError("Score must be between 0 and 1")
        return v


class CaseResult(BaseModel):
    """Result for a single case."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    output: TargetOutput
    results: list[EvalResult]
    passed: bool = True

    @model_validator(mode="after")
    def validate_passed(self) -> "CaseResult":
        # If output has an error, the case result should be failed
        if self.output.error is not None:
            self.passed = False
        else:
            # If any evaluator fails, the case result should be failed
            for result in self.results:
                if not result.passed:
                    self.passed = False
                    break
        return self


class Run(BaseModel):
    """A run of a suite."""

    model_config = ConfigDict(extra="forbid")

    id: str
    suite_name: str
    target: str
    status: RunStatus = RunStatus.PENDING
    started_at: datetime | None = None
    finished_at: datetime | None = None
    case_results: list[CaseResult] = Field(default_factory=list)

    def pass_rate(self) -> float:
        """Calculate the pass rate of all case results."""
        if not self.case_results:
            return 0.0
        passed_count = sum(1 for result in self.case_results if result.passed)
        return passed_count / len(self.case_results)

    def mean_score(self, evaluator: str | None = None) -> float:
        """Calculate the mean score across all evaluators."""
        if not self.case_results:
            return 0.0
        total_score = 0.0
        evaluator_count = 0
        for case_result in self.case_results:
            for eval_result in case_result.results:
                # If evaluator is specified, only count results from that evaluator
                if evaluator is None or eval_result.evaluator == evaluator:
                    total_score += eval_result.score
                    evaluator_count += 1
        return total_score / evaluator_count if evaluator_count > 0 else 0.0

    def unsure_count(self) -> int:
        """Count case results with at least one eval result having details.get('status') == 'unsure'."""
        count = 0
        for case_result in self.case_results:
            for eval_result in case_result.results:
                if eval_result.details.get("status") == "unsure":
                    count += 1
                    break
        return count
