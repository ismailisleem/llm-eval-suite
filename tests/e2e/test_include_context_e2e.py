"""End-to-end checks for include_context (R-RUN-10), through the services layer and the CLI.

# REQ: R-RUN-10
"""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

from llm_eval_suite.cli.main import app
from llm_eval_suite.core.config import config_from_dict
from llm_eval_suite.core.models import Case, EvalResult, RunStatus, TargetOutput
from llm_eval_suite.core.registry import registry
from llm_eval_suite.core.suite_loader import load_suite
from llm_eval_suite.evaluators.base import EvalContext
from llm_eval_suite.services.app import Services, execute_suite, open_services

QUESTION = "How many days do I have to return a product?"
CAPITAL_QUESTION = "What is the capital of France?"
CONTEXT = [
    "Customers may return any product within 30 days of delivery for a full refund.",
    "Refunds go back to the original payment method within 5 business days.",
    "استرداد المبلغ يتم خلال خمسة أيام عمل.",
]

# Filled by the python_callable target and by the recording evaluator during each test.
PROMPTS: list[str] = []
SEEN_BY_EVALUATOR: list[tuple[str, str, tuple[str, ...]]] = []


def record_target(prompt: str, **params: Any) -> str:
    """Fake target: records the prompt it receives and answers with a fixed text."""
    PROMPTS.append(prompt)
    return "Customers can return products within 30 days."


class RecordingEvaluator:
    """Evaluator that records the case it receives and always passes."""

    name = "record_case"

    def __init__(self, **kwargs: Any) -> None:
        pass

    def evaluate(self, case: Case, output: TargetOutput, ctx: EvalContext) -> EvalResult:
        SEEN_BY_EVALUATOR.append((case.id, case.input, tuple(case.context)))
        return EvalResult(evaluator=self.name, score=1.0, passed=True, reason="recorded")


@pytest.fixture(autouse=True)
def _recorders() -> Iterator[None]:
    PROMPTS.clear()
    SEEN_BY_EVALUATOR.clear()
    registry.register("evaluators", RecordingEvaluator.name, RecordingEvaluator)
    yield


def _target_config(storage_path: Path) -> dict[str, Any]:
    return {
        "providers": {"rec": {"type": "python_callable", "target": f"{__name__}:record_target"}},
        "models": {"target": {"provider": "rec", "model": "recorder"}},
        "defaults": {"target": "target"},
        "storage": {"type": "sqlite", "path": str(storage_path)},
        "runner": {"concurrency": 1, "timeout_s": 10, "retries": 0},
    }


def _services(tmp_path: Path) -> Services:
    return open_services(config_from_dict(_target_config(tmp_path / "store" / "results.db")))


def _cases() -> list[dict[str, Any]]:
    return [
        {"id": "with-context", "input": QUESTION, "context": list(CONTEXT), "expected": "30 days"},
        {"id": "no-context", "input": CAPITAL_QUESTION, "expected": "Paris"},
    ]


def _write_suite(tmp_path: Path, include_context: bool | None) -> Path:
    data: dict[str, Any] = {
        "name": "rag-e2e",
        "cases": _cases(),
        "evaluators": [{"type": RecordingEvaluator.name}],
    }
    if include_context is not None:
        data["include_context"] = include_context
    path = tmp_path / "suite.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return path


def _write_config(tmp_path: Path) -> Path:
    path = tmp_path / "llm-eval.yaml"
    path.write_text(
        yaml.safe_dump(_target_config(tmp_path / "store" / "results.db"), allow_unicode=True),
        encoding="utf-8",
    )
    return path


def _prompt_with(question: str) -> str:
    matches = [prompt for prompt in PROMPTS if question in prompt]
    assert len(matches) == 1, f"expected one prompt containing {question!r}, got {PROMPTS!r}"
    return matches[0]


# REQ: R-RUN-10
def test_flagged_suite_sends_every_passage_then_question(tmp_path: Path) -> None:
    services = _services(tmp_path)
    suite = load_suite(_write_suite(tmp_path, include_context=True))

    run = execute_suite(services, suite)

    assert run.status == RunStatus.COMPLETED
    prompt = _prompt_with(QUESTION)
    positions = [prompt.find(passage) for passage in CONTEXT]
    assert all(pos >= 0 for pos in positions), f"a passage is missing from {prompt!r}"
    assert positions == sorted(positions), "passages must keep their order"
    assert prompt.find(QUESTION) > positions[-1], "the question must come after every passage"
    assert "context" in prompt.lower(), "the prompt must instruct the target to use the context"


# REQ: R-RUN-10
def test_case_without_context_is_sent_unchanged_in_flagged_suite(tmp_path: Path) -> None:
    services = _services(tmp_path)
    suite = load_suite(_write_suite(tmp_path, include_context=True))

    execute_suite(services, suite)

    assert CAPITAL_QUESTION in PROMPTS, f"prompts were {PROMPTS!r}"


# REQ: R-RUN-10
def test_suite_without_flag_sends_input_unchanged(tmp_path: Path) -> None:
    services = _services(tmp_path)
    suite = load_suite(_write_suite(tmp_path, include_context=None))
    assert suite.include_context is False

    execute_suite(services, suite)

    assert sorted(PROMPTS) == sorted([QUESTION, CAPITAL_QUESTION])


# REQ: R-RUN-10
def test_suite_with_flag_false_sends_input_unchanged(tmp_path: Path) -> None:
    services = _services(tmp_path)
    suite = load_suite(_write_suite(tmp_path, include_context=False))

    execute_suite(services, suite)

    assert sorted(PROMPTS) == sorted([QUESTION, CAPITAL_QUESTION])


# REQ: R-RUN-10
def test_evaluators_receive_the_original_case(tmp_path: Path) -> None:
    services = _services(tmp_path)
    suite = load_suite(_write_suite(tmp_path, include_context=True))

    execute_suite(services, suite)

    assert ("with-context", QUESTION, tuple(CONTEXT)) in SEEN_BY_EVALUATOR
    assert ("no-context", CAPITAL_QUESTION, ()) in SEEN_BY_EVALUATOR


# REQ: R-RUN-10
def test_cli_run_with_flag_sends_context_to_target(tmp_path: Path) -> None:
    suite_file = _write_suite(tmp_path, include_context=True)
    config_file = _write_config(tmp_path)

    result = CliRunner().invoke(
        app, ["run", str(suite_file), "--config", str(config_file), "--json"]
    )

    assert result.exit_code == 0, result.output
    assert '"status": "completed"' in result.stdout
    prompt = _prompt_with(QUESTION)
    for passage in CONTEXT:
        assert passage in prompt
    assert CAPITAL_QUESTION in PROMPTS


# REQ: R-RUN-10
def test_cli_run_without_flag_sends_input_unchanged(tmp_path: Path) -> None:
    suite_file = _write_suite(tmp_path, include_context=None)
    config_file = _write_config(tmp_path)

    result = CliRunner().invoke(
        app, ["run", str(suite_file), "--config", str(config_file), "--json"]
    )

    assert result.exit_code == 0, result.output
    assert sorted(PROMPTS) == sorted([QUESTION, CAPITAL_QUESTION])


# REQ: R-RUN-10
def test_init_rag_qa_pack_enables_context_end_to_end(tmp_path: Path) -> None:
    project = tmp_path / "project"
    init = CliRunner().invoke(app, ["init", str(project), "--pack", "rag_qa"])
    assert init.exit_code == 0, init.output
    pack_file = project / "rag_qa-suite.yaml"
    assert pack_file.exists()

    # Only the evaluators are replaced: the pack's judge-based evaluators need a judge model.
    suite = load_suite(pack_file, overrides={"evaluators": [{"type": RecordingEvaluator.name}]})
    assert suite.include_context is True
    cases_with_context = [case for case in suite.cases if case.context]
    assert cases_with_context, "the pack should ship cases with context"

    services = _services(tmp_path)
    run = execute_suite(services, suite)

    assert run.status == RunStatus.COMPLETED
    for case in cases_with_context:
        prompt = _prompt_with(case.input)
        positions = [prompt.find(passage) for passage in case.context]
        assert all(pos >= 0 for pos in positions), f"passage missing for {case.id}"
        assert positions == sorted(positions)
        assert prompt.find(case.input) > positions[-1]
