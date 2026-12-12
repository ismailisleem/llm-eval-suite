from pathlib import Path
from typing import Any

from llm_eval_suite.core.models import (
    Case,
    EvalResult,
    EvaluatorSpec,
    Suite,
    TargetOutput,
)
from llm_eval_suite.core.suite_loader import load_suite
from llm_eval_suite.evaluators.base import EvalContext
from llm_eval_suite.packs import pack_text
from llm_eval_suite.providers.fake import FakeProvider
from llm_eval_suite.runner import EvaluatorBinding, RunnerOptions, run_suite
from llm_eval_suite.runner.runner import build_prompt
from llm_eval_suite.storage.sqlite import SqliteStorage


class RecordingEvaluator:
    name = "recording"

    def __init__(self) -> None:
        self.seen: list[Case] = []

    def evaluate(self, case: Case, output: TargetOutput, ctx: EvalContext) -> EvalResult:
        self.seen.append(case)
        return EvalResult(evaluator="x", score=1.0, passed=True, reason="r")


def make_suite(include_context: bool | None = None) -> Suite:
    kwargs: dict[str, Any] = {}
    if include_context is not None:
        kwargs["include_context"] = include_context
    return Suite(
        name="s",
        cases=[
            Case(
                id="with-context",
                input="How many days?",
                context=["First passage.", "Second passage."],
                expected="30",
            ),
            Case(id="no-context", input="Plain question"),
        ],
        evaluators=[EvaluatorSpec(type="contains")],
        **kwargs,
    )


def test_include_context_defaults_to_false() -> None:
    assert make_suite().include_context is False


def test_build_prompt_puts_every_passage_then_question() -> None:
    suite = make_suite(include_context=True)
    prompt = build_prompt(suite, suite.cases[0])
    assert "First passage." in prompt
    assert "Second passage." in prompt
    assert prompt.index("First passage.") < prompt.index("Second passage.")
    assert prompt.index("Second passage.") < prompt.index("How many days?")
    assert "only the context" in prompt


def test_build_prompt_without_flag_sends_input_unchanged() -> None:
    suite = make_suite(include_context=False)
    assert build_prompt(suite, suite.cases[0]) == "How many days?"


def test_build_prompt_case_without_context_sends_input_unchanged() -> None:
    suite = make_suite(include_context=True)
    assert build_prompt(suite, suite.cases[1]) == "Plain question"


def test_run_sends_context_prompt_and_evaluators_get_original_case() -> None:
    suite = make_suite(include_context=True)
    provider = FakeProvider()
    evaluator = RecordingEvaluator()
    run_suite(
        suite,
        provider,
        [EvaluatorBinding(EvaluatorSpec(type="recording"), evaluator)],
        SqliteStorage(":memory:"),
        run_id="ctx1",
        options=RunnerOptions(concurrency=1),
    )
    sent = sorted(provider.calls)
    assert len(sent) == 2
    assert any("First passage." in p and "How many days?" in p for p in sent)
    assert "Plain question" in sent
    by_id = {case.id: case for case in evaluator.seen}
    assert by_id["with-context"] == suite.cases[0]
    assert by_id["with-context"].input == "How many days?"
    assert by_id["no-context"].input == "Plain question"


def test_run_without_flag_sends_only_input() -> None:
    suite = make_suite(include_context=False)
    provider = FakeProvider()
    run_suite(
        suite,
        provider,
        [EvaluatorBinding(EvaluatorSpec(type="recording"), RecordingEvaluator())],
        SqliteStorage(":memory:"),
        run_id="ctx2",
        options=RunnerOptions(concurrency=1),
    )
    assert sorted(provider.calls) == ["How many days?", "Plain question"]


def test_rag_qa_pack_sets_include_context(tmp_path: Path) -> None:
    path = tmp_path / "rag_qa.yaml"
    path.write_text(pack_text("rag_qa"), encoding="utf-8")
    assert load_suite(path).include_context is True
