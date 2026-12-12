"""Optional checks: per-case applicability, unsure results, and the context instruction."""

from pathlib import Path

from fastapi.testclient import TestClient

from llm_eval_suite.api import create_app
from llm_eval_suite.cli.main import _summary
from llm_eval_suite.core.config import config_from_dict
from llm_eval_suite.core.models import (
    Case,
    CaseResult,
    EvalResult,
    EvaluatorSpec,
    Run,
    Suite,
    TargetOutput,
)
from llm_eval_suite.evaluators.base import EvalContext
from llm_eval_suite.providers.fake import FakeProvider
from llm_eval_suite.reporting.html import render_html
from llm_eval_suite.runner import EvaluatorBinding, RunnerOptions, run_suite
from llm_eval_suite.runner.runner import build_prompt
from llm_eval_suite.services.app import open_services
from llm_eval_suite.storage.sqlite import SqliteStorage

DEFAULT_INSTRUCTION = "Answer the question using only the context passages below."


class Scripted:
    """Evaluator that records the case ids it evaluates and always passes."""

    name = "scripted"

    def __init__(self, status: str | None = None) -> None:
        self.status = status
        self.seen: list[str] = []

    def evaluate(self, case: Case, output: TargetOutput, ctx: EvalContext) -> EvalResult:
        self.seen.append(case.id)
        details = {} if self.status is None else {"status": self.status}
        return EvalResult(evaluator=self.name, score=1.0, passed=True, details=details)


class Gated(Scripted):
    def applies(self, case: Case) -> bool:
        return case.id == "yes"


class AlwaysApplies(Scripted):
    def applies(self, case: Case) -> bool:
        return True


class Broken(Scripted):
    def applies(self, case: Case) -> bool:
        raise RuntimeError("boom")


def suite_of(*ids: str) -> Suite:
    return Suite(
        name="s",
        cases=[Case(id=i, input=f"q-{i}") for i in ids],
        evaluators=[EvaluatorSpec(type="scripted")],
    )


def run_with(tmp_path: Path, suite: Suite, evaluator: Scripted) -> Run:
    return run_suite(
        suite,
        FakeProvider(),
        [EvaluatorBinding(EvaluatorSpec(type="scripted"), evaluator)],
        SqliteStorage(str(tmp_path / "r.db")),
        run_id="r",
        options=RunnerOptions(concurrency=1),
    )


def context_suite(instruction: str | None = None) -> Suite:
    extra = {} if instruction is None else {"context_instruction": instruction}
    return Suite(
        name="s",
        cases=[Case(id="a", input="How?", context=["Passage one."])],
        evaluators=[EvaluatorSpec(type="scripted")],
        include_context=True,
        **extra,
    )


def test_default_context_instruction() -> None:
    assert suite_of("a").context_instruction == DEFAULT_INSTRUCTION


def test_default_instruction_leads_context_prompt() -> None:
    suite = context_suite()
    assert build_prompt(suite, suite.cases[0]).startswith(DEFAULT_INSTRUCTION)


def test_custom_instruction_replaces_default() -> None:
    suite = context_suite("Use the notes only.")
    prompt = build_prompt(suite, suite.cases[0])
    assert prompt.startswith("Use the notes only.")
    assert DEFAULT_INSTRUCTION not in prompt


def test_applies_false_gives_no_result_for_that_case(tmp_path: Path) -> None:
    evaluator = Gated()
    run = run_with(tmp_path, suite_of("yes", "no"), evaluator)
    by_id = {case.case_id: case for case in run.case_results}
    assert len(by_id["yes"].results) == 1
    assert by_id["no"].results == []
    assert evaluator.seen == ["yes"]


def test_applies_true_runs(tmp_path: Path) -> None:
    evaluator = AlwaysApplies()
    run = run_with(tmp_path, suite_of("a"), evaluator)
    assert len(run.case_results[0].results) == 1
    assert evaluator.seen == ["a"]


def test_evaluator_without_applies_runs(tmp_path: Path) -> None:
    evaluator = Scripted()
    run = run_with(tmp_path, suite_of("a"), evaluator)
    assert len(run.case_results[0].results) == 1


def test_applies_raising_still_runs_evaluator(tmp_path: Path) -> None:
    evaluator = Broken()
    run = run_with(tmp_path, suite_of("a"), evaluator)
    assert len(run.case_results[0].results) == 1
    assert evaluator.seen == ["a"]


def make_result(status: str | None) -> EvalResult:
    return EvalResult(
        evaluator="x", score=1.0, passed=True, details={} if status is None else {"status": status}
    )


def make_run(*cases: list[str | None]) -> Run:
    """Build a run whose case i has one result per status in ``cases[i]`` (None = no status)."""
    return Run(
        id="r",
        suite_name="s",
        target="t",
        case_results=[
            CaseResult(
                case_id=f"c{i}",
                output=TargetOutput(text="t"),
                results=[make_result(status) for status in statuses],
            )
            for i, statuses in enumerate(cases)
        ],
    )


def test_unsure_count_counts_cases_not_results() -> None:
    assert make_run(["unsure", "unsure"]).unsure_count() == 1


def test_unsure_count_ignores_other_statuses() -> None:
    assert make_run([None, "ok"]).unsure_count() == 0
    assert make_run().unsure_count() == 0


def test_unsure_count_sums_across_cases() -> None:
    assert make_run(["unsure"], [None], ["unsure", None]).unsure_count() == 2


def test_html_mentions_unsure_only_when_present() -> None:
    assert "with an unsure check" in render_html(make_run(["unsure"]))
    assert "with an unsure check" not in render_html(make_run([None]))


def test_summary_shows_unsure_count_only_when_positive() -> None:
    assert "unsure=2" in _summary(make_run(["unsure"], ["unsure"]))
    assert "unsure=" not in _summary(make_run([None]))


def web_page_for(tmp_path: Path, status: str | None) -> str:
    services = open_services(
        config_from_dict(
            {
                "providers": {"fake": {"type": "fake", "responses": ["ok"]}},
                "models": {"target": {"provider": "fake", "model": "m"}},
                "defaults": {"target": "target"},
                "storage": {"type": "sqlite", "path": str(tmp_path / "w.db")},
                "runner": {"concurrency": 1, "timeout_s": 5, "retries": 0},
            }
        )
    )
    run_suite(
        suite_of("a"),
        FakeProvider(),
        [EvaluatorBinding(EvaluatorSpec(type="scripted"), Scripted(status))],
        services.storage,
        run_id="u1",
        options=RunnerOptions(concurrency=1),
    )
    return TestClient(create_app(services)).get("/runs/u1?show=all").text


def test_web_run_page_mentions_unsure_when_present(tmp_path: Path) -> None:
    assert "with an unsure check" in web_page_for(tmp_path, "unsure")


def test_web_run_page_omits_unsure_when_absent(tmp_path: Path) -> None:
    assert "with an unsure check" not in web_page_for(tmp_path, None)
