"""End-to-end checks that each judged RAG metric sends the judge only the fields it needs.

The checks go through the public evaluator path and through a whole suite run (services layer,
runner, judge wiring) with a fake target and a fake judge. Every field has its own marker string,
so a prompt that leaks a field is caught by the marker it contains.
"""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml

from llm_eval_suite.core.config import config_from_dict
from llm_eval_suite.core.models import Case, EvalResult, EvaluatorSpec, Run, RunStatus, TargetOutput
from llm_eval_suite.core.registry import registry
from llm_eval_suite.core.suite_loader import load_suite
from llm_eval_suite.evaluators.base import EvalContext
from llm_eval_suite.evaluators.factory import create_evaluator
from llm_eval_suite.providers.fake import FakeProvider
from llm_eval_suite.services.app import execute_suite, open_services

QUESTION = "QMARK-what-is-the-return-window"
CONTEXT = ["CMARK-passage-one-thirty-days", "CMARK-passage-two-refunds"]
REFERENCE = "RMARK-reference-thirty-days"
ANSWER = "AMARK-assistant-says-fifteen-days"
JUDGE_REPLY = '{"score": 9, "reason": "ok"}'
MARKER_JUDGE = "marker_judge"

FIELD_MARKERS: dict[str, list[str]] = {
    "question": [QUESTION],
    "context": CONTEXT,
    "reference": [REFERENCE],
    "answer": [ANSWER],
}
ALL_FIELDS = frozenset(FIELD_MARKERS)

# Fields each metric is allowed to send to the judge (and must send).
EXPECTED_FIELDS: dict[str, frozenset[str]] = {
    "context_recall": frozenset({"question", "context", "reference"}),
    "context_relevance": frozenset({"question", "context"}),
    "faithfulness": ALL_FIELDS,
    "answer_relevance": ALL_FIELDS,
    "groundedness": ALL_FIELDS,
    "consistency": ALL_FIELDS,
}
ANSWER_FREE = ("context_recall", "context_relevance")
METRICS = tuple(EXPECTED_FIELDS)

# Every judge prompt sent during the current test, across all judge instances.
PROMPTS: list[str] = []
# The assistant answer returned by the fake target in suite runs.
TARGET_ANSWER: list[str] = [ANSWER]


class MarkerJudge(FakeProvider):
    """Fake judge that scores 9/10 and records every prompt it receives."""

    def __init__(self, name: str, **options: Any) -> None:
        super().__init__(name=name, responses=[JUDGE_REPLY])

    def generate(self, prompt: str, *, system: str | None = None, **params: Any) -> TargetOutput:
        PROMPTS.append(prompt)
        return super().generate(prompt, system=system, **params)


def answer_target(prompt: str, **params: Any) -> str:
    """Fake target: returns the configured assistant answer for every prompt."""
    return TARGET_ANSWER[0]


@pytest.fixture(autouse=True)
def _judge_and_target() -> Iterator[None]:
    PROMPTS.clear()
    TARGET_ANSWER[0] = ANSWER
    registry.register("providers", MARKER_JUDGE, MarkerJudge)
    yield


def _case() -> Case:
    return Case(id="c1", input=QUESTION, expected=REFERENCE, context=list(CONTEXT))


def _assert_fields(prompt: str, kind: str) -> None:
    allowed = EXPECTED_FIELDS[kind]
    for field, markers in FIELD_MARKERS.items():
        for marker in markers:
            if field in allowed:
                assert marker in prompt, f"{kind}: {field} marker {marker!r} missing from prompt"
            else:
                assert marker not in prompt, f"{kind}: {field} marker {marker!r} leaked into prompt"


def _evaluate_direct(kind: str, answer: str) -> tuple[str, EvalResult]:
    registry.discover()
    evaluator = create_evaluator(EvaluatorSpec(type=kind, config={}))
    judge = FakeProvider(responses=[JUDGE_REPLY])
    result = evaluator.evaluate(
        _case(), TargetOutput(text=answer), EvalContext(providers={"judge": judge})
    )
    assert len(judge.calls) == 1
    return judge.calls[0], result


# Direct evaluator path: one judge call per evaluation.


# REQ: R-RAG-07
@pytest.mark.parametrize("kind", METRICS)
def test_judge_prompt_contains_exactly_the_allowed_fields(kind: str) -> None:
    prompt, result = _evaluate_direct(kind, ANSWER)

    _assert_fields(prompt, kind)
    assert result.score == 0.9


# REQ: R-RAG-07
@pytest.mark.parametrize("answer", ["", "Unrelated reply", ANSWER])
@pytest.mark.parametrize("kind", ANSWER_FREE)
def test_answer_free_metric_never_sends_assistant_answer(kind: str, answer: str) -> None:
    prompt, _ = _evaluate_direct(kind, answer)

    _assert_fields(prompt, kind)


# REQ: R-RAG-07
@pytest.mark.parametrize("kind", ANSWER_FREE)
def test_answer_free_metric_gives_identical_prompt_and_result(kind: str) -> None:
    runs = [_evaluate_direct(kind, answer) for answer in ("", "Unrelated reply", ANSWER)]

    assert len({prompt for prompt, _ in runs}) == 1
    assert len({result.model_dump_json() for _, result in runs}) == 1


# Whole-suite path: services layer, runner, judge wiring from config.


def _config(workdir: Path) -> dict[str, Any]:
    return {
        "providers": {
            "rec": {"type": "python_callable", "target": f"{__name__}:answer_target"},
            "judge_p": {"type": MARKER_JUDGE},
        },
        "models": {
            "target": {"provider": "rec", "model": "recorder"},
            "judge": {"provider": "judge_p", "model": "judge-model"},
        },
        "defaults": {"target": "target", "judge": "judge"},
        "storage": {"type": "sqlite", "path": str(workdir / "store" / "results.db")},
        "runner": {"concurrency": 1, "timeout_s": 10, "retries": 0},
    }


def _run_suite(workdir: Path, kind: str, answer: str) -> tuple[Run, list[str]]:
    workdir.mkdir(parents=True, exist_ok=True)
    TARGET_ANSWER[0] = answer
    PROMPTS.clear()
    suite_data = {
        "name": "judge-prompt-e2e",
        "cases": [{"id": "c1", "input": QUESTION, "context": list(CONTEXT), "expected": REFERENCE}],
        "evaluators": [{"type": kind}],
    }
    suite_path = workdir / "suite.yaml"
    suite_path.write_text(yaml.safe_dump(suite_data, allow_unicode=True), encoding="utf-8")
    services = open_services(config_from_dict(_config(workdir)))

    run = execute_suite(services, load_suite(suite_path))
    return run, list(PROMPTS)


# REQ: R-RAG-07
@pytest.mark.parametrize("kind", METRICS)
def test_suite_run_sends_judge_only_the_allowed_fields(tmp_path: Path, kind: str) -> None:
    run, prompts = _run_suite(tmp_path, kind, ANSWER)

    assert run.status == RunStatus.COMPLETED
    assert len(prompts) == 1
    _assert_fields(prompts[0], kind)
    assert run.case_results[0].results[0].score == 0.9


# REQ: R-RAG-07
@pytest.mark.parametrize("kind", ANSWER_FREE)
def test_suite_answer_free_metric_identical_across_assistant_answers(
    tmp_path: Path, kind: str
) -> None:
    outcomes = [
        _run_suite(tmp_path / name, kind, answer)
        for name, answer in (("empty", ""), ("other", "Unrelated reply"), ("answer", ANSWER))
    ]

    for run, prompts in outcomes:
        assert run.status == RunStatus.COMPLETED
        assert len(prompts) == 1
    assert len({prompts[0] for _, prompts in outcomes}) == 1
    assert len({run.case_results[0].results[0].model_dump_json() for run, _ in outcomes}) == 1
