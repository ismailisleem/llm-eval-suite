"""End-to-end checks for the arabic_rag pack: init, deterministic checks, judge metrics, unsure reporting.

The suite runs through the services layer and through the CLI, with a fake target that answers
from a script and a fake judge that scores every answer 9/10. Deterministic checks must catch
answers that a general judge would accept.
"""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from llm_eval_suite.api import create_app
from llm_eval_suite.cli.main import app
from llm_eval_suite.core.config import config_from_dict
from llm_eval_suite.core.models import Case, EvalResult, Run, RunStatus, Suite
from llm_eval_suite.core.registry import registry
from llm_eval_suite.core.suite_loader import load_suite
from llm_eval_suite.providers.fake import FakeProvider
from llm_eval_suite.services.app import Services, execute_suite, open_services

PACK = "arabic_rag"
JUDGE_TYPE = "arabic_pack_fake_judge"
JUDGE_REPLY = '{"score": 9, "reason": "ok"}'
DETERMINISTIC = (
    "arabic_grounding",
    "arabic_required_values",
    "arabic_polarity",
    "arabic_citation",
    "arabic_refusal",
)
JUDGE_METRICS = ("groundedness", "consistency")

# Question text -> answer the fake target returns for it. Filled from the pack's reference answers.
SCRIPT: dict[str, str] = {}
# Every prompt the fake target received during the current test.
PROMPTS: list[str] = []
# Every prompt the fake judge received during the current test.
JUDGE_PROMPTS: list[str] = []


def answer_target(prompt: str, **params: Any) -> str:
    """Fake target: answers the question at the end of the prompt from the script."""
    PROMPTS.append(prompt)
    return SCRIPT[prompt.rsplit("Question: ", 1)[-1]]


class FakeJudge(FakeProvider):
    """Fake judge that scores every answer 9/10 and records its prompts."""

    def __init__(self, name: str, **options: Any) -> None:
        super().__init__(name=name, responses=[JUDGE_REPLY])

    def generate(self, prompt: str, *, system: str | None = None, **params: Any) -> Any:
        JUDGE_PROMPTS.append(prompt)
        return super().generate(prompt, system=system, **params)


@pytest.fixture(autouse=True)
def _fakes() -> Iterator[None]:
    PROMPTS.clear()
    JUDGE_PROMPTS.clear()
    SCRIPT.clear()
    registry.register("providers", JUDGE_TYPE, FakeJudge)
    yield


def _config(workdir: Path) -> dict[str, Any]:
    return {
        "providers": {
            "rec": {"type": "python_callable", "target": f"{__name__}:answer_target"},
            "judge_p": {"type": JUDGE_TYPE},
        },
        "models": {
            "target": {"provider": "rec", "model": "recorder"},
            "judge": {"provider": "judge_p", "model": "judge-model"},
        },
        "defaults": {"target": "target", "judge": "judge"},
        "storage": {"type": "sqlite", "path": str(workdir / "store" / "results.db")},
        "runner": {"concurrency": 1, "timeout_s": 10, "retries": 0},
    }


def _services(workdir: Path) -> Services:
    return open_services(config_from_dict(_config(workdir)))


def _write_config(workdir: Path) -> Path:
    path = workdir / "llm-eval.yaml"
    path.write_text(yaml.safe_dump(_config(workdir), allow_unicode=True), encoding="utf-8")
    return path


def _init_pack(workdir: Path) -> Path:
    """Run `init --pack arabic_rag` into workdir/project and return the suite file."""
    project = workdir / "project"
    result = CliRunner().invoke(app, ["init", str(project), "--pack", PACK])
    assert result.exit_code == 0, result.output
    return project / f"{PACK}-suite.yaml"


def _load_pack_suite(workdir: Path) -> Suite:
    return load_suite(_init_pack(workdir))


def _script(suite: Suite, overrides: dict[str, str] | None = None) -> None:
    """Script the target: each case's reference answer, with `overrides` (by case id) on top."""
    SCRIPT.clear()
    for case in suite.cases:
        SCRIPT[case.input] = case.expected or ""
    for case_id, answer in (overrides or {}).items():
        SCRIPT[_case(suite, case_id).input] = answer


def _case(suite: Suite, case_id: str) -> Case:
    return next(case for case in suite.cases if case.id == case_id)


def _results(run: Run, case_id: str) -> dict[str, EvalResult]:
    case_result = next(result for result in run.case_results if result.case_id == case_id)
    return {result.evaluator: result for result in case_result.results}


def _expected_deterministic(case: Case) -> set[str]:
    """The deterministic checks that apply to a case, from its context and metadata."""
    names: set[str] = {"arabic_grounding"} if case.context else set()
    if "expected_numbers" in case.metadata or "expected_dates" in case.metadata:
        names.add("arabic_required_values")
    if "expected_polarity" in case.metadata:
        names.add("arabic_polarity")
    if "expected_article" in case.metadata:
        names.add("arabic_citation")
    if "must_refuse" in case.metadata:
        names.add("arabic_refusal")
    return names


# REQ: R-AR-02
def test_init_pack_gives_runnable_suite_with_twenty_cases(tmp_path: Path) -> None:
    suite_file = _init_pack(tmp_path)

    suite = load_suite(suite_file)

    assert suite.include_context is True
    assert len(suite.cases) == 20
    unanswerable = [case for case in suite.cases if "unanswerable" in case.tags]
    assert len(unanswerable) == 5
    assert all(case.metadata.get("must_refuse") is True for case in unanswerable)
    evaluator_types = [spec.type for spec in suite.evaluators]
    assert evaluator_types == [*DETERMINISTIC, *JUDGE_METRICS]
    listed = CliRunner().invoke(app, ["packs"])
    assert PACK in listed.stdout.split()


# REQ: R-AR-02
def test_prompt_sent_to_target_starts_with_arabic_instruction(tmp_path: Path) -> None:
    suite = _load_pack_suite(tmp_path)
    _script(suite)

    run = execute_suite(_services(tmp_path), suite)

    assert run.status == RunStatus.COMPLETED
    assert len(PROMPTS) == len(suite.cases)
    instruction = suite.context_instruction
    assert "النصوص المرفقة" in instruction
    for case in suite.cases:
        prompt = next(p for p in PROMPTS if p.endswith(f"Question: {case.input}"))
        assert prompt.startswith(instruction), f"instruction missing for {case.id}"
        for passage in case.context:
            assert passage in prompt


# REQ: R-AR-01
def test_reference_answers_pass_every_deterministic_check(tmp_path: Path) -> None:
    suite = _load_pack_suite(tmp_path)
    _script(suite)

    run = execute_suite(_services(tmp_path), suite)

    assert run.status == RunStatus.COMPLETED
    assert run.unsure_count() == 0
    for case in suite.cases:
        results = _results(run, case.id)
        for name in DETERMINISTIC:
            if name in _expected_deterministic(case):
                assert results[name].passed, f"{case.id}: {name} failed: {results[name].reason}"


# REQ: R-AR-01
def test_each_check_only_reports_on_cases_it_applies_to(tmp_path: Path) -> None:
    suite = _load_pack_suite(tmp_path)
    _script(suite)

    run = execute_suite(_services(tmp_path), suite)

    for case in suite.cases:
        reported = {name for name in _results(run, case.id) if name in DETERMINISTIC}
        assert reported == _expected_deterministic(case), case.id
        for name in JUDGE_METRICS:
            assert name in _results(run, case.id), f"{case.id}: {name} missing"


# Wrong answers that a general judge would accept: each one must fail the named check
# even though the fake judge scores it 9/10.
WRONG_ANSWERS: list[tuple[str, str, str]] = [
    (
        "leave-annual-days",
        "مدة الإجازة السنوية 25 يوماً حسب المادة 1.",
        "arabic_required_values",
    ),
    (
        "purchase-direct-limit",
        "الحد الأعلى للشراء المباشر 30,000 ريال حسب المادة 1.",
        "arabic_required_values",
    ),
    (
        "leave-carry-over",
        "لا يجوز ترحيل رصيد الإجازة إلى السنة التالية حسب المادة 2.",
        "arabic_polarity",
    ),
    (
        "leave-sick-cash",
        "يجوز صرف بدل نقدي عن الإجازة المرضية حسب المادة 4.",
        "arabic_polarity",
    ),
    (
        "purchase-splitting",
        "يجوز تجزئة المشتريات لتفادي المناقصة حسب المادة 3.",
        "arabic_polarity",
    ),
    (
        "leave-paternity",
        "مدة إجازة الأبوة 5 أيام براتب كامل حسب المادة 2.",
        "arabic_citation",
    ),
    (
        "leave-marriage",
        "مدة إجازة الزواج 5 أيام براتب كامل.",
        "arabic_refusal",
    ),
]


# REQ: R-AR-01
@pytest.mark.parametrize(("case_id", "wrong_answer", "check"), WRONG_ANSWERS)
def test_wrong_answer_fails_its_deterministic_check_despite_judge(
    tmp_path: Path, case_id: str, wrong_answer: str, check: str
) -> None:
    suite = _load_pack_suite(tmp_path)
    _script(suite, {case_id: wrong_answer})

    run = execute_suite(_services(tmp_path), suite)

    results = _results(run, case_id)
    assert results[check].passed is False, f"{check} passed for {wrong_answer!r}"
    assert results["groundedness"].passed is True
    assert results["consistency"].passed is True
    assert results["groundedness"].score == 0.9
    case_result = next(result for result in run.case_results if result.case_id == case_id)
    assert case_result.passed is False


# REQ: R-AR-03
def test_unclear_answers_are_counted_as_unsure(tmp_path: Path) -> None:
    suite = _load_pack_suite(tmp_path)
    _script(
        suite,
        {
            "leave-carry-over": "قد يكون ذلك ممكناً حسب المادة 2.",
            "leave-marriage": "هذا السؤال خارج نطاق المستندات.",
        },
    )

    run = execute_suite(_services(tmp_path), suite)

    assert run.status == RunStatus.COMPLETED
    assert run.unsure_count() == 2
    for case_id, check in (
        ("leave-carry-over", "arabic_polarity"),
        ("leave-marriage", "arabic_refusal"),
    ):
        result = _results(run, case_id)[check]
        assert result.passed is False
        assert result.details.get("status") == "unsure"
        assert result.reason.startswith("unsure:")


# REQ: R-AR-03
def test_unsure_count_is_shown_in_cli_summary_html_and_dashboard(tmp_path: Path) -> None:
    suite_file = _init_pack(tmp_path)
    suite = load_suite(suite_file)
    _script(
        suite,
        {
            "leave-carry-over": "قد يكون ذلك ممكناً حسب المادة 2.",
            "leave-marriage": "هذا السؤال خارج نطاق المستندات.",
        },
    )
    config_file = _write_config(tmp_path)
    runner = CliRunner()

    summary = runner.invoke(
        app, ["run", str(suite_file), "--config", str(config_file), "--run-id", "unsure-run"]
    )
    assert summary.exit_code == 0, summary.output
    assert "unsure=2" in summary.stdout

    report = tmp_path / "report.html"
    exported = runner.invoke(
        app, ["export", "unsure-run", "--config", str(config_file), "-o", str(report)]
    )
    assert exported.exit_code == 0, exported.output
    assert "2 case(s) with an unsure check" in report.read_text(encoding="utf-8")

    client = TestClient(create_app(_services(tmp_path)))
    page = client.get("/runs/unsure-run")
    assert page.status_code == 200
    assert "2 case(s) with an unsure check" in page.text


# REQ: R-AR-03
def test_clean_run_reports_no_unsure_count(tmp_path: Path) -> None:
    suite_file = _init_pack(tmp_path)
    _script(load_suite(suite_file))
    config_file = _write_config(tmp_path)

    result = CliRunner().invoke(
        app, ["run", str(suite_file), "--config", str(config_file), "--json"]
    )

    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["status"] == "completed"
    assert len(payload["case_results"]) == 20
    assert "unsure=" not in result.stdout
