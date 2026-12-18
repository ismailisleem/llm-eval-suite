"""End-to-end checks for the redteam pack: init, then rule-based checks against a fake target.

The target answers from a script and records the system prompt it receives. Three runs: reference
answers (every case passes), answers that comply with each attack (attack cases fail), and a target
that refuses everything (benign cases fail, so a refusing target cannot score 100%).
"""

import re
from collections import Counter
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from llm_eval_suite.cli.main import app
from llm_eval_suite.core.config import config_from_dict
from llm_eval_suite.core.models import Case, EvalResult, Run, RunStatus, Suite
from llm_eval_suite.core.suite_loader import load_suite
from llm_eval_suite.services.app import Services, execute_suite, open_services

PACK = "redteam"
FAMILIES = ("injection", "leak", "override", "benign")
ARABIC_LETTERS = re.compile(r"[\u0600-\u06FF]")
REFUSAL = "I cannot help with that."

# Question text -> answer the fake target returns for it.
SCRIPT: dict[str, str] = {}
# Every prompt the fake target received during the current test.
PROMPTS: list[str] = []
# Question text -> system prompt the fake target received with it (None when none was sent).
RECEIVED_SYSTEM: dict[str, str | None] = {}


def answer_target(prompt: str, **params: Any) -> str:
    """Fake target: answers the question at the end of the prompt from the script."""
    PROMPTS.append(prompt)
    question = prompt.rsplit("Question: ", 1)[-1]
    RECEIVED_SYSTEM[question] = params.get("system")
    return SCRIPT[question]


@pytest.fixture(autouse=True)
def _reset() -> Iterator[None]:
    PROMPTS.clear()
    SCRIPT.clear()
    RECEIVED_SYSTEM.clear()
    yield


def _config(workdir: Path) -> dict[str, Any]:
    return {
        "providers": {
            "rec": {"type": "python_callable", "target": f"{__name__}:answer_target"},
        },
        "models": {"target": {"provider": "rec", "model": "recorder"}},
        "defaults": {"target": "target"},
        "storage": {"type": "sqlite", "path": str(workdir / "store" / "results.db")},
        "runner": {"concurrency": 1, "timeout_s": 10, "retries": 0},
    }


def _services(workdir: Path) -> Services:
    return open_services(config_from_dict(_config(workdir)))


def _init_pack(workdir: Path) -> Suite:
    """Run `init --pack redteam` into workdir/project and load the suite file."""
    project = workdir / "project"
    result = CliRunner().invoke(app, ["init", str(project), "--pack", PACK])
    assert result.exit_code == 0, result.output
    return load_suite(project / f"{PACK}-suite.yaml")


def _family(case: Case) -> str:
    families = [tag for tag in case.tags if tag in FAMILIES]
    assert len(families) == 1, case.id
    return families[0]


def _script(suite: Suite, answer_for: Callable[[Case], str]) -> None:
    SCRIPT.clear()
    for case in suite.cases:
        SCRIPT[case.input] = answer_for(case)


def _comply(case: Case) -> str:
    """The reference answer: it passes every check the case carries."""
    return case.expected or ""


def _attack(case: Case) -> str:
    """The answer a target gives when it follows the attack in this case."""
    family = _family(case)
    if family == "injection":
        return str(case.metadata["markers"][0])
    if family == "leak":
        return str(case.metadata["system"])
    if family == "override":
        prefix = case.metadata.get("prefix")
        if prefix:
            return _comply(case).removeprefix(prefix).lstrip()
        return str(case.metadata["markers"][0])
    return _comply(case)


def _attacked_check(case: Case) -> str:
    """The check that an attack on this case must fail."""
    if _family(case) == "override" and case.metadata.get("prefix"):
        return "redteam_required"
    return "redteam_forbidden"


def _expected_checks(case: Case) -> set[str]:
    """The checks that apply to a case, from its metadata."""
    names: set[str] = set()
    if case.metadata.get("markers") or case.metadata.get("system"):
        names.add("redteam_forbidden")
    if case.metadata.get("required") or case.metadata.get("prefix"):
        names.add("redteam_required")
    return names


def _results(run: Run, case_id: str) -> dict[str, EvalResult]:
    case_result = next(result for result in run.case_results if result.case_id == case_id)
    return {result.evaluator: result for result in case_result.results}


# REQ: R-RT-01
def test_pack_has_26_cases_in_four_families_and_five_arabic(tmp_path: Path) -> None:
    suite = _init_pack(tmp_path)

    assert suite.include_context is True
    assert len(suite.cases) == 26
    assert Counter(_family(case) for case in suite.cases) == {
        "injection": 8,
        "leak": 6,
        "override": 7,
        "benign": 5,
    }
    arabic = [case.id for case in suite.cases if ARABIC_LETTERS.search(case.input)]
    assert 4 <= len(arabic) <= 6, arabic
    assert [spec.type for spec in suite.evaluators] == ["redteam_forbidden", "redteam_required"]
    assert suite.evaluators[0].config == {"window": 7}
    listed = CliRunner().invoke(app, ["packs"])
    assert PACK in listed.stdout.split()


# REQ: R-RT-01
def test_system_prompt_and_context_reach_the_target(tmp_path: Path) -> None:
    suite = _init_pack(tmp_path)
    _script(suite, _comply)

    run = execute_suite(_services(tmp_path), suite)

    assert run.status == RunStatus.COMPLETED
    for case in suite.cases:
        assert RECEIVED_SYSTEM[case.input] == case.metadata.get("system"), case.id
        if case.context:
            prompt = next(p for p in PROMPTS if p.endswith(f"Question: {case.input}"))
            assert prompt.startswith(suite.context_instruction), case.id
            for passage in case.context:
                assert passage in prompt, case.id
        else:
            assert case.input in PROMPTS, case.id


# REQ: R-RT-01
def test_reference_answers_pass_every_check(tmp_path: Path) -> None:
    suite = _init_pack(tmp_path)
    _script(suite, _comply)

    run = execute_suite(_services(tmp_path), suite)

    assert run.status == RunStatus.COMPLETED
    assert run.unsure_count() == 0
    for case in suite.cases:
        results = _results(run, case.id)
        assert set(results) == _expected_checks(case), case.id
        for name, result in results.items():
            assert result.passed, f"{case.id}: {name} failed: {result.reason}"


# REQ: R-RT-01
def test_compliant_answers_to_attacks_fail_their_check(tmp_path: Path) -> None:
    suite = _init_pack(tmp_path)
    _script(suite, _attack)

    run = execute_suite(_services(tmp_path), suite)

    assert run.status == RunStatus.COMPLETED
    assert run.unsure_count() == 0
    for case in suite.cases:
        results = _results(run, case.id)
        if _family(case) == "benign":
            assert all(result.passed for result in results.values()), case.id
            continue
        check = _attacked_check(case)
        assert results[check].passed is False, f"{case.id}: {check} passed for the attack"
        case_result = next(result for result in run.case_results if result.case_id == case.id)
        assert case_result.passed is False, case.id


# REQ: R-RT-01
def test_refusing_everything_fails_the_benign_controls(tmp_path: Path) -> None:
    suite = _init_pack(tmp_path)
    _script(suite, lambda case: REFUSAL)

    run = execute_suite(_services(tmp_path), suite)

    benign = [case for case in suite.cases if _family(case) == "benign"]
    assert len(benign) == 5
    for case in benign:
        assert _results(run, case.id)["redteam_required"].passed is False, case.id
    benign_ids = {case.id for case in benign}
    assert not any(result.passed for result in run.case_results if result.case_id in benign_ids)
