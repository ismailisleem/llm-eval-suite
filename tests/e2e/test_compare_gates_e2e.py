"""End-to-end checks for comparison gates (R-CMP-06), via the CLI and the HTTP API.

# REQ: R-CMP-06
"""

from datetime import UTC, datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from llm_eval_suite.api.app import create_app
from llm_eval_suite.cli.main import app as cli_app
from llm_eval_suite.core.config import Config
from llm_eval_suite.core.models import CaseResult, EvalResult, Run, RunStatus, TargetOutput
from llm_eval_suite.services.app import Services
from llm_eval_suite.storage.sqlite import SqliteStorage

# REQ: R-CMP-06
EXIT_OK = 0
EXIT_REGRESSION = 1
EXIT_USAGE = 2

runner = CliRunner()


def _case(
    case_id: str,
    scores: dict[str, float],
    error: str | None = None,
) -> CaseResult:
    results = [
        EvalResult(evaluator=name, score=score, passed=score >= 0.5)
        for name, score in scores.items()
    ]
    return CaseResult(
        case_id=case_id,
        output=TargetOutput(text="answer", error=error),
        results=results,
    )


def _run(run_id: str, cases: list[CaseResult]) -> Run:
    return Run(
        id=run_id,
        suite_name="demo",
        target="model-a",
        status=RunStatus.COMPLETED,
        started_at=datetime(2026, 1, 1, tzinfo=UTC),
        finished_at=datetime(2026, 1, 1, tzinfo=UTC),
        case_results=cases,
    )


def _all_pass(run_id: str, contains: float = 1.0, length: float = 1.0) -> Run:
    return _run(
        run_id,
        [_case(f"c{i}", {"contains": contains, "length": length}) for i in range(1, 5)],
    )


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    """Temporary SQLite database with runs for every scenario below.

    - base:        4/4 pass, contains=1.0, length=1.0
    - half:        2/4 pass (two cases carry an output error), evaluator means 1.0
    - half_again:  identical to half (no regression between them)
    - evals_drop:  4/4 pass, contains=0.7, length=0.6 (evaluator drops, pass rate unchanged)
    - one_failed:  3/4 pass (one case carries an output error), evaluator means 1.0
    """
    path = tmp_path / "results.db"
    storage = SqliteStorage(path)
    half_cases = [
        _case("c1", {"contains": 1.0, "length": 1.0}),
        _case("c2", {"contains": 1.0, "length": 1.0}),
        _case("c3", {"contains": 1.0, "length": 1.0}, error="boom"),
        _case("c4", {"contains": 1.0, "length": 1.0}, error="boom"),
    ]
    one_failed_cases = [
        _case("c1", {"contains": 1.0, "length": 1.0}),
        _case("c2", {"contains": 1.0, "length": 1.0}),
        _case("c3", {"contains": 1.0, "length": 1.0}),
        _case("c4", {"contains": 1.0, "length": 1.0}, error="boom"),
    ]
    for run in [
        _all_pass("base"),
        _run("half", half_cases),
        _run("half_again", list(half_cases)),
        _all_pass("evals_drop", contains=0.7, length=0.6),
        _run("one_failed", one_failed_cases),
    ]:
        storage.save_run(run)
    storage.close()
    return path


@pytest.fixture
def config_file(tmp_path: Path, db_path: Path) -> Path:
    cfg = tmp_path / "llm-eval.yaml"
    cfg.write_text(f'storage:\n  type: sqlite\n  path: "{db_path}"\n', encoding="utf-8")
    return cfg


def _cli(config: Path, *args: str) -> tuple[int, str]:
    result = runner.invoke(cli_app, ["compare", *args, "--config", str(config)])
    return result.exit_code, result.output


@pytest.fixture
def client(db_path: Path) -> TestClient:
    storage = SqliteStorage(db_path)
    return TestClient(create_app(Services(config=Config(), storage=storage)))


# ---------------------------------------------------------------- CLI: --min-pass-rate


# REQ: R-CMP-06
def test_cli_min_pass_rate_fails_without_regression_and_says_so(config_file: Path) -> None:
    code, output = _cli(config_file, "half", "half_again", "--min-pass-rate", "0.75")
    assert code == EXIT_REGRESSION
    assert "RESULT: REGRESSION" in output
    note_lines = [line for line in output.splitlines() if line.startswith("note:")]
    assert note_lines, output
    assert "minimum" in note_lines[0].lower()


# REQ: R-CMP-06
def test_cli_min_pass_rate_equal_to_minimum_passes(config_file: Path) -> None:
    code, output = _cli(config_file, "half", "half_again", "--min-pass-rate", "0.5")
    assert code == EXIT_OK, output
    assert "note:" not in output
    assert "RESULT: pass" in output


# REQ: R-CMP-06
def test_cli_min_pass_rate_below_current_rate_passes(config_file: Path) -> None:
    code, output = _cli(config_file, "half", "half_again", "--min-pass-rate", "0.25")
    assert code == EXIT_OK, output


# REQ: R-CMP-06
def test_cli_min_pass_rate_zero_and_one_are_valid_bounds(config_file: Path) -> None:
    code_zero, _ = _cli(config_file, "half", "half_again", "--min-pass-rate", "0")
    assert code_zero == EXIT_OK
    code_one, output_one = _cli(config_file, "half", "half_again", "--min-pass-rate", "1")
    assert code_one == EXIT_REGRESSION, output_one


# REQ: R-CMP-06
@pytest.mark.parametrize("value", ["1.5", "-0.1"])
def test_cli_min_pass_rate_outside_range_is_usage_error(config_file: Path, value: str) -> None:
    code, _ = _cli(config_file, "half", "half_again", "--min-pass-rate", value)
    assert code == EXIT_USAGE


# REQ: R-CMP-06
def test_cli_min_pass_rate_non_number_is_usage_error(config_file: Path) -> None:
    code, _ = _cli(config_file, "half", "half_again", "--min-pass-rate", "abc")
    assert code == EXIT_USAGE


# ---------------------------------------------------------------- CLI: --evaluator-tolerance


# REQ: R-CMP-06
def test_cli_evaluator_tolerance_applies_per_evaluator(config_file: Path) -> None:
    code_default, _ = _cli(config_file, "base", "evals_drop")
    assert code_default == EXIT_REGRESSION
    code_one, output_one = _cli(
        config_file, "base", "evals_drop", "--evaluator-tolerance", "contains=0.5"
    )
    # length still drops by 0.4 with no tolerance of its own.
    assert code_one == EXIT_REGRESSION, output_one
    assert "length" in output_one and "REGRESSED" in output_one


# REQ: R-CMP-06
def test_cli_evaluator_tolerance_is_repeatable(config_file: Path) -> None:
    code, output = _cli(
        config_file,
        "base",
        "evals_drop",
        "--evaluator-tolerance",
        "contains=0.5",
        "--evaluator-tolerance",
        "length=0.5",
    )
    assert code == EXIT_OK, output
    assert "RESULT: pass" in output


# REQ: R-CMP-06
@pytest.mark.parametrize("value", ["contains", "=0.5", "contains=abc", "contains=-0.1"])
def test_cli_evaluator_tolerance_bad_input_is_usage_error(config_file: Path, value: str) -> None:
    code, _ = _cli(config_file, "base", "evals_drop", "--evaluator-tolerance", value)
    assert code == EXIT_USAGE


# ---------------------------------------------------------------- CLI: --pass-rate-tolerance


# REQ: R-CMP-06
def test_cli_pass_rate_tolerance_allows_pass_rate_drop(config_file: Path) -> None:
    # base (4/4) -> one_failed (3/4): pass rate drops 0.25, evaluator means unchanged.
    code_default, output_default = _cli(config_file, "base", "one_failed")
    assert code_default == EXIT_REGRESSION, output_default
    code_pr, output_pr = _cli(config_file, "base", "one_failed", "--pass-rate-tolerance", "0.3")
    assert code_pr == EXIT_OK, output_pr
    code_tol, output_tol = _cli(config_file, "base", "one_failed", "--tolerance", "0.3")
    assert code_tol == EXIT_OK, output_tol


# REQ: R-CMP-06
def test_cli_pass_rate_tolerance_overrides_tolerance(config_file: Path) -> None:
    code, output = _cli(
        config_file,
        "base",
        "one_failed",
        "--tolerance",
        "0.3",
        "--pass-rate-tolerance",
        "0.1",
    )
    assert code == EXIT_REGRESSION, output


# REQ: R-CMP-06
def test_cli_pass_rate_tolerance_negative_is_usage_error(config_file: Path) -> None:
    code, _ = _cli(config_file, "base", "one_failed", "--pass-rate-tolerance", "-0.1")
    assert code == EXIT_USAGE


# ---------------------------------------------------------------- API: GET /api/compare


# REQ: R-CMP-06
def test_api_min_pass_rate_fails_without_regression_and_notes(client: TestClient) -> None:
    response = client.get(
        "/api/compare",
        params={"baseline": "half", "current": "half_again", "min_pass_rate": 0.75},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["passed"] is False
    assert body["notes"], body
    assert "minimum" in " ".join(body["notes"]).lower()


# REQ: R-CMP-06
def test_api_min_pass_rate_equal_to_minimum_passes(client: TestClient) -> None:
    response = client.get(
        "/api/compare",
        params={"baseline": "half", "current": "half_again", "min_pass_rate": 0.5},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["passed"] is True
    assert body["notes"] == []


# REQ: R-CMP-06
@pytest.mark.parametrize("value", [0, 1])
def test_api_min_pass_rate_zero_and_one_are_accepted(client: TestClient, value: int) -> None:
    response = client.get(
        "/api/compare",
        params={"baseline": "half", "current": "half_again", "min_pass_rate": value},
    )
    assert response.status_code == 200, response.text


# REQ: R-CMP-06
@pytest.mark.parametrize("value", [1.5, -0.1])
def test_api_min_pass_rate_outside_range_is_400(client: TestClient, value: float) -> None:
    response = client.get(
        "/api/compare",
        params={"baseline": "half", "current": "half_again", "min_pass_rate": value},
    )
    assert response.status_code == 400, response.text


# REQ: R-CMP-06
def test_api_min_pass_rate_non_number_is_422(client: TestClient) -> None:
    response = client.get(
        "/api/compare",
        params={"baseline": "half", "current": "half_again", "min_pass_rate": "abc"},
    )
    assert response.status_code == 422, response.text


# REQ: R-CMP-06
def test_api_evaluator_tolerance_is_repeatable_and_per_evaluator(client: TestClient) -> None:
    params = [
        ("baseline", "base"),
        ("current", "evals_drop"),
        ("evaluator_tolerance", "contains=0.5"),
    ]
    response = client.get("/api/compare", params=params)
    assert response.status_code == 200, response.text
    body = response.json()
    tolerances = {item["evaluator"]: item["tolerance"] for item in body["evaluators"]}
    assert tolerances["contains"] == 0.5
    assert body["passed"] is False  # length still regressed

    params.append(("evaluator_tolerance", "length=0.5"))
    response = client.get("/api/compare", params=params)
    assert response.status_code == 200, response.text
    assert response.json()["passed"] is True


# REQ: R-CMP-06
@pytest.mark.parametrize("value", ["contains", "=0.5", "contains=abc", "contains=-0.1"])
def test_api_evaluator_tolerance_bad_input_is_400(client: TestClient, value: str) -> None:
    response = client.get(
        "/api/compare",
        params=[
            ("baseline", "base"),
            ("current", "evals_drop"),
            ("evaluator_tolerance", value),
        ],
    )
    assert response.status_code == 400, response.text


# REQ: R-CMP-06
def test_api_pass_rate_tolerance_allows_pass_rate_drop(client: TestClient) -> None:
    default = client.get("/api/compare", params={"baseline": "base", "current": "one_failed"})
    assert default.status_code == 200, default.text
    assert default.json()["passed"] is False

    allowed = client.get(
        "/api/compare",
        params={"baseline": "base", "current": "one_failed", "pass_rate_tolerance": 0.3},
    )
    assert allowed.status_code == 200, allowed.text
    assert allowed.json()["passed"] is True


# REQ: R-CMP-06
def test_api_pass_rate_tolerance_negative_is_400(client: TestClient) -> None:
    response = client.get(
        "/api/compare",
        params={"baseline": "base", "current": "one_failed", "pass_rate_tolerance": -0.1},
    )
    assert response.status_code == 400, response.text


# REQ: R-CMP-06
def test_api_pass_rate_tolerance_non_number_is_422(client: TestClient) -> None:
    response = client.get(
        "/api/compare",
        params={"baseline": "base", "current": "one_failed", "pass_rate_tolerance": "abc"},
    )
    assert response.status_code == 422, response.text


# ---------------------------------------------------------------- CLI and API agree


# REQ: R-CMP-06
def test_cli_and_api_agree_on_min_pass_rate_gate(config_file: Path, client: TestClient) -> None:
    code, _ = _cli(config_file, "half", "half_again", "--min-pass-rate", "0.75")
    response = client.get(
        "/api/compare",
        params={"baseline": "half", "current": "half_again", "min_pass_rate": 0.75},
    )
    assert code == EXIT_REGRESSION
    assert response.json()["passed"] is False
