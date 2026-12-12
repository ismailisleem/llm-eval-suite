from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from llm_eval_suite.cli.main import app

runner = CliRunner()


@pytest.fixture
def project(tmp_path: Path) -> Path:
    config = {
        "providers": {
            "fake": {"type": "fake", "responses": ["Paris is the capital"]},
            "bad": {"type": "nonexistent_type"},
        },
        "models": {
            "target": {"provider": "fake", "model": "m"},
            "broken": {"provider": "bad", "model": "x"},
        },
        "defaults": {"target": "target"},
        "storage": {"type": "sqlite", "path": str(tmp_path / "r.db")},
        "runner": {"concurrency": 1, "timeout_s": 5, "retries": 0},
    }
    (tmp_path / "llm-eval.yaml").write_text(yaml.safe_dump(config))
    suite = {
        "name": "geo",
        "cases": [
            {"id": "c1", "input": "Capital of France?", "expected": "Paris"},
            {"id": "c2", "input": "Capital of Spain?", "expected": "Madrid"},
        ],
        "evaluators": [{"type": "contains"}],
    }
    (tmp_path / "suite.yaml").write_text(yaml.safe_dump(suite))
    return tmp_path


def invoke(project: Path, *args: str):
    return runner.invoke(app, [*args, "--config", str(project / "llm-eval.yaml")])


def test_version():
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0 and result.stdout.strip()


def test_run_prints_summary_and_stores(project):
    result = invoke(project, "run", str(project / "suite.yaml"), "--run-id", "r1")
    assert result.exit_code == 0
    assert "r1" in result.stdout and "pass_rate=50%" in result.stdout
    listed = invoke(project, "runs")
    assert "r1" in listed.stdout and "geo" in listed.stdout


def test_run_fail_under_sets_exit_code(project):
    suite = str(project / "suite.yaml")
    assert invoke(project, "run", suite, "--fail-under", "0.5").exit_code == 0
    assert invoke(project, "run", suite, "--fail-under", "0.9").exit_code == 1


def test_run_json_output_is_valid_json(project):
    import json

    result = invoke(project, "run", str(project / "suite.yaml"), "--json")
    data = json.loads(result.stdout)
    assert data["suite_name"] == "geo" and len(data["case_results"]) == 2


def test_show_lists_failing_cases_only_by_default(project):
    invoke(project, "run", str(project / "suite.yaml"), "--run-id", "r1")
    shown = invoke(project, "show", "r1")
    assert "c2: FAIL" in shown.stdout and "c1: pass" not in shown.stdout
    assert "c1: pass" in invoke(project, "show", "r1", "--all").stdout


def test_show_and_compare_unknown_run_exit_with_error(project):
    missing = invoke(project, "show", "nope")
    assert missing.exit_code == 2 and "not found" in missing.output
    assert invoke(project, "compare", "a", "b").exit_code == 2


def test_compare_reports_regression_with_exit_code(project):
    suite = str(project / "suite.yaml")
    invoke(project, "run", suite, "--run-id", "base")
    invoke(project, "run", suite, "--run-id", "same")
    ok = invoke(project, "compare", "base", "same")
    assert ok.exit_code == 0 and "RESULT: pass" in ok.stdout
    config = yaml.safe_load((project / "llm-eval.yaml").read_text())
    config["providers"]["fake"]["responses"] = ["nothing useful"]
    (project / "llm-eval.yaml").write_text(yaml.safe_dump(config))
    invoke(project, "run", suite, "--run-id", "worse")
    bad = invoke(project, "compare", "base", "worse")
    assert bad.exit_code == 1 and "REGRESSION" in bad.stdout and "case c1: regressed" in bad.stdout


def test_bad_inputs_give_clean_errors_not_tracebacks(project):
    missing_suite = invoke(project, "run", str(project / "nope.yaml"))
    assert missing_suite.exit_code == 2 and "Error:" in missing_suite.output
    missing_config = runner.invoke(app, ["runs", "--config", str(project / "none.yaml")])
    assert missing_config.exit_code == 2 and "Error:" in missing_config.output
    unknown_target = invoke(project, "run", str(project / "suite.yaml"), "--target", "ghost")
    assert unknown_target.exit_code == 2 and "Unknown model 'ghost'" in unknown_target.output


def test_models_list_and_check(project):
    listed = invoke(project, "models", "list")
    assert "target: chat m via fake (fake)" in listed.stdout
    ok = invoke(project, "models", "check", "target")
    assert ok.exit_code == 0 and "target: ok" in ok.stdout
    bad = invoke(project, "models", "check")
    assert bad.exit_code == 1 and "broken: FAILED" in bad.stdout


def test_init_creates_files_and_does_not_overwrite(tmp_path):
    target = tmp_path / "new"
    first = runner.invoke(app, ["init", str(target)])
    assert first.exit_code == 0 and (target / "llm-eval.yaml").exists()
    (target / "llm-eval.yaml").write_text("custom: true")
    second = runner.invoke(app, ["init", str(target)])
    assert "Skipped" in second.stdout and (target / "llm-eval.yaml").read_text() == "custom: true"
    runner.invoke(app, ["init", str(target), "--force"])
    assert "providers" in (target / "llm-eval.yaml").read_text()
    # the generated files must load
    assert yaml.safe_load((target / "example-suite.yaml").read_text())["name"] == "example"


def test_serve_starts_uvicorn_with_app(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import uvicorn

    calls: dict[str, object] = {}
    monkeypatch.setattr(uvicorn, "run", lambda api, **kw: calls.update(api=api, **kw))
    result = invoke(project, "serve", "--port", "9123", "--host", "0.0.0.0")
    assert result.exit_code == 0
    assert "http://0.0.0.0:9123/" in result.output
    assert calls["port"] == 9123 and calls["host"] == "0.0.0.0"
    assert calls["api"] is not None


def test_export_writes_html_report(project: Path) -> None:
    invoke(project, "run", str(project / "suite.yaml"), "--run-id", "r1")
    out = project / "report.html"
    result = invoke(project, "export", "r1", "--output", str(out))
    assert result.exit_code == 0
    assert "Wrote" in result.output
    assert "Evaluated with LLM Eval Suite" in out.read_text()


def test_export_errors_are_clean(project: Path) -> None:
    unknown_run = invoke(project, "export", "ghost", "-o", str(project))
    assert unknown_run.exit_code == 2 and "Error:" in unknown_run.output
    invoke(project, "run", str(project / "suite.yaml"), "--run-id", "r1")
    bad_format = invoke(project, "export", "r1", "--format", "pdf", "-o", str(project))
    assert bad_format.exit_code == 2 and "Error:" in bad_format.output
