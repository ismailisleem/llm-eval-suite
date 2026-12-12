import json

import yaml
from typer.testing import CliRunner

from llm_eval_suite.cli.main import app

runner = CliRunner()


def make_project(tmp_path, answer="Paris is the capital"):
    """Create llm-eval.yaml (a fake model that always answers `answer`) and suite.yaml."""
    config = {
        "providers": {"fake": {"type": "fake", "responses": [answer]}},
        "models": {"target": {"provider": "fake", "model": "m"}},
        "defaults": {"target": "target"},
        "storage": {"type": "sqlite", "path": str(tmp_path / "results.db")},
        "runner": {"concurrency": 1, "timeout_s": 5, "retries": 0},
    }
    (tmp_path / "llm-eval.yaml").write_text(yaml.safe_dump(config))
    suite = {
        "name": "geo",
        "cases": [
            {"id": "france", "input": "Capital of France?", "expected": "Paris"},
            {"id": "spain", "input": "Capital of Spain?", "expected": "Madrid"},
        ],
        "evaluators": [{"type": "contains"}],
    }
    (tmp_path / "suite.yaml").write_text(yaml.safe_dump(suite))
    return str(tmp_path / "llm-eval.yaml"), str(tmp_path / "suite.yaml")


def les(*args):
    return runner.invoke(app, list(args))


def run_id(tmp_path, rid, answer="Paris is the capital"):
    config, suite = make_project(tmp_path, answer)
    result = les("run", suite, "--config", config, "--run-id", rid)
    return config, suite, result


# REQ: R-CLI-01
def test_run_prints_pass_rate_and_exits_zero(tmp_path):
    config, suite = make_project(tmp_path)
    result = les("run", suite, "--config", config, "--run-id", "r1")
    assert result.exit_code == 0
    assert "r1" in result.stdout
    assert "pass_rate=50%" in result.stdout


# REQ: R-CLI-01
def test_run_summary_has_suite_target_and_status(tmp_path):
    _, _, result = run_id(tmp_path, "r1")
    assert "geo" in result.stdout
    assert "target=" in result.stdout
    assert "status=completed" in result.stdout


# REQ: R-CLI-01
def test_run_is_stored_and_listed(tmp_path):
    config, _, _ = run_id(tmp_path, "r1")
    listing = les("runs", "--config", config)
    assert listing.exit_code == 0
    assert "r1" in listing.stdout


# REQ: R-CLI-01
def test_run_json_output_parses(tmp_path):
    config, suite = make_project(tmp_path)
    result = les("run", suite, "--config", config, "--run-id", "r1", "--json")
    data = json.loads(result.stdout)
    assert data["suite_name"] == "geo"
    assert data["status"] == "completed"
    assert len(data["case_results"]) == 2


# REQ: R-CLI-01
def test_run_target_override(tmp_path):
    config, suite = make_project(tmp_path)
    result = les("run", suite, "--config", config, "--target", "target", "--run-id", "r1")
    assert result.exit_code == 0
    assert "target=target" in result.stdout


# REQ: R-CLI-01
def test_run_fail_under_both_sides(tmp_path):
    config, suite = make_project(tmp_path)
    below = les("run", suite, "--config", config, "--fail-under", "0.9", "--run-id", "a")
    above = les("run", suite, "--config", config, "--fail-under", "0.4", "--run-id", "b")
    assert below.exit_code == 1
    assert above.exit_code == 0


# REQ: R-CLI-02
def test_runs_lists_newest_first(tmp_path):
    config, suite, _ = run_id(tmp_path, "first")
    les("run", suite, "--config", config, "--run-id", "second")
    lines = [ln for ln in les("runs", "--config", config).stdout.splitlines() if ln.strip()]
    assert "second" in lines[0]
    assert "first" in lines[1]


# REQ: R-CLI-02
def test_runs_suite_filter_and_limit(tmp_path):
    config, suite, _ = run_id(tmp_path, "first")
    les("run", suite, "--config", config, "--run-id", "second")
    limited = les("runs", "--config", config, "--limit", "1")
    assert "second" in limited.stdout
    assert "first" not in limited.stdout
    other = les("runs", "--config", config, "--suite", "nope")
    assert "No runs found." in other.stdout
    match = les("runs", "--config", config, "--suite", "geo")
    assert "first" in match.stdout


# REQ: R-CLI-02
def test_runs_empty_database(tmp_path):
    config, _ = make_project(tmp_path)
    result = les("runs", "--config", config)
    assert result.exit_code == 0
    assert "No runs found." in result.stdout


# REQ: R-CLI-02
def test_show_failing_only_by_default_and_all_with_flag(tmp_path):
    config, _, _ = run_id(tmp_path, "r1")
    default = les("show", "r1", "--config", config)
    assert "- spain: FAIL" in default.stdout
    assert "france" not in default.stdout
    full = les("show", "r1", "--config", config, "--all")
    assert "- france: pass" in full.stdout
    assert "- spain: FAIL" in full.stdout


# REQ: R-CLI-03
def test_compare_identical_runs_pass(tmp_path):
    config, suite, _ = run_id(tmp_path, "base")
    les("run", suite, "--config", config, "--run-id", "cur")
    result = les("compare", "base", "cur", "--config", config)
    assert result.exit_code == 0
    assert "RESULT: pass" in result.stdout
    assert "pass rate: 50%" in result.stdout


# REQ: R-CLI-03
def test_compare_degraded_run_is_regression(tmp_path):
    config, suite, _ = run_id(tmp_path, "base")
    make_project(tmp_path, answer="nothing useful")
    les("run", suite, "--config", config, "--run-id", "cur")
    result = les("compare", "base", "cur", "--config", config)
    assert result.exit_code == 1
    assert "REGRESSION" in result.stdout
    assert "case france: regressed" in result.stdout


# REQ: R-CLI-03
def test_compare_large_tolerance_lets_drop_pass(tmp_path):
    config, suite, _ = run_id(tmp_path, "base")
    make_project(tmp_path, answer="nothing useful")
    les("run", suite, "--config", config, "--run-id", "cur")
    result = les("compare", "base", "cur", "--config", config, "--tolerance", "1.0")
    assert result.exit_code == 0
    assert "RESULT: pass" in result.stdout


# REQ: R-CLI-03
def test_compare_strict_cases_fails_on_single_case_regression(tmp_path):
    config, suite, _ = run_id(tmp_path, "base")
    make_project(tmp_path, answer="nothing useful")
    les("run", suite, "--config", config, "--run-id", "cur")
    result = les(
        "compare", "base", "cur", "--config", config, "--tolerance", "1.0", "--strict-cases"
    )
    assert result.exit_code == 1


# REQ: R-CLI-04
def test_models_list_and_check(tmp_path):
    config, _ = make_project(tmp_path)
    listing = les("models", "list", "--config", config)
    assert listing.exit_code == 0
    assert "target" in listing.stdout
    check = les("models", "check", "target", "--config", config)
    assert check.exit_code == 0
    assert "target: ok" in check.stdout


# REQ: R-CLI-04
def test_models_check_unknown_model_fails(tmp_path):
    config, _ = make_project(tmp_path)
    result = les("models", "check", "ghost", "--config", config)
    assert result.exit_code != 0


# REQ: R-CLI-05
def test_init_creates_files_and_skips_existing(tmp_path):
    target = tmp_path / "proj"
    first = les("init", str(target))
    assert first.exit_code == 0
    assert "Created" in first.stdout
    assert (target / "llm-eval.yaml").exists()
    assert (target / "example-suite.yaml").exists()
    second = les("init", str(target))
    assert "Skipped" in second.stdout
    assert "Created" not in second.stdout


# REQ: R-CLI-05
def test_init_force_overwrites_and_suite_is_valid_yaml(tmp_path):
    target = tmp_path / "proj"
    les("init", str(target))
    (target / "llm-eval.yaml").write_text("garbage: true")
    forced = les("init", str(target), "--force")
    assert "Created" in forced.stdout
    assert (target / "llm-eval.yaml").read_text() != "garbage: true"
    suite = yaml.safe_load((target / "example-suite.yaml").read_text())
    assert suite["name"]


# REQ: R-CLI-06
def test_errors_are_clean_with_exit_code_two(tmp_path):
    config, suite = make_project(tmp_path)
    cases = [
        ("run", str(tmp_path / "missing.yaml"), "--config", config),
        ("show", "nope", "--config", config),
        ("run", suite, "--config", str(tmp_path / "missing-config.yaml")),
        ("run", suite, "--config", config, "--target", "ghost"),
    ]
    for args in cases:
        result = les(*args)
        assert result.exit_code == 2, args
        assert "Error:" in result.output, args
        assert "Traceback" not in result.output, args


# REQ: R-CLI-07
def test_version_prints_something():
    result = les("version")
    assert result.exit_code == 0
    assert result.stdout.strip()
