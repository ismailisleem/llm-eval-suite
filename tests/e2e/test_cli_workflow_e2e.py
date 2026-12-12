import json

import yaml
from typer.testing import CliRunner

from llm_eval_suite.cli.main import app

runner = CliRunner()


def make_project(tmp_path, answer="Paris is the capital"):
    """Create llm-eval.yaml (a fake model that always answers `answer`) and suite.yaml in tmp_path."""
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
    """Invoke the CLI; returns the click Result (use .exit_code and .output / .stdout)."""
    return runner.invoke(app, list(args))


# REQ: R-CLI-01
def test_run_prints_pass_rate_and_exits_zero(tmp_path):
    config, suite = make_project(tmp_path)
    result = les("run", suite, "--config", config, "--run-id", "r1")
    assert result.exit_code == 0
    assert "r1" in result.stdout
    assert "pass_rate=50%" in result.stdout


# REQ: R-CLI-01
def test_run_json_prints_parseable_run_with_expected_keys(tmp_path):
    config, suite = make_project(tmp_path)
    result = les("run", suite, "--config", config, "--run-id", "j1", "--json")
    assert result.exit_code == 0
    data = json.loads(result.stdout)
    assert data["suite_name"] == "geo"
    assert data["target"] == "target"
    assert data["status"] == "completed"
    assert len(data["case_results"]) == 2


# REQ: R-CLI-01
def test_run_all_cases_passing_reports_100_percent(tmp_path):
    config, suite = make_project(tmp_path, answer="Paris and Madrid")
    result = les("run", suite, "--config", config, "--run-id", "run-all")
    assert result.exit_code == 0
    assert "pass_rate=100%" in result.stdout


# REQ: R-CLI-01
def test_run_summary_shows_suite_target_and_status(tmp_path):
    config, suite = make_project(tmp_path)
    result = les("run", suite, "--config", config, "--run-id", "s1")
    assert result.exit_code == 0
    assert "geo" in result.stdout
    assert "target=target" in result.stdout
    assert "status=completed" in result.stdout


# REQ: R-CLI-01
def test_run_target_flag_overrides_default_target(tmp_path):
    config, suite = make_project(tmp_path)
    cfg = yaml.safe_load((tmp_path / "llm-eval.yaml").read_text())
    cfg["models"]["alt"] = {"provider": "fake", "model": "m2"}
    (tmp_path / "llm-eval.yaml").write_text(yaml.safe_dump(cfg))
    result = les("run", suite, "--config", config, "--target", "alt", "--run-id", "t-alt")
    assert result.exit_code == 0
    assert "target=alt" in result.stdout
    assert "target=target" not in result.stdout


# REQ: R-CLI-01
def test_run_result_is_visible_in_runs_listing(tmp_path):
    config, suite = make_project(tmp_path)
    setup = les("run", suite, "--config", config, "--run-id", "stored-1")
    assert setup.exit_code == 0
    result = les("runs", "--config", config)
    assert result.exit_code == 0
    assert "stored-1" in result.stdout


# REQ: R-CLI-01
def test_run_without_run_id_stores_each_run_separately(tmp_path):
    config, suite = make_project(tmp_path)
    assert les("run", suite, "--config", config).exit_code == 0
    assert les("run", suite, "--config", config).exit_code == 0
    result = les("runs", "--config", config)
    assert result.exit_code == 0
    lines = [line for line in result.stdout.splitlines() if line.strip()]
    assert len(lines) == 2


# REQ: R-CLI-01
def test_run_fail_under_above_pass_rate_exits_one(tmp_path):
    config, suite = make_project(tmp_path)
    result = les("run", suite, "--config", config, "--run-id", "f1", "--fail-under", "0.9")
    assert result.exit_code == 1
    assert "pass_rate=50%" in result.stdout


# REQ: R-CLI-01
def test_run_fail_under_equal_to_pass_rate_exits_zero(tmp_path):
    config, suite = make_project(tmp_path)
    result = les("run", suite, "--config", config, "--run-id", "f2", "--fail-under", "0.5")
    assert result.exit_code == 0


# REQ: R-CLI-01
def test_run_fail_under_below_pass_rate_exits_zero(tmp_path):
    config, suite = make_project(tmp_path)
    result = les("run", suite, "--config", config, "--run-id", "f3", "--fail-under", "0.25")
    assert result.exit_code == 0


# REQ: R-CLI-01
def test_run_fail_under_one_with_perfect_run_exits_zero(tmp_path):
    config, suite = make_project(tmp_path, answer="Paris and Madrid")
    result = les("run", suite, "--config", config, "--run-id", "f4", "--fail-under", "1.0")
    assert result.exit_code == 0


# REQ: R-CLI-01
def test_run_fail_under_with_json_still_prints_json(tmp_path):
    config, suite = make_project(tmp_path)
    result = les(
        "run", suite, "--config", config, "--run-id", "f5", "--json", "--fail-under", "0.9"
    )
    assert result.exit_code == 1
    data = json.loads(result.stdout)
    assert data["status"] == "completed"


# REQ: R-CLI-02
def test_runs_lists_newest_first(tmp_path):
    config, suite = make_project(tmp_path)
    assert les("run", suite, "--config", config, "--run-id", "older-run").exit_code == 0
    assert les("run", suite, "--config", config, "--run-id", "newer-run").exit_code == 0
    result = les("runs", "--config", config)
    assert result.exit_code == 0
    out = result.stdout
    assert "older-run" in out and "newer-run" in out
    assert out.index("newer-run") < out.index("older-run")


# REQ: R-CLI-02
def test_runs_suite_filter_only_shows_matching_suite(tmp_path):
    config, suite = make_project(tmp_path)
    other = tmp_path / "other.yaml"
    other.write_text(
        yaml.safe_dump(
            {
                "name": "other",
                "cases": [{"id": "france", "input": "Capital of France?", "expected": "Paris"}],
                "evaluators": [{"type": "contains"}],
            }
        )
    )
    assert les("run", suite, "--config", config, "--run-id", "geo-run").exit_code == 0
    assert les("run", str(other), "--config", config, "--run-id", "other-run").exit_code == 0

    geo = les("runs", "--config", config, "--suite", "geo")
    assert geo.exit_code == 0
    assert "geo-run" in geo.stdout
    assert "other-run" not in geo.stdout

    oth = les("runs", "--config", config, "--suite", "other")
    assert oth.exit_code == 0
    assert "other-run" in oth.stdout
    assert "geo-run" not in oth.stdout


# REQ: R-CLI-02
def test_runs_limit_caps_number_of_listed_runs(tmp_path):
    config, suite = make_project(tmp_path)
    for run_id in ("run-1", "run-2", "run-3"):
        assert les("run", suite, "--config", config, "--run-id", run_id).exit_code == 0
    result = les("runs", "--config", config, "--limit", "2")
    assert result.exit_code == 0
    assert "run-3" in result.stdout
    assert "run-2" in result.stdout
    assert "run-1" not in result.stdout


# REQ: R-CLI-02
def test_runs_empty_database_prints_no_runs_message(tmp_path):
    config, _ = make_project(tmp_path)
    result = les("runs", "--config", config)
    assert result.exit_code == 0
    assert "No runs found." in result.stdout


# REQ: R-CLI-02
def test_show_default_lists_only_failing_cases(tmp_path):
    config, suite = make_project(tmp_path)
    assert les("run", suite, "--config", config, "--run-id", "show-1").exit_code == 0
    result = les("show", "show-1", "--config", config)
    assert result.exit_code == 0
    assert "- spain: FAIL" in result.stdout
    assert "france" not in result.stdout


# REQ: R-CLI-02
def test_show_all_lists_passing_and_failing_cases(tmp_path):
    config, suite = make_project(tmp_path)
    assert les("run", suite, "--config", config, "--run-id", "show-2").exit_code == 0
    result = les("show", "show-2", "--config", config, "--all")
    assert result.exit_code == 0
    assert "- france: pass" in result.stdout
    assert "- spain: FAIL" in result.stdout


# REQ: R-CLI-02
def test_show_summary_line_has_run_id_and_pass_rate(tmp_path):
    config, suite = make_project(tmp_path)
    assert les("run", suite, "--config", config, "--run-id", "show-3").exit_code == 0
    result = les("show", "show-3", "--config", config)
    assert result.exit_code == 0
    assert "show-3" in result.stdout
    assert "pass_rate=50%" in result.stdout


# REQ: R-CLI-02
def test_show_all_passing_run_has_no_fail_lines(tmp_path):
    config, suite = make_project(tmp_path, answer="Paris and Madrid")
    assert les("run", suite, "--config", config, "--run-id", "show-4").exit_code == 0
    result = les("show", "show-4", "--config", config)
    assert result.exit_code == 0
    assert "FAIL" not in result.stdout


# REQ: R-CLI-03
def test_compare_identical_runs_passes_with_exit_zero(tmp_path):
    config, suite = make_project(tmp_path)
    assert les("run", suite, "--config", config, "--run-id", "c-base").exit_code == 0
    assert les("run", suite, "--config", config, "--run-id", "c-cur").exit_code == 0
    result = les("compare", "c-base", "c-cur", "--config", config)
    assert result.exit_code == 0
    assert "RESULT: pass" in result.stdout
    assert "pass rate: 50% -> 50%" in result.stdout


# REQ: R-CLI-03
def test_compare_prints_evaluator_line(tmp_path):
    config, suite = make_project(tmp_path)
    assert les("run", suite, "--config", config, "--run-id", "e-base").exit_code == 0
    assert les("run", suite, "--config", config, "--run-id", "e-cur").exit_code == 0
    result = les("compare", "e-base", "e-cur", "--config", config)
    assert result.exit_code == 0
    assert "contains" in result.stdout


# REQ: R-CLI-03
def test_compare_degraded_run_is_regression(tmp_path):
    config, suite = make_project(tmp_path)
    assert les("run", suite, "--config", config, "--run-id", "good").exit_code == 0
    cfg = yaml.safe_load((tmp_path / "llm-eval.yaml").read_text())
    cfg["providers"]["fake"]["responses"] = ["nothing useful"]
    (tmp_path / "llm-eval.yaml").write_text(yaml.safe_dump(cfg))
    assert les("run", suite, "--config", config, "--run-id", "bad").exit_code == 0
    result = les("compare", "good", "bad", "--config", config)
    assert result.exit_code == 1
    assert "RESULT: REGRESSION" in result.stdout
    assert "case france: regressed" in result.stdout
    assert "pass rate: 50% -> 0%" in result.stdout


# REQ: R-CLI-03
def test_compare_large_tolerance_lets_drop_pass(tmp_path):
    config, suite = make_project(tmp_path)
    assert les("run", suite, "--config", config, "--run-id", "tol-good").exit_code == 0
    cfg = yaml.safe_load((tmp_path / "llm-eval.yaml").read_text())
    cfg["providers"]["fake"]["responses"] = ["nothing useful"]
    (tmp_path / "llm-eval.yaml").write_text(yaml.safe_dump(cfg))
    assert les("run", suite, "--config", config, "--run-id", "tol-bad").exit_code == 0
    result = les("compare", "tol-good", "tol-bad", "--config", config, "--tolerance", "1.0")
    assert result.exit_code == 0
    assert "RESULT: pass" in result.stdout


# REQ: R-CLI-03
def test_compare_improvement_marks_case_fixed_and_passes(tmp_path):
    config, suite = make_project(tmp_path)
    cfg = yaml.safe_load((tmp_path / "llm-eval.yaml").read_text())
    cfg["providers"]["fake"]["responses"] = ["nothing useful"]
    (tmp_path / "llm-eval.yaml").write_text(yaml.safe_dump(cfg))
    assert les("run", suite, "--config", config, "--run-id", "imp-bad").exit_code == 0
    cfg["providers"]["fake"]["responses"] = ["Paris is the capital"]
    (tmp_path / "llm-eval.yaml").write_text(yaml.safe_dump(cfg))
    assert les("run", suite, "--config", config, "--run-id", "imp-good").exit_code == 0
    result = les("compare", "imp-bad", "imp-good", "--config", config)
    assert result.exit_code == 0
    assert "case france: fixed" in result.stdout
    assert "RESULT: pass" in result.stdout


# REQ: R-CLI-04
def test_models_list_shows_target_line(tmp_path):
    config, _ = make_project(tmp_path)
    result = les("models", "list", "--config", config)
    assert result.exit_code == 0
    assert "target:" in result.stdout
    assert "via fake" in result.stdout


# REQ: R-CLI-04
def test_models_list_shows_every_configured_model(tmp_path):
    config, _ = make_project(tmp_path)
    cfg = yaml.safe_load((tmp_path / "llm-eval.yaml").read_text())
    cfg["models"]["alt"] = {"provider": "fake", "model": "m2"}
    (tmp_path / "llm-eval.yaml").write_text(yaml.safe_dump(cfg))
    result = les("models", "list", "--config", config)
    assert result.exit_code == 0
    assert "target:" in result.stdout
    assert "alt:" in result.stdout


# REQ: R-CLI-04
def test_models_check_working_model_reports_ok(tmp_path):
    config, _ = make_project(tmp_path)
    result = les("models", "check", "target", "--config", config)
    assert result.exit_code == 0
    assert "target: ok" in result.stdout


# REQ: R-CLI-04
def test_models_check_without_name_checks_default_model(tmp_path):
    config, _ = make_project(tmp_path)
    result = les("models", "check", "--config", config)
    assert result.exit_code == 0
    assert "target: ok" in result.stdout


# REQ: R-CLI-04
def test_models_check_unknown_model_exits_nonzero(tmp_path):
    config, _ = make_project(tmp_path)
    result = les("models", "check", "ghost", "--config", config)
    assert result.exit_code != 0
    assert "Traceback" not in result.output


# REQ: R-CLI-05
def test_init_creates_both_files(tmp_path):
    result = les("init", str(tmp_path))
    assert result.exit_code == 0
    assert "Created" in result.stdout
    assert (tmp_path / "llm-eval.yaml").is_file()
    assert (tmp_path / "example-suite.yaml").is_file()


# REQ: R-CLI-05
def test_init_skips_existing_files_without_force(tmp_path):
    assert les("init", str(tmp_path)).exit_code == 0
    (tmp_path / "llm-eval.yaml").write_text("custom-marker: keep\n")
    result = les("init", str(tmp_path))
    assert result.exit_code == 0
    assert "Skipped" in result.stdout
    assert "custom-marker" in (tmp_path / "llm-eval.yaml").read_text()


# REQ: R-CLI-05
def test_init_force_overwrites_existing_files(tmp_path):
    assert les("init", str(tmp_path)).exit_code == 0
    (tmp_path / "llm-eval.yaml").write_text("custom-marker: keep\n")
    result = les("init", str(tmp_path), "--force")
    assert result.exit_code == 0
    assert "custom-marker" not in (tmp_path / "llm-eval.yaml").read_text()


# REQ: R-CLI-05
def test_init_created_suite_is_valid_yaml_with_name(tmp_path):
    assert les("init", str(tmp_path)).exit_code == 0
    data = yaml.safe_load((tmp_path / "example-suite.yaml").read_text())
    assert isinstance(data, dict)
    assert isinstance(data.get("name"), str) and data["name"]


# REQ: R-CLI-05
def test_init_created_config_is_valid_yaml(tmp_path):
    assert les("init", str(tmp_path)).exit_code == 0
    data = yaml.safe_load((tmp_path / "llm-eval.yaml").read_text())
    assert isinstance(data, dict)


# REQ: R-CLI-06
def test_run_missing_suite_file_is_error_exit_2(tmp_path):
    config, _ = make_project(tmp_path)
    result = les("run", str(tmp_path / "nope.yaml"), "--config", config)
    assert result.exit_code == 2
    assert "Error:" in result.output
    assert "Traceback" not in result.output


# REQ: R-CLI-06
def test_show_unknown_run_id_is_error_exit_2(tmp_path):
    config, _ = make_project(tmp_path)
    result = les("show", "no-such-run", "--config", config)
    assert result.exit_code == 2
    assert "Error:" in result.output
    assert "Traceback" not in result.output


# REQ: R-CLI-06
def test_missing_config_file_is_error_exit_2(tmp_path):
    result = les("runs", "--config", str(tmp_path / "missing.yaml"))
    assert result.exit_code == 2
    assert "Error:" in result.output
    assert "Traceback" not in result.output


# REQ: R-CLI-06
def test_run_with_missing_config_file_is_error_exit_2(tmp_path):
    _, suite = make_project(tmp_path)
    result = les("run", suite, "--config", str(tmp_path / "missing.yaml"))
    assert result.exit_code == 2
    assert "Error:" in result.output
    assert "Traceback" not in result.output


# REQ: R-CLI-06
def test_unknown_target_flag_is_error_exit_2(tmp_path):
    config, suite = make_project(tmp_path)
    result = les("run", suite, "--config", config, "--target", "ghost")
    assert result.exit_code == 2
    assert "Error:" in result.output
    assert "Traceback" not in result.output


# REQ: R-CLI-06
def test_compare_unknown_run_id_is_error_exit_2(tmp_path):
    config, suite = make_project(tmp_path)
    assert les("run", suite, "--config", config, "--run-id", "exists").exit_code == 0
    result = les("compare", "exists", "no-such-run", "--config", config)
    assert result.exit_code == 2
    assert "Error:" in result.output
    assert "Traceback" not in result.output
