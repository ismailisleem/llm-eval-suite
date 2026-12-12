import re

import yaml
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from llm_eval_suite.api import create_app
from llm_eval_suite.cli.main import app as cli
from llm_eval_suite.core.config import config_from_dict
from llm_eval_suite.core.models import Case, EvaluatorSpec, Suite
from llm_eval_suite.services.app import execute_suite, open_services

cli_runner = CliRunner()


def make_services(tmp_path, answer="Paris is the capital"):
    """Services with a fake model that always answers `answer`; sqlite file in tmp_path; also writes llm-eval.yaml."""
    data = {
        "providers": {"fake": {"type": "fake", "responses": [answer]}},
        "models": {"target": {"provider": "fake", "model": "m"}},
        "defaults": {"target": "target"},
        "storage": {"type": "sqlite", "path": str(tmp_path / "r.db")},
        "runner": {"concurrency": 1, "timeout_s": 5, "retries": 0},
    }
    (tmp_path / "llm-eval.yaml").write_text(yaml.safe_dump(data))
    return open_services(config_from_dict(data))


def run_geo(services, run_id, suite_name="geo", expected_spain="Madrid"):
    """Store a run. 'france' (expects Paris) passes; 'spain' fails unless expected_spain='Paris'."""
    suite = Suite(
        name=suite_name,
        cases=[
            Case(id="france", input="Capital of France?", expected="Paris"),
            Case(id="spain", input="Capital of Spain?", expected=expected_spain),
        ],
        evaluators=[EvaluatorSpec(type="contains")],
    )
    execute_suite(services, suite, target=None, run_id=run_id)


def make_client(tmp_path):
    services = make_services(tmp_path)
    return TestClient(create_app(services)), services


EVIL = "<script>alert(1)</script> Paris"


# ---------------------------------------------------------------- R-WEB-01 runs index


# REQ: R-WEB-01
def test_index_empty_shows_no_runs_hint(tmp_path):
    client, _ = make_client(tmp_path)
    response = client.get("/")
    assert response.status_code == 200
    assert "No runs yet" in response.text


# REQ: R-WEB-01
def test_index_lists_run_link_and_percent_pass_rate(tmp_path):
    services = make_services(tmp_path)
    run_geo(services, "geo-1")
    response = TestClient(create_app(services)).get("/")
    assert response.status_code == 200
    assert "/runs/geo-1" in response.text
    assert "50%" in response.text


# REQ: R-WEB-01
def test_index_suite_filter_shows_only_that_suite(tmp_path):
    services = make_services(tmp_path)
    run_geo(services, "geo-1", suite_name="geo")
    run_geo(services, "other-1", suite_name="other")
    client = TestClient(create_app(services))

    unfiltered = client.get("/")
    assert "/runs/geo-1" in unfiltered.text
    assert "/runs/other-1" in unfiltered.text

    response = client.get("/", params={"suite": "geo"})
    assert response.status_code == 200
    assert "/runs/geo-1" in response.text
    assert "/runs/other-1" not in response.text


# REQ: R-WEB-01
def test_index_shows_pass_rate_trend_with_two_runs(tmp_path):
    services = make_services(tmp_path)
    run_geo(services, "geo-1", expected_spain="Paris")
    run_geo(services, "geo-2")
    response = TestClient(create_app(services)).get("/")
    assert response.status_code == 200
    assert "Pass rate trend" in response.text


# ---------------------------------------------------------------- R-WEB-02 run page


# REQ: R-WEB-02
def test_run_page_default_lists_only_failing_cases(tmp_path):
    services = make_services(tmp_path)
    run_geo(services, "geo-1")
    response = TestClient(create_app(services)).get("/runs/geo-1")
    assert response.status_code == 200
    assert "spain" in response.text
    assert "FAIL" in response.text
    assert "france" not in response.text


# REQ: R-WEB-02
def test_run_page_show_all_lists_passing_case(tmp_path):
    services = make_services(tmp_path)
    run_geo(services, "geo-1")
    response = TestClient(create_app(services)).get("/runs/geo-1", params={"show": "all"})
    assert response.status_code == 200
    assert "france" in response.text
    assert "spain" in response.text


# REQ: R-WEB-02
def test_run_page_all_passed_message(tmp_path):
    services = make_services(tmp_path)
    run_geo(services, "geo-ok", expected_spain="Paris")
    response = TestClient(create_app(services)).get("/runs/geo-ok")
    assert response.status_code == 200
    assert "All cases passed." in response.text


# REQ: R-WEB-02
def test_run_page_unknown_id_returns_404(tmp_path):
    client, _ = make_client(tmp_path)
    response = client.get("/runs/nope-xyz")
    assert response.status_code == 404


# REQ: R-WEB-02
def test_run_page_unknown_id_page_mentions_id(tmp_path):
    client, _ = make_client(tmp_path)
    response = client.get("/runs/nope-xyz")
    assert "nope-xyz" in response.text


# ---------------------------------------------------------------- R-WEB-03 compare page


# REQ: R-WEB-03
def test_compare_form_page_returns_200(tmp_path):
    client, _ = make_client(tmp_path)
    response = client.get("/compare")
    assert response.status_code == 200


# REQ: R-WEB-03
def test_compare_reports_regression_and_regressed_case(tmp_path):
    services = make_services(tmp_path)
    run_geo(services, "base", expected_spain="Paris")
    run_geo(services, "cur", expected_spain="Madrid")
    response = TestClient(create_app(services)).get(
        "/compare", params={"baseline": "base", "current": "cur", "tolerance": "0"}
    )
    assert response.status_code == 200
    assert "REGRESSION" in response.text
    assert "No regression" not in response.text
    assert "spain" in response.text
    assert "regressed" in response.text


# REQ: R-WEB-03
def test_compare_improvement_is_no_regression_and_lists_fixed(tmp_path):
    services = make_services(tmp_path)
    run_geo(services, "base", expected_spain="Paris")
    run_geo(services, "cur", expected_spain="Madrid")
    response = TestClient(create_app(services)).get(
        "/compare", params={"baseline": "cur", "current": "base", "tolerance": "0"}
    )
    assert response.status_code == 200
    assert "No regression" in response.text
    assert "REGRESSION" not in response.text
    assert "fixed" in response.text


# REQ: R-WEB-03
def test_compare_identical_runs_is_no_regression(tmp_path):
    services = make_services(tmp_path)
    run_geo(services, "base", expected_spain="Paris")
    response = TestClient(create_app(services)).get(
        "/compare", params={"baseline": "base", "current": "base", "tolerance": "0"}
    )
    assert response.status_code == 200
    assert "No regression" in response.text
    assert "REGRESSION" not in response.text


# REQ: R-WEB-03
def test_compare_tolerance_one_lets_any_drop_pass(tmp_path):
    services = make_services(tmp_path)
    run_geo(services, "base", expected_spain="Paris")
    run_geo(services, "cur", expected_spain="Madrid")
    response = TestClient(create_app(services)).get(
        "/compare", params={"baseline": "base", "current": "cur", "tolerance": "1"}
    )
    assert response.status_code == 200
    assert "No regression" in response.text
    assert "REGRESSION" not in response.text


# REQ: R-WEB-03
def test_compare_unknown_run_returns_404(tmp_path):
    services = make_services(tmp_path)
    run_geo(services, "base", expected_spain="Paris")
    response = TestClient(create_app(services)).get(
        "/compare", params={"baseline": "base", "current": "nope-xyz", "tolerance": "0"}
    )
    assert response.status_code == 404


# ---------------------------------------------------------------- R-WEB-04 escaping


# REQ: R-WEB-04
def test_run_page_show_all_escapes_model_output(tmp_path):
    services = make_services(tmp_path, answer=EVIL)
    run_geo(services, "evil-1")
    response = TestClient(create_app(services)).get("/runs/evil-1", params={"show": "all"})
    assert response.status_code == 200
    assert "<script>alert(1)</script>" not in response.text
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in response.text


# REQ: R-WEB-04
def test_run_page_default_view_with_html_output_does_not_break(tmp_path):
    services = make_services(tmp_path, answer=EVIL)
    run_geo(services, "evil-1")
    response = TestClient(create_app(services)).get("/runs/evil-1")
    assert response.status_code == 200
    assert "<script>alert(1)</script>" not in response.text


# REQ: R-WEB-04
def test_compare_page_with_html_output_does_not_break(tmp_path):
    services = make_services(tmp_path, answer=EVIL)
    run_geo(services, "base", expected_spain="Paris")
    run_geo(services, "cur", expected_spain="Madrid")
    response = TestClient(create_app(services)).get(
        "/compare", params={"baseline": "base", "current": "cur", "tolerance": "0"}
    )
    assert response.status_code == 200
    assert "<script>alert(1)</script>" not in response.text
    assert "REGRESSION" in response.text


# ---------------------------------------------------------------- R-WEB-05 HTML export


def _export_fixture(tmp_path, answer="Paris is the capital"):
    """Store run 'geo-1' (france passes, spain fails) and return the config path."""
    services = make_services(tmp_path, answer=answer)
    run_geo(services, "geo-1")
    return tmp_path / "llm-eval.yaml"


# REQ: R-WEB-05
def test_export_writes_report_to_file(tmp_path, monkeypatch):
    cfg = _export_fixture(tmp_path)
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "report.html"
    result = cli_runner.invoke(cli, ["export", "geo-1", "--output", str(out), "--config", str(cfg)])
    assert result.exit_code == 0, result.output
    assert out.is_file()
    assert "Wrote" in result.output
    assert str(out) in result.output


# REQ: R-WEB-05
def test_export_to_directory_names_file_after_run_id(tmp_path, monkeypatch):
    cfg = _export_fixture(tmp_path)
    monkeypatch.chdir(tmp_path)
    out_dir = tmp_path / "reports"
    out_dir.mkdir()
    result = cli_runner.invoke(
        cli, ["export", "geo-1", "--output", str(out_dir), "--config", str(cfg)]
    )
    assert result.exit_code == 0, result.output
    assert (out_dir / "geo-1.html").is_file()


# REQ: R-WEB-05
def test_export_report_contains_suite_cases_pass_rate_and_footer(tmp_path, monkeypatch):
    cfg = _export_fixture(tmp_path)
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "report.html"
    result = cli_runner.invoke(cli, ["export", "geo-1", "--output", str(out), "--config", str(cfg)])
    assert result.exit_code == 0, result.output
    html = out.read_text(encoding="utf-8")
    assert "geo" in html
    assert "france" in html
    assert "spain" in html
    assert "50% pass rate" in html
    assert "Evaluated with LLM Eval Suite" in html


# REQ: R-WEB-05
def test_export_report_has_no_script_tag_or_external_links(tmp_path, monkeypatch):
    cfg = _export_fixture(tmp_path)
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "report.html"
    result = cli_runner.invoke(cli, ["export", "geo-1", "--output", str(out), "--config", str(cfg)])
    assert result.exit_code == 0, result.output
    html = out.read_text(encoding="utf-8")
    assert "<script" not in html.lower()
    assert not re.search(r"""(href|src)\s*=\s*["']?\s*https?://""", html, re.IGNORECASE)
    assert "url(http" not in html.lower()


# REQ: R-WEB-05
def test_export_escapes_model_output(tmp_path, monkeypatch):
    cfg = _export_fixture(tmp_path, answer=EVIL)
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "report.html"
    result = cli_runner.invoke(cli, ["export", "geo-1", "--output", str(out), "--config", str(cfg)])
    assert result.exit_code == 0, result.output
    html = out.read_text(encoding="utf-8")
    assert "<script" not in html.lower()
    assert "&lt;script&gt;" in html


# REQ: R-WEB-05
def test_export_unknown_run_exits_2_with_error(tmp_path, monkeypatch):
    cfg = _export_fixture(tmp_path)
    monkeypatch.chdir(tmp_path)
    result = cli_runner.invoke(
        cli,
        ["export", "nope-xyz", "--output", str(tmp_path / "x.html"), "--config", str(cfg)],
    )
    assert result.exit_code == 2
    assert "Error:" in result.output


# REQ: R-WEB-05
def test_export_format_pdf_exits_2_with_error(tmp_path, monkeypatch):
    cfg = _export_fixture(tmp_path)
    monkeypatch.chdir(tmp_path)
    result = cli_runner.invoke(
        cli,
        [
            "export",
            "geo-1",
            "--format",
            "pdf",
            "--output",
            str(tmp_path / "x.pdf"),
            "--config",
            str(cfg),
        ],
    )
    assert result.exit_code == 2
    assert "Error:" in result.output


# ---------------------------------------------------------------- R-WEB-06 packs


# REQ: R-WEB-06
def test_packs_lists_pack_names_one_per_line(tmp_path):
    result = cli_runner.invoke(cli, ["packs"])
    assert result.exit_code == 0, result.output
    lines = {line.strip() for line in result.output.splitlines()}
    assert {"chatbot", "extraction", "rag_qa"} <= lines


# REQ: R-WEB-06
def test_init_with_pack_writes_config_and_pack_suite(tmp_path):
    target = tmp_path / "proj"
    target.mkdir()
    result = cli_runner.invoke(cli, ["init", str(target), "--pack", "rag_qa"])
    assert result.exit_code == 0, result.output
    assert (target / "llm-eval.yaml").is_file()
    assert (target / "rag_qa-suite.yaml").is_file()
    assert not (target / "example-suite.yaml").exists()


# REQ: R-WEB-06
def test_init_pack_suite_is_valid_yaml_with_required_keys(tmp_path):
    target = tmp_path / "proj"
    target.mkdir()
    result = cli_runner.invoke(cli, ["init", str(target), "--pack", "rag_qa"])
    assert result.exit_code == 0, result.output
    data = yaml.safe_load((target / "rag_qa-suite.yaml").read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    assert {"name", "cases", "evaluators"} <= set(data)
    assert isinstance(data["cases"], list)
    assert data["cases"]


# REQ: R-WEB-06
def test_init_unknown_pack_exits_2_and_lists_available_packs(tmp_path):
    target = tmp_path / "proj"
    target.mkdir()
    result = cli_runner.invoke(cli, ["init", str(target), "--pack", "nope"])
    assert result.exit_code == 2
    assert "Error:" in result.output
    assert any(name in result.output for name in ("chatbot", "extraction", "rag_qa"))
