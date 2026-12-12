from fastapi.testclient import TestClient

from llm_eval_suite.api import create_app
from llm_eval_suite.core.config import config_from_dict
from llm_eval_suite.core.models import Case, EvaluatorSpec, Suite
from llm_eval_suite.services.app import execute_suite, open_services


def make_services(tmp_path, answer="Paris is the capital"):
    """Services backed by a fake model that always answers `answer` and a sqlite file in tmp_path."""
    config = config_from_dict(
        {
            "providers": {"fake": {"type": "fake", "responses": [answer]}},
            "models": {"target": {"provider": "fake", "model": "m"}},
            "defaults": {"target": "target"},
            "storage": {"type": "sqlite", "path": str(tmp_path / "r.db")},
            "runner": {"concurrency": 1, "timeout_s": 5, "retries": 0},
        }
    )
    return open_services(config)


def run_geo(services, run_id, suite_name="geo", expected_spain="Madrid"):
    """Execute a stored run. Case 'france' (expects Paris) passes with the default fake answer; case 'spain' fails unless expected_spain='Paris'."""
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


# REQ: R-API-01
def test_health_ok(tmp_path):
    client, _ = make_client(tmp_path)
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


# REQ: R-API-01
def test_health_returns_version_string(tmp_path):
    client, _ = make_client(tmp_path)
    response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert isinstance(body["version"], str)
    assert body["version"] != ""


# REQ: R-API-01
def test_health_is_json_content_type(tmp_path):
    client, _ = make_client(tmp_path)
    response = client.get("/api/health")
    assert response.status_code == 200
    assert "application/json" in response.headers["content-type"]
    assert response.json()["status"] == "ok"


# REQ: R-API-01
def test_health_still_ok_after_storing_a_run(tmp_path):
    client, services = make_client(tmp_path)
    run_geo(services, "h1")
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


# REQ: R-API-02
def test_runs_empty_when_nothing_stored(tmp_path):
    client, _ = make_client(tmp_path)
    response = client.get("/api/runs")
    assert response.status_code == 200
    assert response.json() == []


# REQ: R-API-02
def test_runs_newest_first_with_three_runs(tmp_path):
    client, services = make_client(tmp_path)
    run_geo(services, "a")
    run_geo(services, "b")
    run_geo(services, "c")
    response = client.get("/api/runs")
    assert response.status_code == 200
    body = response.json()
    assert [run["id"] for run in body] == ["c", "b", "a"]


# REQ: R-API-02
def test_runs_suite_filter_returns_only_that_suite(tmp_path):
    client, services = make_client(tmp_path)
    run_geo(services, "g1", suite_name="geo")
    run_geo(services, "o1", suite_name="other")
    response = client.get("/api/runs", params={"suite": "geo"})
    assert response.status_code == 200
    body = response.json()
    assert [run["id"] for run in body] == ["g1"]
    assert all(run["suite_name"] == "geo" for run in body)


# REQ: R-API-02
def test_runs_unknown_suite_filter_returns_empty_list(tmp_path):
    client, services = make_client(tmp_path)
    run_geo(services, "g1", suite_name="geo")
    response = client.get("/api/runs", params={"suite": "nope"})
    assert response.status_code == 200
    assert response.json() == []


# REQ: R-API-02
def test_runs_limit_returns_newest_n(tmp_path):
    client, services = make_client(tmp_path)
    run_geo(services, "a")
    run_geo(services, "b")
    run_geo(services, "c")
    response = client.get("/api/runs", params={"limit": 2})
    assert response.status_code == 200
    assert [run["id"] for run in response.json()] == ["c", "b"]


# REQ: R-API-02
def test_runs_summary_field_values(tmp_path):
    client, services = make_client(tmp_path)
    run_geo(services, "cur")
    response = client.get("/api/runs")
    assert response.status_code == 200
    body = response.json()
    assert len(body) == 1
    summary = body[0]
    assert summary["id"] == "cur"
    assert summary["suite_name"] == "geo"
    assert summary["status"] == "completed"
    assert summary["case_count"] == 2
    assert summary["pass_rate"] == 0.5
    assert "target" in summary
    assert "started_at" in summary
    assert "finished_at" in summary


# REQ: R-API-02
def test_runs_limit_zero_is_400(tmp_path):
    client, services = make_client(tmp_path)
    run_geo(services, "a")
    response = client.get("/api/runs", params={"limit": 0})
    assert response.status_code == 400
    assert "detail" in response.json()


# REQ: R-API-02
def test_runs_negative_limit_is_400(tmp_path):
    client, _ = make_client(tmp_path)
    response = client.get("/api/runs", params={"limit": -1})
    assert response.status_code == 400
    assert "detail" in response.json()


# REQ: R-API-03
def test_run_detail_full_body_fields(tmp_path):
    client, services = make_client(tmp_path)
    run_geo(services, "cur")
    response = client.get("/api/runs/cur")
    assert response.status_code == 200
    body = response.json()
    assert body["id"] == "cur"
    assert body["suite_name"] == "geo"
    assert body["status"] == "completed"
    assert body["pass_rate"] == 0.5
    assert isinstance(body["case_results"], list)


# REQ: R-API-03
def test_run_detail_case_order_and_result_fields(tmp_path):
    client, services = make_client(tmp_path)
    run_geo(services, "cur")
    response = client.get("/api/runs/cur")
    assert response.status_code == 200
    cases = response.json()["case_results"]
    assert [case["case_id"] for case in cases] == ["france", "spain"]
    france, spain = cases
    assert "output" in france
    assert "Paris is the capital" in str(france["output"])
    assert france["passed"] is True
    assert spain["passed"] is False
    assert isinstance(france["results"], list)
    assert isinstance(spain["results"], list)


# REQ: R-API-03
def test_run_detail_after_improvement_shows_full_pass(tmp_path):
    client, services = make_client(tmp_path)
    run_geo(services, "bad", expected_spain="Paris")
    response = client.get("/api/runs/bad")
    assert response.status_code == 200
    body = response.json()
    assert body["pass_rate"] == 1.0
    assert all(case["passed"] is True for case in body["case_results"])


# REQ: R-API-03
def test_run_detail_unknown_id_is_404_with_id_in_detail(tmp_path):
    client, _ = make_client(tmp_path)
    response = client.get("/api/runs/does-not-exist")
    assert response.status_code == 404
    detail = response.json()["detail"]
    assert "does-not-exist" in detail


# REQ: R-API-04
def test_suites_sorted_and_distinct(tmp_path):
    client, services = make_client(tmp_path)
    run_geo(services, "z1", suite_name="zeta")
    run_geo(services, "a1", suite_name="alpha")
    run_geo(services, "a2", suite_name="alpha")
    run_geo(services, "g1", suite_name="geo")
    response = client.get("/api/suites")
    assert response.status_code == 200
    assert response.json() == ["alpha", "geo", "zeta"]


# REQ: R-API-04
def test_suites_empty_when_nothing_stored(tmp_path):
    client, _ = make_client(tmp_path)
    response = client.get("/api/suites")
    assert response.status_code == 200
    assert response.json() == []


# REQ: R-API-04
def test_trend_oldest_first_with_pass_rates(tmp_path):
    client, services = make_client(tmp_path)
    run_geo(services, "base", expected_spain="Paris")
    run_geo(services, "cur")
    response = client.get("/api/trend", params={"suite": "geo"})
    assert response.status_code == 200
    body = response.json()
    assert [point["id"] for point in body] == ["base", "cur"]
    assert [point["pass_rate"] for point in body] == [1.0, 0.5]
    assert all("started_at" in point for point in body)


# REQ: R-API-04
def test_trend_excludes_other_suites(tmp_path):
    client, services = make_client(tmp_path)
    run_geo(services, "base", expected_spain="Paris")
    run_geo(services, "o1", suite_name="other")
    run_geo(services, "cur")
    response = client.get("/api/trend", params={"suite": "geo"})
    assert response.status_code == 200
    assert [point["id"] for point in response.json()] == ["base", "cur"]


# REQ: R-API-04
def test_trend_limit_keeps_all_when_limit_is_large(tmp_path):
    client, services = make_client(tmp_path)
    run_geo(services, "base", expected_spain="Paris")
    run_geo(services, "cur")
    response = client.get("/api/trend", params={"suite": "geo", "limit": 50})
    assert response.status_code == 200
    assert [point["id"] for point in response.json()] == ["base", "cur"]


# REQ: R-API-04
def test_trend_missing_suite_is_422(tmp_path):
    client, services = make_client(tmp_path)
    run_geo(services, "a")
    response = client.get("/api/trend")
    assert response.status_code == 422


# REQ: R-API-05
def test_compare_identical_runs_pass(tmp_path):
    client, services = make_client(tmp_path)
    run_geo(services, "base")
    run_geo(services, "cur")
    response = client.get("/api/compare", params={"baseline": "base", "current": "cur"})
    assert response.status_code == 200
    body = response.json()
    assert body["baseline_id"] == "base"
    assert body["current_id"] == "cur"
    assert body["passed"] is True
    assert body["pass_rate_delta"] == 0.0
    assert body["cases"]["spain"] == "unchanged"
    assert body["cases"]["france"] == "unchanged"


# REQ: R-API-05
def test_compare_regression_fails_and_marks_case_regressed(tmp_path):
    client, services = make_client(tmp_path)
    run_geo(services, "base", expected_spain="Paris")
    run_geo(services, "cur")
    response = client.get("/api/compare", params={"baseline": "base", "current": "cur"})
    assert response.status_code == 200
    body = response.json()
    assert body["passed"] is False
    assert body["pass_rate_baseline"] == 1.0
    assert body["pass_rate_current"] == 0.5
    assert body["pass_rate_delta"] == -0.5
    assert body["cases"]["spain"] == "regressed"
    assert body["cases"]["france"] == "unchanged"
    assert isinstance(body["evaluators"], list)


# REQ: R-API-05
def test_compare_improvement_passes_and_marks_case_fixed(tmp_path):
    client, services = make_client(tmp_path)
    run_geo(services, "base")
    run_geo(services, "cur", expected_spain="Paris")
    response = client.get("/api/compare", params={"baseline": "base", "current": "cur"})
    assert response.status_code == 200
    body = response.json()
    assert body["passed"] is True
    assert body["pass_rate_delta"] == 0.5
    assert body["cases"]["spain"] == "fixed"


# REQ: R-API-05
def test_compare_tolerance_one_lets_regression_pass(tmp_path):
    client, services = make_client(tmp_path)
    run_geo(services, "base", expected_spain="Paris")
    run_geo(services, "cur")
    response = client.get(
        "/api/compare",
        params={"baseline": "base", "current": "cur", "tolerance": 1.0},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["passed"] is True
    assert body["cases"]["spain"] == "regressed"


# REQ: R-API-05
def test_compare_strict_cases_with_tolerance_one_fails(tmp_path):
    client, services = make_client(tmp_path)
    run_geo(services, "base", expected_spain="Paris")
    run_geo(services, "cur")
    response = client.get(
        "/api/compare",
        params={
            "baseline": "base",
            "current": "cur",
            "tolerance": 1.0,
            "strict_cases": "true",
        },
    )
    assert response.status_code == 200
    assert response.json()["passed"] is False


# REQ: R-API-05
def test_compare_unknown_baseline_is_404(tmp_path):
    client, services = make_client(tmp_path)
    run_geo(services, "cur")
    response = client.get("/api/compare", params={"baseline": "nope", "current": "cur"})
    assert response.status_code == 404
    assert "detail" in response.json()


# REQ: R-API-05
def test_compare_unknown_current_is_404(tmp_path):
    client, services = make_client(tmp_path)
    run_geo(services, "base")
    response = client.get("/api/compare", params={"baseline": "base", "current": "nope"})
    assert response.status_code == 404
    assert "detail" in response.json()
