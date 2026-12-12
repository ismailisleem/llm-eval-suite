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


# REQ: R-API-02
def test_runs_empty(tmp_path):
    client, _ = make_client(tmp_path)
    response = client.get("/api/runs")
    assert response.status_code == 200
    assert response.json() == []


# REQ: R-API-02
def test_runs_newest_first_with_fields(tmp_path):
    client, services = make_client(tmp_path)
    for rid in ("r1", "r2", "r3"):
        run_geo(services, rid)
    body = client.get("/api/runs").json()
    assert [r["id"] for r in body] == ["r3", "r2", "r1"]
    first = body[0]
    assert first["pass_rate"] == 0.5
    assert first["case_count"] == 2
    assert first["status"] == "completed"
    assert first["suite_name"] == "geo"


# REQ: R-API-02
def test_runs_suite_filter_and_limit(tmp_path):
    client, services = make_client(tmp_path)
    run_geo(services, "a1")
    run_geo(services, "a2")
    run_geo(services, "b1", suite_name="other")
    filtered = client.get("/api/runs?suite=geo").json()
    assert [r["id"] for r in filtered] == ["a2", "a1"]
    limited = client.get("/api/runs?suite=geo&limit=1").json()
    assert [r["id"] for r in limited] == ["a2"]
    assert client.get("/api/runs?suite=missing").json() == []


# REQ: R-API-02
def test_runs_invalid_limit(tmp_path):
    client, _ = make_client(tmp_path)
    assert client.get("/api/runs?limit=0").status_code == 400


# REQ: R-API-03
def test_run_detail(tmp_path):
    client, services = make_client(tmp_path)
    run_geo(services, "r1")
    response = client.get("/api/runs/r1")
    assert response.status_code == 200
    body = response.json()
    assert body["id"] == "r1"
    assert body["status"] == "completed"
    assert body["pass_rate"] == 0.5
    assert [c["case_id"] for c in body["case_results"]] == ["france", "spain"]
    assert [c["passed"] for c in body["case_results"]] == [True, False]


# REQ: R-API-03
def test_run_detail_unknown_id(tmp_path):
    client, _ = make_client(tmp_path)
    response = client.get("/api/runs/ghost")
    assert response.status_code == 404
    assert "ghost" in response.json()["detail"]


# REQ: R-API-04
def test_suites_sorted_and_distinct(tmp_path):
    client, services = make_client(tmp_path)
    assert client.get("/api/suites").json() == []
    run_geo(services, "r1", suite_name="zeta")
    run_geo(services, "r2", suite_name="alpha")
    run_geo(services, "r3", suite_name="zeta")
    assert client.get("/api/suites").json() == ["alpha", "zeta"]


# REQ: R-API-04
def test_trend_oldest_first(tmp_path):
    client, services = make_client(tmp_path)
    run_geo(services, "t1")
    run_geo(services, "t2", expected_spain="Paris")
    body = client.get("/api/trend?suite=geo").json()
    assert [p["id"] for p in body] == ["t1", "t2"]
    assert [p["pass_rate"] for p in body] == [0.5, 1.0]


# REQ: R-API-04
def test_trend_requires_suite(tmp_path):
    client, _ = make_client(tmp_path)
    assert client.get("/api/trend").status_code == 422


# REQ: R-API-05
def test_compare_identical_runs_pass(tmp_path):
    client, services = make_client(tmp_path)
    run_geo(services, "a")
    run_geo(services, "b")
    body = client.get("/api/compare?baseline=a&current=b").json()
    assert body["passed"] is True
    assert body["pass_rate_delta"] == 0.0
    assert body["baseline_id"] == "a" and body["current_id"] == "b"


# REQ: R-API-05
def test_compare_regression(tmp_path):
    client, services = make_client(tmp_path)
    run_geo(services, "base", expected_spain="Paris")
    run_geo(services, "cur")
    body = client.get("/api/compare?baseline=base&current=cur").json()
    assert body["passed"] is False
    assert body["cases"]["spain"] == "regressed"
    assert body["pass_rate_baseline"] == 1.0
    assert body["pass_rate_current"] == 0.5


# REQ: R-API-05
def test_compare_improvement(tmp_path):
    client, services = make_client(tmp_path)
    run_geo(services, "base")
    run_geo(services, "cur", expected_spain="Paris")
    body = client.get("/api/compare?baseline=base&current=cur").json()
    assert body["passed"] is True
    assert body["cases"]["spain"] == "fixed"


# REQ: R-API-05
def test_compare_tolerance_and_strict_cases(tmp_path):
    client, services = make_client(tmp_path)
    run_geo(services, "base", expected_spain="Paris")
    run_geo(services, "cur")
    lenient = client.get("/api/compare?baseline=base&current=cur&tolerance=1.0").json()
    assert lenient["passed"] is True
    strict = client.get(
        "/api/compare?baseline=base&current=cur&tolerance=1.0&strict_cases=true"
    ).json()
    assert strict["passed"] is False


# REQ: R-API-05
def test_compare_unknown_run(tmp_path):
    client, services = make_client(tmp_path)
    run_geo(services, "a")
    assert client.get("/api/compare?baseline=a&current=ghost").status_code == 404
