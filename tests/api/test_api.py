from pathlib import Path

import pytest
from fastapi import APIRouter
from fastapi.testclient import TestClient

from llm_eval_suite.api import create_app
from llm_eval_suite.core.config import config_from_dict
from llm_eval_suite.core.models import Case, EvaluatorSpec, Suite
from llm_eval_suite.core.registry import registry
from llm_eval_suite.services.app import Services, execute_suite, open_services


def make_services(tmp_path: Path, answer: str = "Paris is the capital") -> Services:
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


def make_suite(name: str = "geo") -> Suite:
    return Suite(
        name=name,
        cases=[
            Case(id="france", input="q1", expected="Paris"),
            Case(id="spain", input="q2", expected="Madrid"),
        ],
        evaluators=[EvaluatorSpec(type="contains")],
    )


def run(services: Services, run_id: str, suite: str = "geo") -> None:
    execute_suite(services, make_suite(suite), target=None, run_id=run_id)


@pytest.fixture
def services(tmp_path: Path) -> Services:
    return make_services(tmp_path)


@pytest.fixture
def client(services: Services) -> TestClient:
    return TestClient(create_app(services))


def test_health(client: TestClient) -> None:
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert body["version"]


def test_runs_empty(client: TestClient) -> None:
    assert client.get("/api/runs").json() == []
    assert client.get("/api/suites").json() == []


def test_runs_list_newest_first_with_filter_and_limit(
    client: TestClient, services: Services
) -> None:
    run(services, "r1")
    run(services, "r2")
    run(services, "r3", suite="other")
    ids = [r["id"] for r in client.get("/api/runs").json()]
    assert ids[0] == "r3" and set(ids) == {"r1", "r2", "r3"}
    assert [r["id"] for r in client.get("/api/runs?suite=geo&limit=1").json()] == ["r2"]
    assert client.get("/api/suites").json() == ["geo", "other"]


def test_run_summary_fields(client: TestClient, services: Services) -> None:
    run(services, "r1")
    item = client.get("/api/runs").json()[0]
    assert item["pass_rate"] == 0.5
    assert item["case_count"] == 2
    assert item["status"] == "completed"
    assert item["suite_name"] == "geo"


def test_run_detail_and_not_found(client: TestClient, services: Services) -> None:
    run(services, "r1")
    detail = client.get("/api/runs/r1").json()
    assert detail["id"] == "r1"
    assert [c["case_id"] for c in detail["case_results"]] == ["france", "spain"]
    assert detail["pass_rate"] == 0.5
    missing = client.get("/api/runs/nope")
    assert missing.status_code == 404
    assert "nope" in missing.json()["detail"]


def test_invalid_limit_is_400(client: TestClient) -> None:
    assert client.get("/api/runs?limit=0").status_code == 400


def test_trend_oldest_first(client: TestClient, services: Services) -> None:
    run(services, "r1")
    run(services, "r2")
    points = client.get("/api/trend?suite=geo").json()
    assert [p["id"] for p in points] == ["r1", "r2"]
    assert all(p["pass_rate"] == 0.5 for p in points)
    assert client.get("/api/trend").status_code == 422


def test_compare_same_and_unknown(client: TestClient, services: Services) -> None:
    run(services, "a")
    run(services, "b")
    body = client.get("/api/compare?baseline=a&current=b").json()
    assert body["passed"] is True
    missing = client.get("/api/compare?baseline=a&current=zzz")
    assert missing.status_code == 404


def test_compare_detects_regression(tmp_path: Path) -> None:
    services = make_services(tmp_path)
    run(services, "a")
    bad = Suite(
        name="geo",
        cases=[Case(id="france", input="q1", expected="Berlin")],
        evaluators=[EvaluatorSpec(type="contains")],
    )
    execute_suite(services, bad, target=None, run_id="b")
    body = TestClient(create_app(services)).get("/api/compare?baseline=a&current=b").json()
    assert body["passed"] is False


def test_router_plugin_is_mounted(services: Services) -> None:
    def extra(svc: Services) -> APIRouter:
        router = APIRouter()

        @router.get("/api/extra")
        def extra_endpoint() -> dict[str, int]:
            return {"runs": len(svc.storage.list_runs(None, 10))}

        return router

    registry.register("routers", "extra-test", extra)
    try:
        client = TestClient(create_app(services))
        assert client.get("/api/extra").json() == {"runs": 0}
    finally:
        registry._items["routers"].pop("extra-test", None)
