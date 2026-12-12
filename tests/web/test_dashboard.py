from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from llm_eval_suite.api import create_app
from llm_eval_suite.core.config import config_from_dict
from llm_eval_suite.core.models import Case, EvaluatorSpec, Suite
from llm_eval_suite.services.app import Services, execute_suite, open_services


def make_services(tmp_path: Path) -> Services:
    config = config_from_dict(
        {
            "providers": {"fake": {"type": "fake", "responses": ["Paris is the capital"]}},
            "models": {"target": {"provider": "fake", "model": "m"}},
            "defaults": {"target": "target"},
            "storage": {"type": "sqlite", "path": str(tmp_path / "r.db")},
            "runner": {"concurrency": 1, "timeout_s": 5, "retries": 0},
        }
    )
    return open_services(config)


def run(services: Services, run_id: str, spain: str = "Madrid", suite: str = "geo") -> None:
    s = Suite(
        name=suite,
        cases=[
            Case(id="france", input="q1", expected="Paris"),
            Case(id="spain", input="q2", expected=spain),
        ],
        evaluators=[EvaluatorSpec(type="contains")],
    )
    execute_suite(services, s, target=None, run_id=run_id)


@pytest.fixture
def services(tmp_path: Path) -> Services:
    return make_services(tmp_path)


@pytest.fixture
def client(services: Services) -> TestClient:
    return TestClient(create_app(services))


def test_index_empty_shows_hint(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "No runs yet" in response.text


def test_index_lists_runs_with_links_and_trend(client: TestClient, services: Services) -> None:
    run(services, "r1")
    run(services, "r2", spain="Paris")
    text = client.get("/").text
    assert 'href="/runs/r1"' in text and 'href="/runs/r2"' in text
    assert "50%" in text and "100%" in text
    assert "Pass rate trend: geo" in text


def test_index_suite_filter(client: TestClient, services: Services) -> None:
    run(services, "g1")
    run(services, "o1", suite="other")
    text = client.get("/?suite=other").text
    assert 'href="/runs/o1"' in text
    assert 'href="/runs/g1"' not in text


def test_run_page_shows_failures_by_default(client: TestClient, services: Services) -> None:
    run(services, "r1")
    text = client.get("/runs/r1").text
    assert "spain" in text and "FAIL" in text
    assert "france" not in text
    assert "france" in client.get("/runs/r1?show=all").text


def test_run_page_all_passed(client: TestClient, services: Services) -> None:
    run(services, "r1", spain="Paris")
    assert "All cases passed." in client.get("/runs/r1").text


def test_run_page_unknown_id_is_404_page(client: TestClient) -> None:
    response = client.get("/runs/ghost")
    assert response.status_code == 404
    assert "ghost" in response.text


def test_compare_form_without_selection(client: TestClient, services: Services) -> None:
    run(services, "r1")
    response = client.get("/compare")
    assert response.status_code == 200
    assert "<form" in response.text and "REGRESSION" not in response.text


def test_compare_shows_regression_and_ok(client: TestClient, services: Services) -> None:
    run(services, "base", spain="Paris")
    run(services, "cur")
    bad = client.get("/compare?baseline=base&current=cur").text
    assert "REGRESSION" in bad and "spain" in bad and "regressed" in bad
    ok = client.get("/compare?baseline=base&current=base").text
    assert "No regression" in ok


def test_compare_tolerance_and_unknown(client: TestClient, services: Services) -> None:
    run(services, "base", spain="Paris")
    run(services, "cur")
    assert "No regression" in client.get("/compare?baseline=base&current=cur&tolerance=1").text
    assert client.get("/compare?baseline=base&current=ghost").status_code == 404
