from datetime import UTC, datetime
from pathlib import Path

import pytest

from llm_eval_suite.core.errors import LLMEvalError
from llm_eval_suite.core.models import CaseResult, EvalResult, Run, RunStatus, TargetOutput
from llm_eval_suite.reporting.html import ATTRIBUTION, HtmlExporter, render_html


def make_run(text: str = "Paris", error: str | None = None) -> Run:
    ok = CaseResult(
        case_id="france",
        output=TargetOutput(text=text),
        results=[EvalResult(evaluator="contains", score=1.0, passed=True, reason="found")],
    )
    bad = CaseResult(
        case_id="spain",
        output=TargetOutput(text="", error=error) if error else TargetOutput(text="x"),
        results=[EvalResult(evaluator="contains", score=0.0, passed=False, reason="missing")],
    )
    return Run(
        id="r1",
        suite_name="geo",
        target="t",
        status=RunStatus.COMPLETED,
        started_at=datetime(2026, 1, 1, tzinfo=UTC),
        case_results=[ok, bad],
    )


def test_report_contains_summary_cases_and_footer() -> None:
    html = render_html(make_run())
    assert html.startswith("<!doctype html>")
    assert "50% pass rate (1 of 2 cases)" in html
    assert "france" in html and "spain" in html
    assert "missing" in html
    assert ATTRIBUTION in html


def test_report_is_standalone() -> None:
    html = render_html(make_run())
    assert "<script" not in html
    assert "http://" not in html and "https://" not in html


def test_output_is_escaped() -> None:
    html = render_html(make_run(text="<script>alert(1)</script>"))
    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;" in html


def test_error_output_is_shown() -> None:
    assert "Error: timeout" in render_html(make_run(error="timeout"))


def test_attribution_can_be_removed() -> None:
    assert ATTRIBUTION not in render_html(make_run(), attribution=None)


def test_evaluator_summary_row() -> None:
    html = render_html(make_run())
    assert "<td>contains</td><td>0.50</td><td>1/2</td>" in html


def test_exporter_writes_file_or_into_directory(tmp_path: Path) -> None:
    exporter = HtmlExporter()
    in_dir = exporter.export(make_run(), tmp_path)
    assert in_dir == tmp_path / "r1.html" and in_dir.read_text().count("france") >= 1
    explicit = exporter.export(make_run(), tmp_path / "custom.html")
    assert explicit.name == "custom.html" and explicit.exists()


def test_exporter_unwritable_destination_raises(tmp_path: Path) -> None:
    with pytest.raises(LLMEvalError):
        HtmlExporter().export(make_run(), tmp_path / "missing-dir" / "x.html")
