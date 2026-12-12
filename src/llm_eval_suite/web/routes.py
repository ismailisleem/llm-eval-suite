"""Dashboard pages: runs list with trend, run detail with case drill-down, compare."""

from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from llm_eval_suite.core.errors import LLMEvalError
from llm_eval_suite.services.app import Services, compare_stored_runs, get_run_or_fail

_templates = Jinja2Templates(directory=str(Path(__file__).parent / "templates"))


def _pct(value: float | None) -> str:
    return "-" if value is None else f"{round(value * 100)}%"


_templates.env.filters["pct"] = _pct


def dashboard_router(services: Services) -> APIRouter:
    """Router factory used by the ``routers`` plugin group."""
    router = APIRouter()

    def render(request: Request, name: str, status: int = 200, **ctx: object) -> HTMLResponse:
        return _templates.TemplateResponse(request, name, ctx, status_code=status)

    def error(request: Request, exc: LLMEvalError) -> HTMLResponse:
        status = 404 if "not found" in str(exc).lower() else 400
        return render(request, "error.html", status, message=str(exc))

    @router.get("/", response_class=HTMLResponse)
    def index(request: Request, suite: str | None = None) -> HTMLResponse:
        all_runs = services.storage.list_runs(None, 1000)
        suites = sorted({r.suite_name for r in all_runs})
        runs = [r for r in all_runs if suite is None or r.suite_name == suite][:100]
        trend_suite = suite or (suites[0] if suites else None)
        trend = [
            {"id": r.id, "rate": round(r.pass_rate() * 100, 1)}
            for r in reversed([r for r in all_runs if r.suite_name == trend_suite][:50])
        ]
        return render(
            request,
            "index.html",
            runs=runs,
            suites=suites,
            selected=suite,
            trend=trend,
            trend_suite=trend_suite,
        )

    @router.get("/runs/{run_id}", response_class=HTMLResponse)
    def run_page(request: Request, run_id: str, show: str = "failed") -> HTMLResponse:
        try:
            run = get_run_or_fail(services, run_id)
        except LLMEvalError as exc:
            return error(request, exc)
        cases = [c for c in run.case_results if show == "all" or not c.passed]
        return render(request, "run.html", run=run, cases=cases, show=show)

    @router.get("/compare", response_class=HTMLResponse)
    def compare_page(
        request: Request,
        baseline: str | None = None,
        current: str | None = None,
        tolerance: float = 0.0,
    ) -> HTMLResponse:
        runs = services.storage.list_runs(None, 200)
        result = None
        if baseline and current:
            try:
                result = compare_stored_runs(services, baseline, current, tolerance)
            except LLMEvalError as exc:
                return error(request, exc)
        return render(
            request,
            "compare.html",
            runs=runs,
            baseline=baseline,
            current=current,
            tolerance=tolerance,
            result=result,
        )

    return router
