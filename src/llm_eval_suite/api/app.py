"""FastAPI app factory. Extra routers come from the ``routers`` plugin group."""

from typing import Annotated, Any

from fastapi import APIRouter, FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse

from llm_eval_suite import __version__
from llm_eval_suite.core.errors import LLMEvalError
from llm_eval_suite.core.models import Run
from llm_eval_suite.core.registry import registry
from llm_eval_suite.services.app import Services, compare_stored_runs
from llm_eval_suite.services.compare import parse_tolerances


def run_summary(run: Run) -> dict[str, Any]:
    """Compact, JSON-friendly view of a run (no case details)."""
    return {
        "id": run.id,
        "suite_name": run.suite_name,
        "target": run.target,
        "status": run.status.value,
        "started_at": run.started_at.isoformat() if run.started_at else None,
        "finished_at": run.finished_at.isoformat() if run.finished_at else None,
        "case_count": len(run.case_results),
        "pass_rate": run.pass_rate(),
    }


def core_router(services: Services) -> APIRouter:
    router = APIRouter(prefix="/api")

    @router.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @router.get("/runs")
    def list_runs(suite: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        if limit < 1:
            raise HTTPException(status_code=400, detail="limit must be >= 1")
        return [run_summary(r) for r in services.storage.list_runs(suite, limit)]

    @router.get("/runs/{run_id}")
    def get_run(run_id: str) -> dict[str, Any]:
        run = services.storage.get_run(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
        return run.model_dump(mode="json") | {"pass_rate": run.pass_rate()}

    @router.get("/suites")
    def list_suites() -> list[str]:
        return sorted({r.suite_name for r in services.storage.list_runs(None, 100000)})

    @router.get("/trend")
    def trend(suite: str, limit: int = 50) -> list[dict[str, Any]]:
        """Pass rate per run for one suite, oldest first (for charts)."""
        runs = services.storage.list_runs(suite, limit)
        return [
            {
                "id": r.id,
                "started_at": r.started_at.isoformat() if r.started_at else None,
                "pass_rate": r.pass_rate(),
            }
            for r in reversed(runs)
        ]

    @router.get("/compare")
    def compare(
        baseline: str,
        current: str,
        tolerance: float = 0.0,
        strict_cases: bool = False,
        evaluator_tolerance: Annotated[list[str] | None, Query()] = None,
        pass_rate_tolerance: Annotated[float | None, Query()] = None,
        min_pass_rate: Annotated[float | None, Query()] = None,
    ) -> dict[str, Any]:
        result = compare_stored_runs(
            services,
            baseline,
            current,
            tolerance,
            strict_cases,
            tolerances=parse_tolerances(evaluator_tolerance or []),
            pass_rate_tolerance=pass_rate_tolerance,
            min_pass_rate=min_pass_rate,
        )
        return result.model_dump(mode="json")

    return router


def create_app(services: Services) -> FastAPI:
    """Build the API app; plugin routers are callables ``(services) -> APIRouter``."""
    registry.discover()
    app = FastAPI(title="LLM Eval Suite", version=__version__)
    app.state.services = services

    @app.exception_handler(LLMEvalError)
    async def handle_error(request: Request, exc: LLMEvalError) -> JSONResponse:
        status = 404 if "not found" in str(exc).lower() else 400
        return JSONResponse(status_code=status, content={"detail": str(exc)})

    app.include_router(core_router(services))
    for name in registry.names("routers"):
        app.include_router(registry.get("routers", name)(services))
    return app
