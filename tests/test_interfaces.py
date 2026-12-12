from pathlib import Path
from typing import Any

from llm_eval_suite.core.models import Case, EvalResult, Run, TargetOutput
from llm_eval_suite.evaluators.base import EvalContext, Evaluator
from llm_eval_suite.ext.base import AuthProvider, NoAuth, Notifier, Scheduler
from llm_eval_suite.providers.base import EmbeddingProvider, Provider
from llm_eval_suite.reporting.base import Exporter
from llm_eval_suite.storage.base import StorageBackend

# Test that simple fake classes satisfy each Protocol via mypy-safe usage


# Provider protocol test
class FakeProvider:
    name: str = "fake"

    def generate(self, prompt: str, *, system: str | None = None, **params: Any) -> TargetOutput:
        return TargetOutput(content="fake output", latency=0.0)


provider: Provider = FakeProvider()


# EmbeddingProvider protocol test
class FakeEmbeddingProvider:
    name: str = "fake_embedding"

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[0.0] * 10 for _ in texts]


embedding_provider: EmbeddingProvider = FakeEmbeddingProvider()


# Evaluator protocol test
class FakeEvaluator:
    name: str = "fake_evaluator"

    def evaluate(self, case: Case, output: TargetOutput, ctx: EvalContext) -> EvalResult:
        return EvalResult(passed=True, score=1.0, feedback="fake feedback")


evaluator: Evaluator = FakeEvaluator()


# StorageBackend protocol test
class FakeStorageBackend:
    def save_run(self, run: Run) -> None:
        pass

    def get_run(self, run_id: str) -> Run | None:
        return None

    def list_runs(self, suite_name: str | None = None, limit: int = 50) -> list[Run]:
        return []


storage_backend: StorageBackend = FakeStorageBackend()


# Exporter protocol test
class FakeExporter:
    name: str = "fake_exporter"

    def export(self, run: Run, dest: Path) -> Path:
        return Path(".")


exporter: Exporter = FakeExporter()

# AuthProvider protocol test
auth_provider: AuthProvider = NoAuth()


# Notifier protocol test
class FakeNotifier:
    def notify(self, event: str, payload: dict[str, Any]) -> None:
        pass


notifier: Notifier = FakeNotifier()


# Scheduler protocol test
class FakeScheduler:
    def schedule(self, suite_name: str, cron: str) -> None:
        pass


scheduler: Scheduler = FakeScheduler()

# Test NoAuth().authenticate(None) == "local"
assert NoAuth().authenticate(None) == "local"
