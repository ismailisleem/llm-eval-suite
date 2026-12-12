from pathlib import Path
from typing import Protocol

from llm_eval_suite.core.models import Run


class Exporter(Protocol):
    name: str

    def export(self, run: Run, dest: Path) -> Path: ...
