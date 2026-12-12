"""SQLite storage backend (stdlib sqlite3; one row per run, full run kept as JSON)."""

import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from pydantic import ValidationError

from llm_eval_suite.core.errors import StorageError
from llm_eval_suite.core.models import Run

SCHEMA_VERSION = 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    suite_name TEXT NOT NULL,
    target TEXT NOT NULL,
    status TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    pass_rate REAL NOT NULL,
    data TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_runs_suite ON runs (suite_name, started_at);
"""


class SqliteStorage:
    """Persist runs in a SQLite file. Saving a run with an existing id replaces it."""

    def __init__(self, path: str | Path = "./.les/results.db") -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).expanduser().parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._memory = (
            sqlite3.connect(":memory:", check_same_thread=False)
            if self.path == ":memory:"
            else None
        )
        self._migrate()

    def close(self) -> None:
        """Release the in-memory connection (file-backed storage opens one per call)."""
        if self._memory is not None:
            with self._lock:
                self._memory.close()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Yield a connection; commit on success, roll back on error."""
        if self._memory is not None:
            with self._lock, self._memory as conn:
                yield conn
            return
        conn = sqlite3.connect(str(Path(self.path).expanduser()))
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _migrate(self) -> None:
        try:
            with self._connect() as conn:
                conn.executescript(_SCHEMA)
                conn.execute(
                    "INSERT OR IGNORE INTO meta (key, value) VALUES ('schema_version', ?)",
                    (str(SCHEMA_VERSION),),
                )
        except sqlite3.Error as exc:
            raise StorageError(f"Cannot open database '{self.path}': {exc}") from exc

    def save_run(self, run: Run) -> None:
        row = (
            run.id,
            run.suite_name,
            run.target,
            run.status.value,
            run.started_at.isoformat() if run.started_at else None,
            run.finished_at.isoformat() if run.finished_at else None,
            run.pass_rate(),
            run.model_dump_json(),
        )
        try:
            with self._connect() as conn:
                conn.execute(
                    "INSERT OR REPLACE INTO runs (id, suite_name, target, status, started_at,"
                    " finished_at, pass_rate, data) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    row,
                )
        except sqlite3.Error as exc:
            raise StorageError(f"Cannot save run '{run.id}': {exc}") from exc

    def get_run(self, run_id: str) -> Run | None:
        rows = self._query("SELECT data FROM runs WHERE id = ?", (run_id,))
        return self._decode(rows[0][0]) if rows else None

    def list_runs(self, suite_name: str | None = None, limit: int = 50) -> list[Run]:
        """Newest first (by start time, then id), optionally for one suite."""
        order = " ORDER BY started_at IS NULL, started_at DESC, id DESC LIMIT ?"
        if suite_name is None:
            rows = self._query("SELECT data FROM runs" + order, (limit,))
        else:
            sql = "SELECT data FROM runs WHERE suite_name = ?" + order
            rows = self._query(sql, (suite_name, limit))
        return [self._decode(row[0]) for row in rows]

    def _query(self, sql: str, params: tuple[object, ...]) -> list[tuple[str]]:
        try:
            with self._connect() as conn:
                return conn.execute(sql, params).fetchall()
        except sqlite3.Error as exc:
            raise StorageError(f"Database query failed: {exc}") from exc

    @staticmethod
    def _decode(data: str) -> Run:
        try:
            return Run.model_validate_json(data)
        except ValidationError as exc:
            raise StorageError(f"Stored run is corrupt: {exc.error_count()} errors") from exc
