import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from llm_eval_suite.core.errors import StorageError
from llm_eval_suite.core.models import CaseResult, EvalResult, Run, RunStatus, TargetOutput
from llm_eval_suite.storage.sqlite import SqliteStorage


def make_run(run_id: str, suite: str = "s", minutes: int = 0, passed: bool = True) -> Run:
    start = datetime(2026, 1, 1, tzinfo=UTC) + timedelta(minutes=minutes)
    result = CaseResult(
        case_id="c1",
        output=TargetOutput(text="out"),
        results=[
            EvalResult(evaluator="e", score=1.0 if passed else 0.0, passed=passed, reason="r")
        ],
    )
    return Run(
        id=run_id,
        suite_name=suite,
        target="t",
        status=RunStatus.COMPLETED,
        started_at=start,
        finished_at=start + timedelta(seconds=5),
        case_results=[result],
    )


def test_save_and_get_roundtrip(tmp_path: Path):
    storage = SqliteStorage(tmp_path / "db.sqlite")
    run = make_run("r1")
    storage.save_run(run)
    assert storage.get_run("r1") == run


def test_get_unknown_returns_none(tmp_path: Path):
    assert SqliteStorage(tmp_path / "db.sqlite").get_run("nope") is None


def test_save_same_id_replaces(tmp_path: Path):
    storage = SqliteStorage(tmp_path / "db.sqlite")
    storage.save_run(make_run("r1", passed=True))
    storage.save_run(make_run("r1", passed=False))
    assert len(storage.list_runs()) == 1
    loaded = storage.get_run("r1")
    assert loaded is not None and loaded.pass_rate() == 0.0


def test_list_runs_newest_first_filter_and_limit(tmp_path: Path):
    storage = SqliteStorage(tmp_path / "db.sqlite")
    storage.save_run(make_run("old", "a", minutes=0))
    storage.save_run(make_run("new", "a", minutes=10))
    storage.save_run(make_run("other", "b", minutes=5))
    assert [r.id for r in storage.list_runs()] == ["new", "other", "old"]
    assert [r.id for r in storage.list_runs("a")] == ["new", "old"]
    assert [r.id for r in storage.list_runs(limit=1)] == ["new"]
    assert storage.list_runs("missing") == []


def test_data_persists_across_instances_and_creates_parent_dir(tmp_path: Path):
    path = tmp_path / "nested" / "dir" / "db.sqlite"
    SqliteStorage(path).save_run(make_run("r1"))
    assert SqliteStorage(path).get_run("r1") is not None


def test_in_memory_database(tmp_path: Path):
    storage = SqliteStorage(":memory:")
    storage.save_run(make_run("r1"))
    assert storage.get_run("r1") is not None


def test_schema_version_recorded(tmp_path: Path):
    path = tmp_path / "db.sqlite"
    SqliteStorage(path)
    with sqlite3.connect(path) as conn:
        row = conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
    assert row == ("1",)


def test_corrupt_stored_run_raises_storage_error(tmp_path: Path):
    path = tmp_path / "db.sqlite"
    storage = SqliteStorage(path)
    storage.save_run(make_run("r1"))
    with sqlite3.connect(path) as conn:
        conn.execute("UPDATE runs SET data='{bad' WHERE id='r1'")
    with pytest.raises(StorageError):
        storage.get_run("r1")


def test_unopenable_path_raises_storage_error(tmp_path: Path):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    with pytest.raises((StorageError, OSError)):
        SqliteStorage(blocker / "db.sqlite")


def test_close_releases_memory_connection_and_is_safe_for_files(tmp_path):
    memory = SqliteStorage(":memory:")
    memory.close()
    with pytest.raises(StorageError):
        memory.get_run("x")
    on_disk = SqliteStorage(tmp_path / "r.db")
    on_disk.close()
    assert on_disk.get_run("x") is None
