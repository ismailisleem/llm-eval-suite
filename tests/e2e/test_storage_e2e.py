import sqlite3
from datetime import UTC, datetime, timedelta

import pytest

from llm_eval_suite.core.errors import StorageError
from llm_eval_suite.core.models import CaseResult, EvalResult, Run, RunStatus, TargetOutput
from llm_eval_suite.storage.sqlite import SqliteStorage


# Helper to build a Run
def make_run(run_id, suite="s", minutes=0, passed=True, case_count=1):
    start = datetime(2026, 1, 1, tzinfo=UTC) + timedelta(minutes=minutes)
    cases = [
        CaseResult(
            case_id=f"c{i}",
            output=TargetOutput(text="out"),
            results=[
                EvalResult(evaluator="e", score=1.0 if passed else 0.0, passed=passed, reason="r")
            ],
        )
        for i in range(case_count)
    ]
    return Run(
        id=run_id,
        suite_name=suite,
        target="t",
        status=RunStatus.COMPLETED,
        started_at=start,
        finished_at=start + timedelta(seconds=5),
        case_results=cases,
    )


# REQ: R-STO-01
def test_get_run_returns_saved_run(tmp_path):
    storage = SqliteStorage(str(tmp_path / "results.db"))
    run_id = "r1"
    run = make_run(run_id)
    storage.save_run(run)
    retrieved_run = storage.get_run(run_id)
    assert run == retrieved_run


def test_get_run_returns_none_for_unknown_id(tmp_path):
    storage = SqliteStorage(str(tmp_path / "results.db"))
    assert storage.get_run("unknown_id") is None


# REQ: R-STO-02
def test_saving_run_with_existing_id_replaces_it(tmp_path):
    storage = SqliteStorage(str(tmp_path / "results.db"))
    run_id = "r1"
    initial_run = make_run(run_id)
    storage.save_run(initial_run)
    updated_run = make_run(run_id, passed=False)
    storage.save_run(updated_run)
    retrieved_run = storage.get_run(run_id)
    assert retrieved_run == updated_run


# REQ: R-STO-03
def test_list_runs_returns_newest_first(tmp_path):
    storage = SqliteStorage(str(tmp_path / "results.db"))
    run1 = make_run("r1", minutes=1)
    run2 = make_run("r2", minutes=2)
    storage.save_run(run1)
    storage.save_run(run2)
    runs = storage.list_runs()
    assert runs[0].id == "r2"
    assert runs[1].id == "r1"


def test_list_runs_respects_suite_filter_and_limit(tmp_path):
    storage = SqliteStorage(str(tmp_path / "results.db"))
    suite1 = "suite1"
    suite2 = "suite2"
    run1 = make_run("r1", suite=suite1)
    run2 = make_run("r2", suite=suite1)
    run3 = make_run("r3", suite=suite2)
    storage.save_run(run1)
    storage.save_run(run2)
    storage.save_run(run3)
    runs = storage.list_runs(suite_name=suite1, limit=1)
    assert len(runs) == 1
    assert runs[0].id == "r2"


# REQ: R-STO-04
def test_data_persists_across_storage_instances(tmp_path):
    storage1 = SqliteStorage(str(tmp_path / "results.db"))
    run = make_run("r1")
    storage1.save_run(run)
    storage2 = SqliteStorage(str(tmp_path / "results.db"))
    retrieved_run = storage2.get_run("r1")
    assert retrieved_run == run


def test_memory_storage_works_within_one_instance(tmp_path):
    storage = SqliteStorage(":memory:")
    run = make_run("r1")
    storage.save_run(run)
    retrieved_run = storage.get_run("r1")
    assert retrieved_run == run


# REQ: R-STO-05
def test_runs_with_many_cases_and_unicode_roundtrip_correctly(tmp_path):
    storage = SqliteStorage(str(tmp_path / "results.db"))
    run = make_run("r1", case_count=200)
    run.target = "عربي 😊"
    storage.save_run(run)
    retrieved_run = storage.get_run("r1")
    assert retrieved_run == run


def test_unicode_and_emoji_in_run_data(tmp_path):
    storage = SqliteStorage(str(tmp_path / "results.db"))
    run = make_run("r1")
    run.target = "Hello 🌍"
    storage.save_run(run)
    retrieved_run = storage.get_run("r1")
    assert retrieved_run.target == "Hello 🌍"


# REQ: R-STO-06
def test_corrupted_row_raises_storage_error(tmp_path):
    storage = SqliteStorage(str(tmp_path / "results.db"))
    run = make_run("r1")
    storage.save_run(run)
    with sqlite3.connect(str(tmp_path / "results.db")) as conn:
        conn.execute("UPDATE runs SET data = '{bad' WHERE id = 'r1'")
    with pytest.raises(StorageError):
        storage.get_run("r1")


def test_non_writable_path_raises_storage_error(tmp_path):
    non_writable_path = tmp_path / "readonly.db"
    non_writable_path.touch()  # Create the file before setting permissions
    non_writable_path.chmod(0o444)  # Set the file to read-only
    with pytest.raises(StorageError):
        SqliteStorage(str(non_writable_path))


# REQ: R-STO-07
def test_two_instances_on_same_file_see_each_others_runs(tmp_path):
    path = str(tmp_path / "shared.db")
    first = SqliteStorage(path)
    second = SqliteStorage(path)
    first.save_run(make_run("r1"))
    second.save_run(make_run("r2", minutes=5))
    assert second.get_run("r1") is not None
    assert first.get_run("r2") is not None
    assert [r.id for r in first.list_runs()] == ["r2", "r1"]


# REQ: R-STO-07
def test_second_instance_overwrite_is_visible_to_first(tmp_path):
    path = str(tmp_path / "shared.db")
    first = SqliteStorage(path)
    second = SqliteStorage(path)
    first.save_run(make_run("r1", passed=True))
    second.save_run(make_run("r1", passed=False))
    loaded = first.get_run("r1")
    assert loaded is not None and loaded.pass_rate() == 0.0
