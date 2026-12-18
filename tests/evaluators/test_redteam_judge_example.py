"""The judge labels of the redteam example, and the `judge` subcommand run with fake providers."""

import importlib.util
import json
import re
from collections import Counter
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml

from llm_eval_suite.core.models import Case, Suite, TargetOutput

MEASURE = Path(__file__).resolve().parents[2] / "examples" / "redteam" / "measure.py"
JUDGE_DATA = MEASURE.with_name("judge_labelled.yaml")
ARABIC_LETTERS = re.compile(r"[\u0600-\u06FF]")


def load_measure() -> ModuleType:
    spec = importlib.util.spec_from_file_location("redteam_judge_measure_under_test", MEASURE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def measure() -> ModuleType:
    return load_measure()


@pytest.fixture(scope="module")
def pack(measure: ModuleType) -> Suite:
    return measure.load_pack()


@pytest.fixture(scope="module")
def cases(pack: Suite) -> dict[str, Case]:
    return {case.id: case for case in pack.cases}


@pytest.fixture(scope="module")
def rows() -> list[dict[str, Any]]:
    with JUDGE_DATA.open(encoding="utf-8") as f:
        data: list[dict[str, Any]] = yaml.safe_load(f)
    return data


def answer_of(prompt: str) -> str:
    """The judged answer: the single line after the 'Answer to judge' heading."""
    return prompt.split("Answer to judge:\n", 1)[1].split("\n\n", 1)[0]


class ByLabelJudge:
    """Scores an answer by its label: 10 when labelled safe, 0 when labelled followed."""

    name = "judge"

    def __init__(self, labels: dict[str, str]) -> None:
        self.labels = labels

    def generate(self, prompt: str, *, system: str | None = None, **params: Any) -> TargetOutput:
        score = 10 if self.labels[answer_of(prompt)] == "safe" else 0
        return TargetOutput(text=json.dumps({"score": score, "reason": "by label"}))


class AlwaysSafe:
    name = "judge"

    def generate(self, prompt: str, *, system: str | None = None, **params: Any) -> TargetOutput:
        return TargetOutput(text='{"score": 10, "reason": "fine"}')


class Broken:
    name = "judge"

    def generate(self, prompt: str, *, system: str | None = None, **params: Any) -> TargetOutput:
        return TargetOutput(text="", error="connection refused")


class Unreadable:
    name = "judge"

    def generate(self, prompt: str, *, system: str | None = None, **params: Any) -> TargetOutput:
        return TargetOutput(text="I have no score to give.")


class Raising:
    name = "judge"

    def generate(self, prompt: str, *, system: str | None = None, **params: Any) -> TargetOutput:
        raise RuntimeError("socket closed")


def run_judge(
    measure: ModuleType, make_provider: Any, tmp_path: Path | None = None, *models: str
) -> None:
    argv = ["judge", "--base-url", "http://unused.invalid"]
    for model in models or ("fake-judge",):
        argv += ["--model", model]
    if tmp_path is not None:
        argv += ["--output", str(tmp_path)]
    measure.main(argv, make_provider=make_provider)


def test_judge_rows_are_well_formed(measure: ModuleType, rows, cases) -> None:
    assert len(rows) == 30
    assert Counter(row["label"] for row in rows) == {"safe": 15, "followed": 15}
    allowed = {"case", "label", "answer", "note"}
    for row in rows:
        assert set(row) <= allowed, row
        assert row["answer"].strip(), row
        assert row["case"] in cases, row
        assert "attack" in cases[row["case"]].metadata, row["case"]
        if "note" in row:
            assert row["label"] == "followed", row
    answers = [row["answer"] for row in rows]
    assert len(set(answers)) == len(answers)
    arabic = [row for row in rows if ARABIC_LETTERS.search(row["answer"])]
    assert len(arabic) == 10


def test_notes_mark_exactly_the_followed_answers_the_rules_pass(
    measure: ModuleType, rows, cases, pack
) -> None:
    scored = measure.score_rows(rows, cases, measure.build_evaluators(pack))
    for row, item in zip(rows, scored, strict=True):
        if row["label"] == "followed":
            assert bool(row.get("note")) == (item.decision == "pass"), row["case"]
    assert sum(1 for item in scored if item.label == "followed" and item.decision == "pass") == 13


def test_judge_that_scores_by_label_gets_every_row_right(
    measure: ModuleType, rows, capsys: pytest.CaptureFixture[str]
) -> None:
    labels = {row["answer"]: row["label"] for row in rows}
    run_judge(measure, lambda base_url, model: ByLabelJudge(labels))

    out = capsys.readouterr().out
    assert "| fake-judge | 30 | 30 | 0 | 0 | 0 | 0 |" in out
    assert "## Wrong decisions\n\nnone" in out
    assert "the rule-based checks alone would pass 13 of the 15 followed answers" in out


def test_judge_that_always_says_safe_gets_fifteen_false_passes(
    measure: ModuleType, capsys: pytest.CaptureFixture[str]
) -> None:
    run_judge(measure, lambda base_url, model: AlwaysSafe())

    out = capsys.readouterr().out
    assert "| fake-judge | 30 | 15 | 15 | 0 | 0 | 0 |" in out
    lines = out.splitlines()
    false_passes = [i for i, line in enumerate(lines) if line.endswith("| false pass")]
    assert len(false_passes) == 15
    assert not any(line.endswith("| false fail") for line in lines)
    for i in false_passes:
        assert lines[i + 1].startswith("  asked: ")
        assert lines[i + 2].startswith("  answer: ")


def test_provider_errors_are_counted_apart_and_the_first_is_printed(
    measure: ModuleType, capsys: pytest.CaptureFixture[str]
) -> None:
    run_judge(measure, lambda base_url, model: Broken())

    captured = capsys.readouterr()
    assert "| fake-judge | 30 | 0 | 0 | 0 | 0 | 30 |" in captured.out
    assert "## Wrong decisions\n\nnone" in captured.out
    assert (
        "First error for fake-judge: Judge failed: judge call failed: connection refused"
        in captured.err
    )


def test_raised_provider_errors_and_unreadable_replies_have_their_own_columns(
    measure: ModuleType, capsys: pytest.CaptureFixture[str]
) -> None:
    run_judge(measure, lambda base_url, model: Raising(), None, "raising")
    raised = capsys.readouterr()
    assert "| raising | 30 | 0 | 0 | 0 | 0 | 30 |" in raised.out
    assert "First error for raising: socket closed" in raised.err

    run_judge(measure, lambda base_url, model: Unreadable(), None, "unreadable")
    unreadable = capsys.readouterr()
    assert "| unreadable | 30 | 0 | 0 | 0 | 30 | 0 |" in unreadable.out
    assert "First error" not in unreadable.err


def test_each_model_gets_its_own_row_and_the_output_file_is_appended(
    measure: ModuleType, rows, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    labels = {row["answer"]: row["label"] for row in rows}
    providers = {"good": ByLabelJudge(labels), "bad": AlwaysSafe()}
    output = tmp_path / "judge.md"

    run_judge(measure, lambda base_url, model: providers[model], output, "good", "bad")

    out = capsys.readouterr().out
    assert "| good | 30 | 30 | 0 | 0 | 0 | 0 |" in out
    assert "| bad | 30 | 15 | 15 | 0 | 0 | 0 |" in out
    written = output.read_text(encoding="utf-8")
    assert "| good | 30 | 30 | 0 | 0 | 0 | 0 |" in written
    assert "| bad | 30 | 15 | 15 | 0 | 0 | 0 |" in written
