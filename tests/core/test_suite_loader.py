from pathlib import Path

import pytest

from llm_eval_suite.core.errors import SuiteError
from llm_eval_suite.core.models import EvaluatorSpec
from llm_eval_suite.core.suite_loader import import_cases, load_suite

YAML = """
name: demo
description: d
cases:
  - {id: a, input: "hi", expected: "hello"}
  - {id: b, input: "bye", context: ["c1"], tags: [t]}
evaluators:
  - {type: contains}
"""
EVALS = [EvaluatorSpec(type="contains")]


def write(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_load_yaml_suite(tmp_path):
    suite = load_suite(write(tmp_path, "s.yaml", YAML))
    assert suite.name == "demo"
    assert [c.id for c in suite.cases] == ["a", "b"]
    assert suite.cases[1].context == ["c1"]
    assert suite.evaluators[0].type == "contains"


def test_overrides_win_over_file(tmp_path):
    suite = load_suite(write(tmp_path, "s.yml", YAML), overrides={"target": "qwen"})
    assert suite.target == "qwen"


def test_yaml_errors_are_suite_errors(tmp_path):
    with pytest.raises(SuiteError, match="invalid YAML"):
        load_suite(write(tmp_path, "s.yaml", "a: [unclosed"))
    with pytest.raises(SuiteError, match="top level"):
        load_suite(write(tmp_path, "s.yaml", "- 1\n- 2"))
    with pytest.raises(SuiteError, match="cases"):
        load_suite(write(tmp_path, "s.yaml", "name: x\nevaluators: []"))
    with pytest.raises(SuiteError, match="cannot read"):
        load_suite(tmp_path / "missing.yaml")


def test_duplicate_case_ids_rejected(tmp_path):
    text = YAML.replace("id: b", "id: a")
    with pytest.raises(SuiteError, match="unique"):
        load_suite(write(tmp_path, "s.yaml", text))


def test_unsupported_extension(tmp_path):
    with pytest.raises(SuiteError, match="unsupported"):
        load_suite(write(tmp_path, "s.txt", "x"))


def test_csv_import_with_lists_and_auto_ids(tmp_path):
    path = write(
        tmp_path,
        "cases.csv",
        "id,input,expected,context,tags\n"
        "q1,What?,Answer,ctx1|ctx2,a|b\n"
        ',Second,,"[""x"", ""y""]",\n',
    )
    cases = import_cases(path)
    assert [c.id for c in cases] == ["q1", "case-2"]
    assert cases[0].context == ["ctx1", "ctx2"] and cases[0].tags == ["a", "b"]
    assert cases[1].expected is None and cases[1].context == ["x", "y"]


def test_jsonl_import_skips_blank_lines_and_unicode(tmp_path):
    path = write(
        tmp_path, "c.jsonl", '{"id": "1", "input": "مرحبا 😊"}\n\n{"input": "two", "tags": ["t"]}\n'
    )
    cases = import_cases(path)
    assert cases[0].input == "مرحبا 😊"
    assert cases[1].id == "case-3" and cases[1].tags == ["t"]


def test_import_errors_name_the_row(tmp_path):
    with pytest.raises(SuiteError, match="line 2: invalid JSON"):
        import_cases(write(tmp_path, "c.jsonl", '{"input": "ok"}\n{bad\n'))
    with pytest.raises(SuiteError, match="line 1: each line"):
        import_cases(write(tmp_path, "c.jsonl", "[1]\n"))
    with pytest.raises(SuiteError, match="row 1: input"):
        import_cases(write(tmp_path, "c.csv", "id,expected\nx,y\n"))


def test_csv_suite_needs_evaluators(tmp_path):
    path = write(tmp_path, "s.csv", "input\nhello\n")
    with pytest.raises(SuiteError, match="evaluators are required"):
        load_suite(path)
    suite = load_suite(path, evaluators=EVALS)
    assert suite.name == "s" and suite.cases[0].id == "case-1"
