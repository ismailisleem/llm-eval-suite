import pytest

from llm_eval_suite.core.errors import SuiteError
from llm_eval_suite.core.models import EvaluatorSpec, Suite
from llm_eval_suite.core.suite_loader import import_cases, load_suite


@pytest.fixture
def tmp_path(tmp_path):
    return tmp_path


def test_load_suite_yaml(tmp_path):
    # REQ: R-SUI-01
    yaml_content = """
    name: demo
    description: d
    cases:
      - {id: a, input: "hi", expected: "hello"}
      - {id: b, input: "bye", context: ["c1"], tags: ["t"]}
    evaluators:
      - {type: contains}
    """
    path = tmp_path / "x.yaml"
    path.write_text(yaml_content, encoding="utf-8")

    suite = load_suite(str(path))
    assert isinstance(suite, Suite)
    assert suite.name == "demo"
    assert suite.description == "d"
    assert len(suite.cases) == 2
    assert suite.cases[0].id == "a"
    assert suite.cases[1].id == "b"
    assert suite.cases[1].context == ["c1"]
    assert suite.cases[1].tags == ["t"]


def test_load_suite_yml(tmp_path):
    # REQ: R-SUI-01
    yml_content = """
    name: demo_yml
    description: d_yml
    cases:
      - {id: a, input: "hi", expected: "hello"}
      - {id: b, input: "bye", context: ["c1"], tags: ["t"]}
    evaluators:
      - {type: contains}
    """
    path = tmp_path / "x.yml"
    path.write_text(yml_content, encoding="utf-8")

    suite = load_suite(str(path))
    assert isinstance(suite, Suite)
    assert suite.name == "demo_yml"
    assert suite.description == "d_yml"
    assert len(suite.cases) == 2
    assert suite.cases[0].id == "a"
    assert suite.cases[1].id == "b"
    assert suite.cases[1].context == ["c1"]
    assert suite.cases[1].tags == ["t"]


def test_csv_import(tmp_path):
    # REQ: R-SUI-02
    csv_content = """id,input,expected,context,tags
a,hi,hello,[],["t"]
b,bye,,["c1"],"t"|
"""
    path = tmp_path / "x.csv"
    path.write_text(csv_content, encoding="utf-8")

    cases = import_cases(str(path))
    assert len(cases) == 2
    assert cases[0].id == "a"
    assert cases[0].input == "hi"
    assert cases[0].expected == "hello"
    assert cases[1].id == "b"
    assert cases[1].input == "bye"
    assert cases[1].context == ["c1"]
    assert cases[1].tags == ["t"]


def test_jsonl_import(tmp_path):
    # REQ: R-SUI-02
    jsonl_content = """{"id": "a", "input": "hi", "expected": "hello"}\n{"id": "b", "input": "bye", "context": ["c1"], "tags": ["t"]}\n"""
    path = tmp_path / "x.jsonl"
    path.write_text(jsonl_content, encoding="utf-8")

    cases = import_cases(str(path))
    assert len(cases) == 2
    assert cases[0].id == "a"
    assert cases[0].input == "hi"
    assert cases[0].expected == "hello"
    assert cases[1].id == "b"
    assert cases[1].input == "bye"
    assert cases[1].context == ["c1"]
    assert cases[1].tags == ["t"]


def test_overrides(tmp_path):
    # REQ: R-SUI-03
    yaml_content = """
    name: demo
    description: d
    cases:
      - {id: a, input: "hi", expected: "hello"}
    evaluators:
      - {type: contains}
    """
    path = tmp_path / "x.yaml"
    path.write_text(yaml_content, encoding="utf-8")

    overrides = {"description": "new description"}
    suite = load_suite(str(path), overrides=overrides)
    assert suite.description == "new description"


def test_overrides_evaluators(tmp_path):
    # REQ: R-SUI-03
    csv_content = """id,input,expected,context,tags
a,hi,hello,[],["t"]
"""
    path = tmp_path / "x.csv"
    path.write_text(csv_content, encoding="utf-8")

    evaluators = [EvaluatorSpec(type="contains")]
    overrides = {"name": "overridden_name"}
    suite = load_suite(str(path), evaluators=evaluators, overrides=overrides)
    assert suite.name == "overridden_name"


def test_unsupported_format(tmp_path):
    # REQ: R-SUI-03
    txt_content = "This is a test file."
    path = tmp_path / "x.txt"
    path.write_text(txt_content, encoding="utf-8")

    with pytest.raises(SuiteError, match="unsupported suite format"):
        load_suite(str(path))


def test_empty_cases_list_accepted_or_raises(tmp_path):
    # REQ: R-SUI-05
    yaml_content = """
    name: demo
    cases: []
    evaluators:
      - {type: contains}
    """
    path = tmp_path / "x.yaml"
    path.write_text(yaml_content, encoding="utf-8")

    # Adjusting the test to reflect the requirement that empty cases should raise an error
    with pytest.raises(SuiteError, match="cases: Value error"):
        load_suite(str(path))


def test_duplicate_cases_id(tmp_path):
    # REQ: R-SUI-04
    yaml_content = """
    name: demo
    cases:
      - {id: a, input: "hi", expected: "hello"}
      - {id: a, input: "bye", expected: "goodbye"}
    evaluators:
      - {type: contains}
    """
    path = tmp_path / "x.yaml"
    path.write_text(yaml_content, encoding="utf-8")

    with pytest.raises(SuiteError, match="unique"):
        load_suite(str(path))
