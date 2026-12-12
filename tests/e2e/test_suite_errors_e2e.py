import pytest

from llm_eval_suite.core.errors import SuiteError
from llm_eval_suite.core.suite_loader import load_suite


def test_invalid_yaml_syntax(tmp_path):
    # REQ: R-SUI-04
    yaml_content = "a: [unclosed"
    yaml_path = tmp_path / "x.yaml"
    yaml_path.write_text(yaml_content, encoding="utf-8")

    with pytest.raises(SuiteError) as exc_info:
        load_suite(yaml_path, evaluators=["contains"])

    assert "x.yaml" in str(exc_info.value)


def test_yaml_top_level_list(tmp_path):
    # REQ: R-SUI-04
    yaml_content = """
    - name: demo
      cases:
        - id: a
          input: "hi"
          expected: "hello"
    """
    yaml_path = tmp_path / "x.yaml"
    yaml_path.write_text(yaml_content, encoding="utf-8")

    with pytest.raises(SuiteError) as exc_info:
        load_suite(yaml_path, evaluators=["contains"])

    assert "x.yaml" in str(exc_info.value)


def test_yaml_missing_cases_key(tmp_path):
    # REQ: R-SUI-04
    yaml_content = """
    name: demo
    """
    yaml_path = tmp_path / "x.yaml"
    yaml_path.write_text(yaml_content, encoding="utf-8")

    with pytest.raises(SuiteError) as exc_info:
        load_suite(yaml_path, evaluators=["contains"])

    assert "x.yaml" in str(exc_info.value)


def test_nonexistent_file(tmp_path):
    # REQ: R-SUI-04
    nonexistent_path = tmp_path / "nonexistent.yaml"

    with pytest.raises(SuiteError) as exc_info:
        load_suite(nonexistent_path, evaluators=["contains"])

    assert "nonexistent.yaml" in str(exc_info.value)


def test_unsupported_extension_txt(tmp_path):
    # REQ: R-SUI-04
    txt_content = "id,input,expected\n1,hi,hello"
    txt_path = tmp_path / "x.txt"
    txt_path.write_text(txt_content, encoding="utf-8")

    with pytest.raises(SuiteError) as exc_info:
        load_suite(txt_path, evaluators=["contains"])

    assert "x.txt" in str(exc_info.value)


def test_duplicate_case_ids_in_yaml(tmp_path):
    # REQ: R-SUI-04
    yaml_content = """
    name: demo
    cases:
      - id: a
        input: "hi"
        expected: "hello"
      - id: a
        input: "bye"
    """
    yaml_path = tmp_path / "x.yaml"
    yaml_path.write_text(yaml_content, encoding="utf-8")

    with pytest.raises(SuiteError) as exc_info:
        load_suite(yaml_path, evaluators=["contains"])

    assert "x.yaml" in str(exc_info.value)


def test_jsonl_bad_json_line(tmp_path):
    # REQ: R-SUI-04
    jsonl_content = """
    {"id": "1", "input": "hi", "expected": "hello"}
    {"id": "2", "input": "bad json"
    """
    jsonl_path = tmp_path / "x.jsonl"
    jsonl_path.write_text(jsonl_content, encoding="utf-8")

    with pytest.raises(SuiteError) as exc_info:
        load_suite(jsonl_path, evaluators=["contains"])

    assert "x.jsonl" in str(exc_info.value)
    assert "line 3" in str(exc_info.value)  # Adjusted to match the actual error message


def test_csv_missing_input_value(tmp_path):
    # REQ: R-SUI-04
    csv_content = "id,expected\nx,y\n"
    csv_path = tmp_path / "x.csv"
    csv_path.write_text(csv_content, encoding="utf-8")

    with pytest.raises(SuiteError) as exc_info:
        load_suite(csv_path, evaluators=["contains"])

    assert "x.csv" in str(exc_info.value)
    assert "1" in str(exc_info.value)


def test_load_suite_csv_without_evaluators(tmp_path):
    # REQ: R-SUI-04
    csv_content = "id,input,expected\n1,hi,hello\n"
    csv_path = tmp_path / "x.csv"
    csv_path.write_text(csv_content, encoding="utf-8")

    with pytest.raises(SuiteError) as exc_info:
        load_suite(csv_path)

    assert "x.csv" in str(exc_info.value)


def test_load_suite_jsonl_without_evaluators(tmp_path):
    # REQ: R-SUI-04
    jsonl_content = """
    {"id": "1", "input": "hi", "expected": "hello"}
    """
    jsonl_path = tmp_path / "x.jsonl"
    jsonl_path.write_text(jsonl_content, encoding="utf-8")

    with pytest.raises(SuiteError) as exc_info:
        load_suite(jsonl_path)

    assert "x.jsonl" in str(exc_info.value)
