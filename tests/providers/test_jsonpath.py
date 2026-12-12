import pytest

from llm_eval_suite.core.errors import ProviderError
from llm_eval_suite.providers.jsonpath import extract

DATA = {"a": {"b": [10, {"c": "deep"}]}, "a b": {"x": 1}, "items": [[1, 2], [3]]}


def test_root_returns_data():
    assert extract(DATA, "$") is DATA


def test_dotted_keys():
    assert extract(DATA, "$.a.b[1].c") == "deep"


def test_index_and_nested_index():
    assert extract(DATA, "$.a.b[0]") == 10
    assert extract(DATA, "$.items[0][1]") == 2


def test_quoted_key_with_space():
    assert extract(DATA, "$['a b'].x") == 1
    assert extract(DATA, '$["a b"].x') == 1


@pytest.mark.parametrize("path", ["$.missing", "$.a.b[9]", "$.a[0]", "$.a.b.c", "$.items[0][5]"])
def test_missing_or_wrong_type_raises(path):
    with pytest.raises(ProviderError, match="not found"):
        extract(DATA, path)


@pytest.mark.parametrize("path", ["a.b", "$.", "$[abc]", "$..a", "$.a[-1]", ""])
def test_malformed_path_raises(path):
    with pytest.raises(ProviderError, match="Invalid path"):
        extract(DATA, path)
