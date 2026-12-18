from pathlib import Path

import pytest
from typer.testing import CliRunner

from llm_eval_suite.cli.main import app
from llm_eval_suite.core.errors import LLMEvalError
from llm_eval_suite.core.registry import registry
from llm_eval_suite.core.suite_loader import load_suite
from llm_eval_suite.evaluators.factory import create_evaluator
from llm_eval_suite.packs import list_packs, pack_text

runner = CliRunner()


def test_expected_packs_are_bundled() -> None:
    assert list_packs() == ["arabic_rag", "chatbot", "extraction", "rag_qa", "redteam"]


@pytest.mark.parametrize("name", ["arabic_rag", "chatbot", "extraction", "rag_qa", "redteam"])
def test_every_pack_loads_and_its_evaluators_can_be_created(name: str, tmp_path: Path) -> None:
    registry.discover()
    path = tmp_path / f"{name}.yaml"
    path.write_text(pack_text(name), encoding="utf-8")
    suite = load_suite(path)
    assert suite.cases and suite.evaluators
    for spec in suite.evaluators:
        assert create_evaluator(spec) is not None


def test_unknown_pack_lists_available() -> None:
    with pytest.raises(LLMEvalError, match="rag_qa"):
        pack_text("nope")


def test_init_with_pack_writes_suite(tmp_path: Path) -> None:
    result = runner.invoke(app, ["init", str(tmp_path), "--pack", "rag_qa"])
    assert result.exit_code == 0
    assert (tmp_path / "rag_qa-suite.yaml").exists()
    assert not (tmp_path / "example-suite.yaml").exists()
    assert load_suite(tmp_path / "rag_qa-suite.yaml").name == "rag-qa"


def test_init_unknown_pack_is_clean_error(tmp_path: Path) -> None:
    result = runner.invoke(app, ["init", str(tmp_path), "--pack", "nope"])
    assert result.exit_code == 2
    assert "Error:" in result.output and "Traceback" not in result.output


def test_packs_command_lists_names() -> None:
    result = runner.invoke(app, ["packs"])
    assert result.exit_code == 0
    assert result.output.split() == ["arabic_rag", "chatbot", "extraction", "rag_qa", "redteam"]
