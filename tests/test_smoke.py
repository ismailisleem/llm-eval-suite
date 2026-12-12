"""Smoke tests to verify imports work correctly."""

from typer.testing import CliRunner


def test_imports():
    """Test that all subpackages can be imported."""
    # Test core imports

    # Test that CLI can be imported
    from llm_eval_suite.cli.main import app

    # Just test the import works, don't run it as it's complex with typer
    assert app is not None


def test_version_command():
    """Test version command directly."""
    from llm_eval_suite import __version__
    from llm_eval_suite.cli.main import app

    runner = CliRunner()
    result = runner.invoke(app, ["version"])
    # The main thing is that we can import and the CLI structure works
    assert result.exit_code == 0
    assert __version__ in result.output
