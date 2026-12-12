from unittest.mock import Mock, patch

import pytest

from llm_eval_suite.core.errors import PluginError
from llm_eval_suite.core.registry import Registry, registry


def test_register_and_get():
    # Test registering and retrieving an item
    test_obj = {"test": "data"}
    registry.register("providers", "test_provider", test_obj)
    assert registry.get("providers", "test_provider") == test_obj


def test_unknown_kind_raises_plugin_error():
    with pytest.raises(PluginError) as exc_info:
        registry.register("invalid_kind", "test", {})
    assert "Unknown kind" in str(exc_info.value)

    with pytest.raises(PluginError) as exc_info:
        registry.get("invalid_kind", "test")
    assert "Unknown kind" in str(exc_info.value)


def test_unknown_name_raises_plugin_error():
    with pytest.raises(PluginError) as exc_info:
        registry.get("providers", "nonexistent")
    assert "Unknown providers" in str(exc_info.value)
    assert "Available:" in str(exc_info.value)


def test_names_sorted():
    # Create a fresh registry for this test to avoid interference
    test_registry = Registry()

    # Register items in random order
    test_registry.register("providers", "z_provider", {"data": 1})
    test_registry.register("providers", "a_provider", {"data": 2})

    names = test_registry.names("providers")
    assert names == ["a_provider", "z_provider"]


def test_discover_loads_entry_point():
    # Mock entry_points to return a fake entry point
    mock_entry_point = Mock()
    mock_entry_point.name = "fake_provider"
    mock_entry_point.load.return_value = {"loaded": True}

    with patch("llm_eval_suite.core.registry.entry_points") as mock_eps:
        # Only mock the providers group
        mock_eps.side_effect = lambda group: (
            [mock_entry_point] if group == "llm_eval_suite.providers" else []
        )

        # Create a fresh registry for this test
        test_registry = Registry()
        test_registry.discover()

        # Verify the entry point was loaded
        assert test_registry.get("providers", "fake_provider") == {"loaded": True}


def test_discover_handles_failing_entry_point():
    # Mock entry_points to return a fake entry point that raises an exception
    mock_entry_point = Mock()
    mock_entry_point.name = "failing_provider"
    mock_entry_point.load.side_effect = Exception("Load failed")

    with patch("llm_eval_suite.core.registry.entry_points") as mock_eps:
        # Only mock the providers group
        mock_eps.side_effect = lambda group: (
            [mock_entry_point] if group == "llm_eval_suite.providers" else []
        )

        # Create a fresh registry for this test
        test_registry = Registry()
        test_registry.discover()

        # Verify the error was recorded but no exception was raised
        assert len(test_registry.load_errors) == 1
        assert "providers:failing_provider: Load failed" in test_registry.load_errors[0]
