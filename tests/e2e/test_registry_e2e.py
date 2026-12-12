from unittest.mock import patch

import pytest

from llm_eval_suite.core.errors import PluginError
from llm_eval_suite.core.registry import KINDS, Registry
from llm_eval_suite.ext.base import NoAuth, NoNotifier, NoScheduler


# Mock class to simulate entry points for discovery
class MockEntryPoint:
    def __init__(self, name, load=lambda: None):
        self.name = name
        self._load = load

    def load(self):
        return self._load()


def test_register_get_same_object():
    # REQ: R-REG-01
    reg = Registry()
    test_obj = object()
    reg.register("providers", "test_provider", test_obj)
    assert reg.get("providers", "test_provider") is test_obj


def test_register_get_overwrite():
    # REQ: R-REG-01
    reg = Registry()
    test_obj1 = object()
    test_obj2 = object()
    reg.register("providers", "test_provider", test_obj1)
    reg.register("providers", "test_provider", test_obj2)
    assert reg.get("providers", "test_provider") is test_obj2


def test_unknown_kind_plugin_error():
    # REQ: R-REG-02
    reg = Registry()
    with pytest.raises(PluginError):
        reg.register("unknown_kind", "test_provider", object())
    with pytest.raises(PluginError):
        reg.get("unknown_kind", "test_provider")
    with pytest.raises(PluginError):
        reg.names("unknown_kind")


def test_unknown_name_plugin_error():
    # REQ: R-REG-02
    reg = Registry()
    reg.register("providers", "known_provider", object())
    with pytest.raises(PluginError) as excinfo:
        reg.get("providers", "unknown_provider")
    assert "providers" in str(excinfo.value)
    assert "unknown_provider" in str(excinfo.value)
    assert "known_provider" in reg.names("providers")


def test_names_sorted_empty():
    # REQ: R-REG-03
    reg = Registry()
    assert reg.names("providers") == []
    reg.register("providers", "provider_one", object())
    reg.register("providers", "provider_two", object())
    assert reg.names("providers") == ["provider_one", "provider_two"]


def test_kinds_isolated():
    # REQ: R-REG-03
    reg = Registry()
    reg.register("providers", "provider_one", object())
    reg.register("evaluators", "evaluator_one", object())
    assert "provider_one" in reg.names("providers")
    assert "evaluator_one" not in reg.names("providers")


def test_discover_register_plugins():
    # REQ: R-REG-04
    reg = Registry()

    def mock_entry_points(group):
        return [MockEntryPoint("mock_provider"), MockEntryPoint("mock_evaluator")]

    with patch("llm_eval_suite.core.registry.entry_points", side_effect=mock_entry_points):
        reg.discover()

    assert "mock_provider" in reg.names("providers")
    assert "mock_evaluator" in reg.names("evaluators")


def test_discover_no_core_changes():
    # REQ: R-REG-04
    reg = Registry()
    reg.register("providers", "existing_provider", object())

    def mock_entry_points(group):
        return [MockEntryPoint("new_provider")]

    with patch("llm_eval_suite.core.registry.entry_points", side_effect=mock_entry_points):
        reg.discover()

    assert "existing_provider" in reg.names("providers")


def test_failing_entry_point_load_errors():
    # REQ: R-REG-05
    reg = Registry()

    def mock_entry_points(group):
        return [
            MockEntryPoint("failing_provider", load=lambda: 1 / 0),
            MockEntryPoint("success_provider"),
        ]

    with patch("llm_eval_suite.core.registry.entry_points", side_effect=mock_entry_points):
        reg.discover()

    assert len(reg.load_errors) == len(KINDS)
    for kind in KINDS:
        expected_error = f"{kind}:failing_provider: division by zero"
        assert expected_error in reg.load_errors

    assert "success_provider" in reg.names("providers")


def test_failing_entry_point_no_raise():
    # REQ: R-REG-05
    reg = Registry()

    def mock_entry_points(group):
        return [MockEntryPoint("failing_provider", load=lambda: 1 / 0)]

    with patch("llm_eval_suite.core.registry.entry_points", side_effect=mock_entry_points):
        reg.discover()

    assert reg.names("providers") == []


def test_multiple_registry_instances():
    # REQ: R-REG-06
    reg1 = Registry()
    reg2 = Registry()
    reg1.register("providers", "provider_one", object())
    reg2.register("providers", "provider_two", object())

    assert reg1.names("providers") == ["provider_one"]
    assert reg2.names("providers") == ["provider_two"]


def test_discover_idempotent():
    # REQ: R-REG-06
    reg = Registry()

    def mock_entry_points(group):
        return [MockEntryPoint("provider_one")]

    with patch("llm_eval_suite.core.registry.entry_points", side_effect=mock_entry_points):
        reg.discover()
        initial_names = reg.names("providers")

    with patch("llm_eval_suite.core.registry.entry_points", side_effect=mock_entry_points):
        reg.discover()

    assert reg.names("providers") == initial_names


def test_no_auth_local_authentication():
    # REQ: R-REG-07
    assert NoAuth().authenticate(None) == "local"


def test_no_notifier_no_notification():
    # REQ: R-REG-07
    assert NoNotifier().notify("event", {}) is None


def test_no_scheduler_no_scheduling():
    # REQ: R-REG-07
    assert NoScheduler().schedule("task", "* * * * *") is None
