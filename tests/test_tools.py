import pytest

from llm_tooling_lab import Tool, ToolRegistry
from tests.helpers import SENT, make_registry


def test_valid_call_returns_typed_result() -> None:
    result = make_registry().call("add", {"a": 2, "b": 3})
    assert result.ok and result.value == 5 and result.error is None
    assert result.as_text() == "5"


def test_invalid_arguments_rejected_before_handler_runs() -> None:
    called: list[object] = []
    reg = ToolRegistry()
    reg.register(
        Tool(
            "strict",
            "needs an int",
            {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]},
            lambda a: called.append(a),
            requires_approval=False,
        )
    )
    for bad in ({}, {"n": "seven"}):
        result = reg.call("strict", bad)
        assert not result.ok
        assert result.error is not None and result.error.startswith("invalid arguments")
    assert called == []


def test_error_message_names_the_bad_field() -> None:
    result = make_registry().call("add", {"a": "x", "b": 1})
    assert result.error is not None and "a:" in result.error


def test_unknown_tool_lists_available_tools() -> None:
    result = make_registry().call("nope", {})
    assert not result.ok and result.error is not None
    assert "add" in result.error and "unknown tool" in result.error


def test_handler_exception_becomes_error_result() -> None:
    result = make_registry({}).call("read_note", {"id": "missing"})
    assert not result.ok and result.error is not None and "KeyError" in result.error


def test_non_json_result_becomes_error_result() -> None:
    reg = ToolRegistry()
    reg.register(Tool("bad", "returns an object", {"type": "object"}, lambda a: object(), False))
    result = reg.call("bad", {})
    assert not result.ok and result.error is not None and "TypeError" in result.error


def test_approval_required_tools_denied_by_default_and_run_when_approved() -> None:
    SENT.clear()
    reg = make_registry()
    args = {"to": "a@example.com", "body": "hi"}
    assert not reg.call("send_email", args).ok
    assert not reg.call("send_email", args, approve=lambda n, a: False).ok
    assert SENT == []
    assert reg.call("send_email", args, approve=lambda n, a: True).ok
    assert len(SENT) == 1


def test_registration_validates_name_schema_and_duplicates() -> None:
    reg = ToolRegistry()
    with pytest.raises(ValueError, match="must match"):
        reg.register(Tool("bad name", "", {"type": "object"}, lambda a: 1))
    with pytest.raises(ValueError, match="invalid input schema"):
        reg.register(Tool("t", "", {"type": "nonsense"}, lambda a: 1))
    reg.register(Tool("t", "", {"type": "object"}, lambda a: 1))
    with pytest.raises(ValueError, match="already registered"):
        reg.register(Tool("t", "", {"type": "object"}, lambda a: 1))
