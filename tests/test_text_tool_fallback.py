"""Tests for text tool fallback parsing."""

from __future__ import annotations

import pytest

from operator_core.provider.text_tool_fallback import (
    make_fallback_id,
    parse_tool_call_from_text,
    validate_tool_name,
)


class TestParseToolCallFromText:
    """Test the main parsing function."""

    def test_parses_bare_json_wrapper_with_tool_key(self):
        """Test parsing bare JSON with 'tool' key."""
        text = '{"tool": "read_file", "arguments": {"path": "main.py"}}'
        result = parse_tool_call_from_text(text)

        assert result.ok
        assert result.name == "read_file"
        assert result.arguments == {"path": "main.py"}
        assert result.raw == text

    def test_parses_bare_json_wrapper_with_name_key(self):
        """Test parsing bare JSON with 'name' key."""
        text = '{"name": "write_file", "arguments": {"path": "out.txt", "content": "hello"}}'
        result = parse_tool_call_from_text(text)

        assert result.ok
        assert result.name == "write_file"
        assert result.arguments == {"path": "out.txt", "content": "hello"}

    def test_parses_fenced_json_block(self):
        """Test parsing markdown-fenced JSON."""
        text = '''Here's what I'll do:

```json
{"tool": "list_dir", "arguments": {"path": "."}}
```

This will list the directory.'''
        result = parse_tool_call_from_text(text)

        assert result.ok
        assert result.name == "list_dir"
        assert result.arguments == {"path": "."}

    def test_parses_fenced_without_json_label(self):
        """Test parsing fenced block without 'json' label."""
        text = '''```
{"tool": "delete_file", "arguments": {"path": "temp.txt"}}
```'''
        result = parse_tool_call_from_text(text)

        assert result.ok
        assert result.name == "delete_file"

    def test_rejects_no_json_candidate(self):
        """Test rejection when no JSON found."""
        text = "I'll read the file main.py for you."
        result = parse_tool_call_from_text(text)

        assert not result.ok
        assert result.error == "no_json_candidate"

    def test_rejects_multiple_candidates(self):
        """Test rejection when multiple JSON objects found."""
        text = '''```json
{"tool": "read_file", "arguments": {"path": "a.py"}}
```

```json
{"tool": "read_file", "arguments": {"path": "b.py"}}
```'''
        result = parse_tool_call_from_text(text)

        assert not result.ok
        assert "multiple_json_candidates" in result.error

    def test_rejects_invalid_json(self):
        """Test rejection of malformed JSON (no repair)."""
        text = '{"tool": "read_file", "arguments": {"path": "main.py",}}'  # trailing comma
        result = parse_tool_call_from_text(text)

        assert not result.ok
        assert "invalid_json" in result.error

    @pytest.mark.parametrize("value", ["NaN", "Infinity", '"\\ud800"', "9" * 5000])
    def test_rejects_invalid_or_unparseable_argument_values(self, value):
        result = parse_tool_call_from_text('{"tool":"read_file","arguments":{"path":' + value + '}}')
        assert not result.ok
        assert result.error.startswith("invalid_json")

    def test_rejects_parser_recursion_error(self, monkeypatch):
        def fail(_):
            raise RecursionError

        monkeypatch.setattr("operator_core.provider.text_tool_fallback.json.loads", fail)
        result = parse_tool_call_from_text('{"tool":"read_file","arguments":{}}')
        assert not result.ok and result.error == "invalid_json:unparseable_value"

    def test_rejects_unserializable_arguments(self, monkeypatch):
        def fail(*args, **kwargs):
            raise RecursionError

        monkeypatch.setattr("operator_core.provider.text_tool_fallback.json.dumps", fail)
        result = parse_tool_call_from_text('{"tool":"read_file","arguments":{}}')
        assert not result.ok and result.error == "invalid_json:invalid_value"

    def test_rejects_json_array(self):
        """Test rejection when JSON is an array (not extracted as candidate)."""
        text = '[{"tool": "read_file"}]'
        result = parse_tool_call_from_text(text)

        assert not result.ok
        # Arrays aren't extracted as candidates - this is correct safety behavior
        assert result.error == "no_json_candidate"

    def test_rejects_missing_tool_name(self):
        """Test rejection when tool name is missing."""
        text = '{"arguments": {"path": "main.py"}}'
        result = parse_tool_call_from_text(text)

        assert not result.ok
        assert result.error == "missing_tool_name"

    def test_rejects_empty_tool_name(self):
        """Test rejection when tool name is empty string."""
        text = '{"tool": "", "arguments": {"path": "main.py"}}'
        result = parse_tool_call_from_text(text)

        assert not result.ok
        assert result.error == "missing_tool_name"

    def test_rejects_missing_arguments(self):
        """Test rejection when arguments key is missing."""
        text = '{"tool": "read_file"}'
        result = parse_tool_call_from_text(text)

        assert not result.ok
        assert result.error == "missing_arguments"

    def test_rejects_non_object_arguments(self):
        """Test rejection when arguments is not an object."""
        text = '{"tool": "read_file", "arguments": ["main.py"]}'
        result = parse_tool_call_from_text(text)

        assert not result.ok
        assert "arguments_not_object" in result.error

    def test_rejects_arguments_as_string(self):
        """Test rejection when arguments is a string."""
        text = '{"tool": "read_file", "arguments": "path=main.py"}'
        result = parse_tool_call_from_text(text)

        assert not result.ok
        assert "arguments_not_object" in result.error

    def test_handles_empty_text(self):
        """Test handling of empty text."""
        result = parse_tool_call_from_text("")
        assert not result.ok
        assert result.error == "no_json_candidate"

    def test_handles_none_like_text(self):
        """Test handling of whitespace-only text."""
        result = parse_tool_call_from_text("   \n\t  ")
        assert not result.ok
        assert result.error == "no_json_candidate"

    def test_nested_arguments(self):
        """Test parsing with nested argument objects."""
        text = '{"tool": "run_cmd", "arguments": {"cmd": ["python", "-c", "print(1)"], "cwd": "."}}'
        result = parse_tool_call_from_text(text)

        assert result.ok
        assert result.name == "run_cmd"
        assert result.arguments["cmd"] == ["python", "-c", "print(1)"]
        assert result.arguments["cwd"] == "."


class TestMakeFallbackId:
    """Test fallback ID generation."""

    def test_generates_ttf_prefix(self):
        """Test that IDs have ttf_ prefix."""
        id1 = make_fallback_id("read_file", '{"path": "a.py"}')
        assert id1.startswith("ttf_")

    def test_deterministic(self):
        """Test that same input produces same ID."""
        id1 = make_fallback_id("read_file", '{"path": "a.py"}')
        id2 = make_fallback_id("read_file", '{"path": "a.py"}')
        assert id1 == id2

    def test_different_for_different_input(self):
        """Test that different input produces different ID."""
        id1 = make_fallback_id("read_file", '{"path": "a.py"}')
        id2 = make_fallback_id("read_file", '{"path": "b.py"}')
        assert id1 != id2


class TestValidateToolName:
    """Test tool name validation."""

    def test_valid_tool_name(self):
        """Test validation passes for known tool."""
        known = frozenset({"read_file", "write_file", "list_dir"})
        error = validate_tool_name("read_file", known)
        assert error is None

    def test_invalid_tool_name(self):
        """Test validation fails for unknown tool."""
        known = frozenset({"read_file", "write_file", "list_dir"})
        error = validate_tool_name("hack_system", known)
        assert error is not None
        assert "unknown_tool" in error
        assert "hack_system" in error

    def test_empty_registry(self):
        """Test validation fails with empty registry."""
        error = validate_tool_name("read_file", frozenset())
        assert error is not None
        assert "unknown_tool" in error
