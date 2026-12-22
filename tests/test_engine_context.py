"""Tests for engine context helpers: token estimation and the overflow error."""

from operator_core.engine.context import (
    ContextOverflowError,
    estimate_message_tokens,
    estimate_messages_tokens,
    estimate_tokens,
    estimate_tool_schemas_tokens,
)
from operator_core.provider import Message, ToolCall, ToolSchema


class TestTokenEstimation:
    """Test token estimation heuristics."""

    def test_empty_string(self):
        assert estimate_tokens("") == 0

    def test_none_string(self):
        assert estimate_tokens(None) == 0

    def test_short_string(self):
        # "hello" = 5 bytes, ~1-2 tokens
        result = estimate_tokens("hello")
        assert result >= 1

    def test_longer_string(self):
        # 100 bytes ~ 28 tokens at 3.5 bytes/token
        text = "a" * 100
        result = estimate_tokens(text)
        assert 25 <= result <= 35

    def test_unicode_string(self):
        # Unicode chars are multi-byte, should still estimate
        result = estimate_tokens("hello world")
        assert result >= 1

    def test_message_token_includes_overhead(self):
        msg = Message(role="user", content="hi")
        result = estimate_message_tokens(msg)
        # Should include ~4 token overhead + content
        assert result > estimate_tokens("hi")

    def test_tool_arguments_contribute_to_budget(self):
        call = ToolCall(id="call", name="write_file", arguments={"content": "x" * 4000},
                        arguments_raw="{}")
        message = Message(role="assistant", tool_calls=[call])
        assert estimate_message_tokens(message) >= estimate_tokens("x" * 4000)

    def test_messages_tokens_sums_correctly(self):
        msgs = [
            Message(role="user", content="hello"),
            Message(role="assistant", content="world"),
        ]
        total = estimate_messages_tokens(msgs)
        individual = sum(estimate_message_tokens(m) for m in msgs)
        assert total == individual

    def test_tool_schemas_tokens_scale_with_schema_size(self):
        small = ToolSchema(name="a", description="d", parameters={"type": "object"})
        large = ToolSchema(name="a", description="d" * 4000, parameters={"type": "object"})
        assert estimate_tool_schemas_tokens([]) == 0
        assert estimate_tool_schemas_tokens([small]) > 0
        assert estimate_tool_schemas_tokens([large]) > estimate_tool_schemas_tokens([small])
        assert estimate_tool_schemas_tokens([small, small]) == 2 * estimate_tool_schemas_tokens([small])


class TestContextOverflowError:
    def test_message_and_attributes(self):
        error = ContextOverflowError(500, 100)
        assert isinstance(error, Exception)
        assert error.system_tokens == 500
        assert error.max_tokens == 100
        assert str(error) == "System message (500 est. tokens) exceeds token budget (100)"
