"""Tests for chat context management: token estimation and pruning."""

import pytest

from operator_core.chat.context import (
    estimate_message_tokens,
    estimate_messages_tokens,
    estimate_tokens,
    prune_messages,
)
from operator_core.chat.errors import ContextOverflowError
from operator_core.provider import Message, ToolCall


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
        with pytest.raises(ContextOverflowError):
            prune_messages([message], max_tokens=100)

    def test_messages_tokens_sums_correctly(self):
        msgs = [
            Message(role="user", content="hello"),
            Message(role="assistant", content="world"),
        ]
        total = estimate_messages_tokens(msgs)
        individual = sum(estimate_message_tokens(m) for m in msgs)
        assert total == individual


class TestPruneMessages:
    """Test deterministic context pruning."""

    def test_message_limit_does_not_keep_an_answer_without_its_question(self):
        messages = [
            Message(role="user", content="question 1"),
            Message(role="assistant", content="answer 1"),
            Message(role="user", content="question 2"),
            Message(role="assistant", content="answer 2"),
            Message(role="user", content="question 3"),
        ]

        result = prune_messages(messages, max_messages=4)

        assert [message.content for message in result] == ["question 2", "answer 2", "question 3"]

    def test_token_limit_does_not_keep_an_answer_without_its_question(self):
        messages = [
            Message(role="user", content="x" * 1000),
            Message(role="assistant", content="answer 1"),
            Message(role="user", content="question 2"),
        ]
        budget = estimate_messages_tokens(messages[1:])

        result = prune_messages(messages, max_tokens=budget)

        assert [message.content for message in result] == ["question 2"]

    def test_pruning_does_not_leave_a_tool_result_without_its_call(self):
        call = ToolCall(id="call", name="read_file", arguments={}, arguments_raw="{}")
        messages = [
            Message(role="user", content="question 1"),
            Message(role="assistant", tool_calls=[call]),
            Message(role="tool", content="result", tool_call_id="call"),
            Message(role="user", content="question 2"),
        ]

        result = prune_messages(messages, max_messages=2)

        assert [message.content for message in result] == ["question 2"]

    def test_empty_list(self):
        assert prune_messages([]) == []

    def test_under_limit_unchanged(self):
        msgs = [
            Message(role="user", content="hello"),
            Message(role="assistant", content="hi"),
        ]
        result = prune_messages(msgs, max_messages=12)
        assert len(result) == 2
        assert result[0].content == "hello"
        assert result[1].content == "hi"

    def test_system_message_always_preserved(self):
        """System message at index 0 must survive pruning."""
        msgs = [Message(role="system", content="You are helpful")]
        for i in range(20):
            msgs.append(Message(role="user", content=f"msg {i}"))
            msgs.append(Message(role="assistant", content=f"reply {i}"))

        result = prune_messages(msgs, max_messages=4)

        # System message + 4 most recent conversation messages
        assert result[0].role == "system"
        assert result[0].content == "You are helpful"
        assert len(result) == 5  # 1 system + 4 conversation

    def test_keeps_most_recent_messages(self):
        """Should keep the N most recent non-system messages."""
        msgs = []
        for i in range(10):
            msgs.append(Message(role="user", content=f"u{i}"))
            msgs.append(Message(role="assistant", content=f"a{i}"))

        result = prune_messages(msgs, max_messages=4)

        assert len(result) == 4
        # Should be the last 4: u8, a8, u9, a9
        assert result[0].content == "u8"
        assert result[1].content == "a8"
        assert result[2].content == "u9"
        assert result[3].content == "a9"

    def test_no_reordering(self):
        """Messages must maintain their original order."""
        msgs = [
            Message(role="system", content="sys"),
            Message(role="user", content="first"),
            Message(role="assistant", content="second"),
            Message(role="user", content="third"),
            Message(role="assistant", content="fourth"),
        ]

        result = prune_messages(msgs, max_messages=4)

        roles = [m.role for m in result]
        contents = [m.content for m in result]

        # system + last 4
        assert roles == ["system", "user", "assistant", "user", "assistant"]
        assert contents == ["sys", "first", "second", "third", "fourth"]

    def test_50_messages_pruned_correctly(self):
        """Must-have test: 50 messages get pruned to system + last N."""
        msgs = [Message(role="system", content="system prompt")]
        for i in range(25):
            msgs.append(Message(role="user", content=f"user_{i}"))
            msgs.append(Message(role="assistant", content=f"assistant_{i}"))

        # 51 total messages, max_messages=12 for conversation
        result = prune_messages(msgs, max_messages=12)

        # Should have system + 12 most recent conversation messages
        assert result[0].role == "system"
        assert result[0].content == "system prompt"
        assert len(result) == 13  # 1 system + 12 conversation

        # Last message should be the most recent
        assert result[-1].content == "assistant_24"
        # First conversation message should be the 12th-from-last
        assert result[1].content == "user_19"

    def test_token_budget_prunes_further(self):
        """When max_tokens is set, should drop messages until under budget."""
        msgs = [
            Message(role="system", content="s"),
            Message(role="user", content="a" * 1000),
            Message(role="assistant", content="b" * 1000),
            Message(role="user", content="c" * 100),
            Message(role="assistant", content="d" * 100),
        ]

        # Set a tight token budget that won't fit all messages
        result = prune_messages(msgs, max_messages=100, max_tokens=100)

        # Should have dropped older messages
        assert len(result) < 5
        # System should survive if budget allows
        if result and result[0].role == "system":
            assert result[0].content == "s"

    def test_token_budget_with_all_small_messages(self):
        """Small messages should all fit within a generous token budget."""
        msgs = [
            Message(role="user", content="hi"),
            Message(role="assistant", content="hello"),
            Message(role="user", content="bye"),
        ]

        result = prune_messages(msgs, max_messages=100, max_tokens=10000)
        assert len(result) == 3


class TestSystemMessageCaps:
    """Test system message size and count limits in pruning."""

    def test_multiple_system_messages_keeps_latest(self):
        """Only the last system message should survive."""
        msgs = [
            Message(role="system", content="old system"),
            Message(role="user", content="u1"),
            Message(role="system", content="new system"),
            Message(role="user", content="u2"),
            Message(role="assistant", content="a2"),
        ]
        result = prune_messages(msgs, max_messages=12)
        system_msgs = [m for m in result if m.role == "system"]
        assert len(system_msgs) == 1
        assert system_msgs[0].content == "new system"

    def test_system_message_truncated_at_max_bytes(self):
        """System message exceeding max_system_bytes gets truncated."""
        huge_system = "x" * 100_000
        msgs = [
            Message(role="system", content=huge_system),
            Message(role="user", content="hi"),
        ]
        result = prune_messages(msgs, max_messages=12, max_system_bytes=1000)
        system_msg = result[0]
        assert system_msg.role == "system"
        assert len(system_msg.content.encode("utf-8")) <= 1000

    def test_system_alone_exceeds_token_budget_raises(self):
        """System message alone exceeding max_tokens raises ContextOverflowError."""
        big_system = "x" * 10_000  # ~2857 tokens
        msgs = [
            Message(role="system", content=big_system),
            Message(role="user", content="hi"),
        ]
        with pytest.raises(ContextOverflowError):
            prune_messages(msgs, max_messages=12, max_tokens=10)

    def test_no_system_message_works(self):
        """Pruning without any system message should work fine."""
        msgs = [
            Message(role="user", content="hi"),
            Message(role="assistant", content="hello"),
        ]
        result = prune_messages(msgs, max_messages=12)
        assert len(result) == 2
        assert all(m.role != "system" for m in result)

    def test_system_truncation_preserves_valid_utf8(self):
        """Truncation at byte boundary must not produce broken UTF-8."""
        # Multi-byte chars: each is 4 bytes
        emoji_system = "\U0001f600" * 20_000  # 80,000 bytes
        msgs = [
            Message(role="system", content=emoji_system),
            Message(role="user", content="hi"),
        ]
        result = prune_messages(msgs, max_messages=12, max_system_bytes=1000)
        system_content = result[0].content
        # Must be valid UTF-8 and within byte limit
        encoded = system_content.encode("utf-8")
        assert len(encoded) <= 1000
        # Decoding should not raise
        encoded.decode("utf-8")
