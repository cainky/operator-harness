"""Unit tests for context compaction pure functions."""

from __future__ import annotations

import json

import pytest
from jsonschema import Draft202012Validator

from operator_core.engine.compaction import (
    CompactionLevel,
    FileStatus,
    RunningSummary,
    WorkspaceIndex,
    _find_tail_window,
    _strip_tool_contents,
    compact_messages,
    determine_compaction_level,
    extract_objective,
    format_cmd_summary,
)
from operator_core.engine.context import ContextOverflowError, estimate_messages_tokens
from operator_core.provider import Message, ToolCall

_TEST_TOOL_VALIDATORS = {
    "run_cmd": Draft202012Validator({"type": "object", "properties": {
        "cmd": {"type": "array", "items": {"type": "string"}}}, "required": ["cmd"]}),
    "read_file": Draft202012Validator({"type": "object", "properties": {
        "path": {"type": "string"}}, "required": ["path"]}),
}

# ===================================================================
# determine_compaction_level
# ===================================================================


class TestDetermineCompactionLevel:
    """Tests for threshold boundaries."""

    def test_below_75_returns_none(self):
        # 74/100 = 0.74 → NONE
        assert determine_compaction_level(74, 100) == CompactionLevel.NONE

    def test_at_75_returns_none(self):
        # 75/100 = 0.75 exactly → NONE (strict >)
        assert determine_compaction_level(75, 100) == CompactionLevel.NONE

    def test_above_75_returns_normal(self):
        # 76/100 = 0.76 → NORMAL
        assert determine_compaction_level(76, 100) == CompactionLevel.NORMAL

    def test_at_90_returns_normal(self):
        # 90/100 = 0.90 exactly → NORMAL (strict >)
        assert determine_compaction_level(90, 100) == CompactionLevel.NORMAL

    def test_above_90_returns_aggressive(self):
        # 91/100 = 0.91 → AGGRESSIVE
        assert determine_compaction_level(91, 100) == CompactionLevel.AGGRESSIVE

    def test_at_95_returns_aggressive(self):
        # 95/100 = 0.95 exactly → AGGRESSIVE (strict >)
        assert determine_compaction_level(95, 100) == CompactionLevel.AGGRESSIVE

    def test_above_95_returns_emergency(self):
        # 96/100 = 0.96 → EMERGENCY
        assert determine_compaction_level(96, 100) == CompactionLevel.EMERGENCY

    def test_zero_budget_returns_emergency(self):
        assert determine_compaction_level(100, 0) == CompactionLevel.EMERGENCY

    def test_zero_tokens_returns_none(self):
        assert determine_compaction_level(0, 100) == CompactionLevel.NONE

    def test_exact_boundary_751_of_1000(self):
        # 751/1000 = 0.751 → NORMAL
        assert determine_compaction_level(751, 1000) == CompactionLevel.NORMAL

    def test_exact_boundary_750_of_1000(self):
        # 750/1000 = 0.75 → NONE (strict >)
        assert determine_compaction_level(750, 1000) == CompactionLevel.NONE


# ===================================================================
# extract_objective
# ===================================================================


class TestExtractObjective:
    def test_short_task(self):
        assert extract_objective("Fix the login bug.") == "Fix the login bug."

    def test_long_task_truncation(self):
        task = "a" * 300
        result = extract_objective(task, max_len=200)
        assert len(result) == 203  # 200 + "..."
        assert result.endswith("...")

    def test_multiline_first_sentence(self):
        task = "Fix the bug. Then do something else.\nMore lines."
        assert extract_objective(task) == "Fix the bug."

    def test_empty_string(self):
        assert extract_objective("") == ""

    def test_no_sentence_terminator_short(self):
        assert extract_objective("no terminator here") == "no terminator here"

    def test_exclamation_mark(self):
        assert extract_objective("Do it now! More text.") == "Do it now!"

    def test_question_mark(self):
        assert extract_objective("What is this? Something else.") == "What is this?"


# ===================================================================
# WorkspaceIndex
# ===================================================================


class TestWorkspaceIndex:
    def test_record_read(self):
        idx = WorkspaceIndex()
        idx.record_read("src/main.py", "abc123", 1)
        assert "src/main.py" in idx.files
        assert idx.files["src/main.py"].status == FileStatus.READ
        assert idx.files["src/main.py"].hash == "abc123"

    def test_record_write_does_not_assume_file_was_new(self):
        idx = WorkspaceIndex()
        idx.record_write("new.txt", "def456", 2)
        assert idx.files["new.txt"].status == FileStatus.WRITTEN
        assert idx.files["new.txt"].hash == "def456"

    def test_record_write_existing_file(self):
        idx = WorkspaceIndex()
        idx.record_read("existing.txt", "old", 1)
        idx.record_write("existing.txt", "new", 2)
        assert idx.files["existing.txt"].status == FileStatus.WRITTEN

    def test_read_after_delete_marks_file_present(self):
        idx = WorkspaceIndex()
        idx.record_delete("recreated.txt", 1)
        idx.record_read("recreated.txt", "new", 2)
        assert idx.files["recreated.txt"].status == FileStatus.READ
        assert "recreated.txt [deleted" not in RunningSummary.render(idx, "task", 2)

    def test_record_patch(self):
        idx = WorkspaceIndex()
        idx.record_patch("file.py", "new", 3)
        assert idx.files["file.py"].status == FileStatus.MODIFIED
        assert idx.files["file.py"].hash == "new"

    def test_record_delete(self):
        idx = WorkspaceIndex()
        idx.record_delete("gone.txt", 4)
        assert idx.files["gone.txt"].status == FileStatus.DELETED
        assert idx.files["gone.txt"].hash is None

    def test_record_cmd(self):
        idx = WorkspaceIndex()
        idx.record_cmd("echo hello", 5)
        assert len(idx.progress) == 1
        assert idx.progress[0].action == "ran echo hello"

    def test_failure_recording(self):
        idx = WorkspaceIndex()
        idx.record_failure(1, "write_file", "POLICY_DENIED", "denied")
        assert len(idx.failures) == 1
        assert idx.failures[0].tool == "write_file"
        assert idx.failures[0].error_code == "POLICY_DENIED"

    def test_failure_capping(self):
        idx = WorkspaceIndex()
        for i in range(15):
            idx.record_failure(i, "tool", "ERR", f"msg{i}")
        assert len(idx.failures) == 10
        # Should keep most recent
        assert idx.failures[0].error_message == "msg5"

    def test_progress_capping(self):
        idx = WorkspaceIndex()
        for i in range(60):
            idx.record_cmd(f"cmd{i}", i)
        assert len(idx.progress) == 50
        # Should keep most recent
        assert idx.progress[0].action == "ran cmd10"


# ===================================================================
# RunningSummary
# ===================================================================


class TestRunningSummary:
    def test_empty_index(self):
        idx = WorkspaceIndex()
        result = RunningSummary.render(idx, "Do something", 0)
        assert "OBJECTIVE: Do something" in result
        assert "RUNNING SUMMARY" in result
        assert "PROGRESS" not in result
        assert "WORKSPACE OBSERVATIONS" not in result

    def test_with_files(self):
        idx = WorkspaceIndex()
        idx.record_read("a.py", "abc", 1)
        idx.record_write("b.py", "def", 2)
        result = RunningSummary.render(idx, "task", 2)
        assert "a.py [read, hash: abc, step 1]" in result
        assert "b.py [written, hash: def, step 2]" in result
        assert "WORKSPACE OBSERVATIONS (2 files; commands may change them)" in result

    def test_with_failures(self):
        idx = WorkspaceIndex()
        idx.record_failure(3, "write_file", "DENIED", "not allowed")
        result = RunningSummary.render(idx, "task", 3)
        assert "RECENT FAILURES" in result
        assert "write_file DENIED: not allowed" in result

    def test_deterministic(self):
        idx = WorkspaceIndex()
        idx.record_read("a.py", "abc", 1)
        idx.record_write("b.py", "def", 2)
        r1 = RunningSummary.render(idx, "task", 2)
        r2 = RunningSummary.render(idx, "task", 2)
        assert r1 == r2

    def test_deleted_files_shown(self):
        idx = WorkspaceIndex()
        idx.record_delete("gone.txt", 5)
        result = RunningSummary.render(idx, "task", 5)
        assert "gone.txt [deleted, step 5]" in result


# ===================================================================
# _find_tail_window
# ===================================================================


class TestFindTailWindow:
    def test_k2_basic(self):
        msgs = [
            Message(role="assistant", content="a1"),
            Message(role="tool", content="t1", tool_call_id="tc1", name="read_file"),
            Message(role="assistant", content="a2"),
            Message(role="tool", content="t2", tool_call_id="tc2", name="write_file"),
        ]
        result = _find_tail_window(msgs, 2)
        assert len(result) == 4  # Both exchanges

    def test_k1_gets_last_exchange(self):
        msgs = [
            Message(role="assistant", content="a1"),
            Message(role="tool", content="t1", tool_call_id="tc1", name="read_file"),
            Message(role="assistant", content="a2"),
            Message(role="tool", content="t2", tool_call_id="tc2", name="write_file"),
        ]
        result = _find_tail_window(msgs, 1)
        assert len(result) == 2
        assert result[0].content == "a2"
        assert result[1].content == "t2"

    def test_k0_returns_empty(self):
        msgs = [
            Message(role="assistant", content="a1"),
        ]
        assert _find_tail_window(msgs, 0) == []

    def test_fewer_exchanges_than_k(self):
        msgs = [
            Message(role="assistant", content="a1"),
            Message(role="tool", content="t1", tool_call_id="tc1", name="tool"),
        ]
        result = _find_tail_window(msgs, 5)
        assert len(result) == 2

    def test_assistant_without_tool_messages(self):
        msgs = [
            Message(role="assistant", content="a1"),
            Message(role="assistant", content="a2"),
        ]
        result = _find_tail_window(msgs, 1)
        assert len(result) == 1
        assert result[0].content == "a2"

    def test_multiple_tool_messages(self):
        msgs = [
            Message(role="assistant", content="a1"),
            Message(role="tool", content="t1", tool_call_id="tc1", name="read_file"),
            Message(role="tool", content="t2", tool_call_id="tc2", name="write_file"),
            Message(role="tool", content="t3", tool_call_id="tc3", name="list_dir"),
        ]
        result = _find_tail_window(msgs, 1)
        assert len(result) == 4

    def test_empty_messages(self):
        assert _find_tail_window([], 2) == []

    def test_no_assistant_messages(self):
        msgs = [
            Message(role="tool", content="t1", tool_call_id="tc1", name="tool"),
            Message(role="user", content="u1"),
        ]
        assert _find_tail_window(msgs, 1) == []


# ===================================================================
# _strip_tool_contents
# ===================================================================


class TestStripToolContents:
    def test_tool_contents_replaced(self):
        msgs = [
            Message(role="assistant", content="thinking"),
            Message(role="tool", content="very long output " * 100, tool_call_id="tc1", name="read_file"),
        ]
        result = _strip_tool_contents(msgs)
        assert "output omitted" in result[1].content
        assert len(result[1].content) < len(msgs[1].content)

    def test_metadata_preserved(self):
        msgs = [
            Message(role="tool", content="data", tool_call_id="tc1", name="write_file"),
        ]
        result = _strip_tool_contents(msgs)
        assert result[0].role == "tool"
        assert result[0].tool_call_id == "tc1"
        assert result[0].name == "write_file"

    def test_assistant_messages_untouched(self):
        msgs = [
            Message(role="assistant", content="my thinking"),
        ]
        result = _strip_tool_contents(msgs)
        assert result[0].content == "my thinking"

    def test_short_header_preserved(self):
        msgs = [
            Message(role="tool", content="SUCCESS\nhash: abc123\nlines: 10", tool_call_id="tc1", name="read_file"),
        ]
        result = _strip_tool_contents(msgs)
        assert "SUCCESS" in result[0].content
        assert "hash: abc123" in result[0].content

    def test_none_content_handled(self):
        msgs = [
            Message(role="tool", content=None, tool_call_id="tc1", name="tool"),
        ]
        result = _strip_tool_contents(msgs)
        assert "output omitted" in result[0].content


# ===================================================================
# compact_messages
# ===================================================================


def _make_messages(
    system: str = "You are helpful.",
    task: str = "Do the task.",
    exchanges: int = 0,
    tool_content_size: int = 50,
) -> list[Message]:
    """Helper to build a message list for testing."""
    msgs = [
        Message(role="system", content=system),
        Message(role="user", content=task),
    ]
    for i in range(exchanges):
        msgs.append(Message(role="assistant", content=f"Step {i} response"))
        msgs.append(
            Message(
                role="tool",
                content="x" * tool_content_size,
                tool_call_id=f"tc_{i}",
                name="read_file",
            )
        )
    return msgs


class TestCompactMessages:
    def test_keeps_every_recent_exchange_that_fits_in_half_the_budget(self):
        messages = _make_messages(exchanges=20, tool_content_size=400)
        budget = int(estimate_messages_tokens(messages) / 0.8)

        compacted, level, reasons = compact_messages(messages, WorkspaceIndex(), "task", budget_tokens=budget)

        assert level == CompactionLevel.NORMAL
        kept = sum(message.role == "assistant" for message in compacted)
        assert kept >= 8 and f"tail_k={kept}" in reasons
        assert compacted[-1] == messages[-1]
        assert budget * 0.4 < estimate_messages_tokens(compacted) <= budget // 2

    def test_large_workspace_summary_keeps_recent_observations(self):
        index = WorkspaceIndex()
        for step in range(120):
            index.record_write(f"file_{step:03}.txt", None, step)
        messages = _make_messages(exchanges=4, tool_content_size=2000)

        compacted, _, reasons = compact_messages(messages, index, "task", budget_tokens=400)

        summary = compacted[2].content
        assert "file_119.txt" in summary
        assert "file_000.txt" not in summary
        assert "omitted" in summary
        assert "reduced_summary" in reasons

    def test_large_summary_can_fall_back_to_omission_notice(self):
        index = WorkspaceIndex()
        for step in range(30):
            index.record_write(f"{step:03}-" + "x" * 150, None, step)
        messages = _make_messages(exchanges=3, tool_content_size=1000)

        compacted, _, reasons = compact_messages(messages, index, "task", budget_tokens=110)

        assert "omitted" in compacted[2].content
        assert "reduced_summary" in reasons

    def test_compaction_preserves_latest_user_instruction_without_assistant_history(self):
        messages = [
            Message(role="system", content="system"),
            Message(role="user", content="task"),
            Message(role="user", content="Please correct the tool call."),
        ]

        compacted, _, _ = compact_messages(messages, WorkspaceIndex(), "task", budget_tokens=60)

        assert compacted[-1].content == "Please correct the tool call."

    def test_compaction_fails_when_latest_user_instruction_cannot_fit(self):
        messages = [
            Message(role="system", content="system"),
            Message(role="user", content="task"),
            Message(role="user", content="Please correct: " + "x" * 6000),
        ]
        index = WorkspaceIndex()
        pinned = messages[:2] + [Message(role="user", content=RunningSummary.render(index, "task", 0))]

        with pytest.raises(ContextOverflowError):
            compact_messages(messages, index, "task", budget_tokens=estimate_messages_tokens(pinned))

    def test_emergency_compaction_preserves_latest_tool_batch(self):
        calls = [
            ToolCall(id="first", name="run_cmd", arguments={"cmd": ["x" * 5000]}, arguments_raw="{}"),
            ToolCall(id="second", name="read_file", arguments={"path": "file.txt"}, arguments_raw="{}"),
        ]
        messages = [
            Message(role="system", content="system"), Message(role="user", content="task"),
            Message(role="assistant", tool_calls=calls),
            Message(role="tool", name="run_cmd", tool_call_id="first", content="missing artifact"),
            Message(role="tool", name="read_file", tool_call_id="second", content="file contents"),
        ]
        compacted, _, _ = compact_messages(messages, WorkspaceIndex(), "task", budget_tokens=300,
                                            tool_validators=_TEST_TOOL_VALIDATORS)
        assert [message.role for message in compacted[-3:]] == ["assistant", "tool", "tool"]
        assert [call.id for call in compacted[-3].tool_calls] == ["first", "second"]
        assert [message.tool_call_id for message in compacted[-2:]] == ["first", "second"]
        assert "missing artifact" in compacted[-2].content
        assert "file contents" in compacted[-1].content
        assert "omitted" in compacted[-3].content
        assert _TEST_TOOL_VALIDATORS["run_cmd"].is_valid(compacted[-3].tool_calls[0].arguments)
        assert compacted[-3].tool_calls[1].arguments == {"path": "file.txt"}

        from operator_core.provider.anthropic import AnthropicProvider
        from operator_core.provider.openai_compat import OpenAICompatProvider

        wire = [OpenAICompatProvider()._serialize_message(message) for message in compacted]
        assert [call["id"] for call in wire[-3]["tool_calls"]] == ["first", "second"]
        assert _TEST_TOOL_VALIDATORS["run_cmd"].is_valid(
            json.loads(wire[-3]["tool_calls"][0]["function"]["arguments"])
        )
        assert [message["tool_call_id"] for message in wire[-2:]] == ["first", "second"]
        _, wire = AnthropicProvider(api_key="test")._convert_messages(compacted)
        assert [call["id"] for call in wire[-2]["content"] if call["type"] == "tool_use"] == ["first", "second"]
        use = next(block for block in wire[-2]["content"] if block.get("id") == "first")
        assert _TEST_TOOL_VALIDATORS["run_cmd"].is_valid(use["input"])
        assert [result["tool_use_id"] for result in wire[-1]["content"]] == ["first", "second"]

    @pytest.mark.parametrize("validate", [False, True])
    def test_emergency_compaction_fails_when_arguments_cannot_be_safely_shortened(self, validate):
        original = "x" * 5000
        call = ToolCall(id="c", name="run_cmd", arguments={"cmd": [original]},
                        arguments_raw=json.dumps({"cmd": [original]}))
        messages = [Message(role="system", content="system"), Message(role="user", content="task"),
                    Message(role="assistant", tool_calls=[call]),
                    Message(role="tool", name="run_cmd", tool_call_id="c", content="important result")]
        validators = {"run_cmd": Draft202012Validator({
            "type": "object", "properties": {"cmd": {"const": [original]}}, "required": ["cmd"]
        })} if validate else None
        with pytest.raises(ContextOverflowError):
            compact_messages(messages, WorkspaceIndex(), "task", budget_tokens=300,
                             tool_validators=validators)

    def test_emergency_compaction_bounds_tool_output_and_keeps_both_ends(self):
        call = ToolCall(id="c", name="run_cmd", arguments={"cmd": ["x" * 5000]}, arguments_raw="{}")
        messages = [
            Message(role="system", content="system"), Message(role="user", content="task"),
            Message(role="assistant", tool_calls=[call]),
            Message(role="tool", name="run_cmd", tool_call_id="c",
                    content="START " + "🙂" * 3000 + " DIAGNOSTIC_END"),
        ]
        compacted, _, reasons = compact_messages(messages, WorkspaceIndex(), "task", budget_tokens=190,
                                                  tool_validators=_TEST_TOOL_VALIDATORS)
        feedback = compacted[-1].content
        assert "START" in feedback and "DIAGNOSTIC_END" in feedback and "omitted" in feedback
        assert "\ufffd" not in feedback
        assert "retained_latest_tool_results" in reasons

    def test_aggressive_compaction_preserves_recent_tool_output_tail(self):
        call = ToolCall(id="c", name="run_cmd", arguments={"cmd": ["pytest"]},
                        arguments_raw='{"cmd":["pytest"]}')
        messages = [
            Message(role="system", content="system"), Message(role="user", content="task"),
            Message(role="assistant", tool_calls=[call]),
            Message(role="tool", name="run_cmd", tool_call_id="c",
                    content="starting tests\n" + "x" * 5000 + "\nFINAL DIAGNOSTIC"),
        ]
        compacted, _, _ = compact_messages(messages, WorkspaceIndex(), "task", budget_tokens=300)
        assert compacted[-1].role == "tool" and compacted[-1].tool_call_id == "c"
        assert "FINAL DIAGNOSTIC" in compacted[-1].content
        assert "omitted" in compacted[-1].content

    def test_emergency_compaction_fails_if_latest_tool_exchange_cannot_fit(self):
        call = ToolCall(id="c", name="run_cmd", arguments={"cmd": ["x" * 5000]}, arguments_raw="{}")
        messages = [
            Message(role="system", content="system"), Message(role="user", content="task"),
            Message(role="assistant", tool_calls=[call]),
            Message(role="tool", name="run_cmd", tool_call_id="c", content="important result"),
        ]
        index = WorkspaceIndex()
        pinned = messages[:2] + [Message(role="user", content=RunningSummary.render(index, "task", 0))]
        with pytest.raises(ContextOverflowError):
            compact_messages(messages, index, "task", budget_tokens=estimate_messages_tokens(pinned))

    @staticmethod
    def _failed_finish_messages():
        feedback = "NOT DONE: the operator's checks failed. Fix the problem and call finish again.\n$ check\n[exit 1]\nmissing artifact"
        finish = ToolCall(id="finish-1", name="finish", arguments={"message": "x" * 6000}, arguments_raw="{}")
        return [
            Message(role="system", content="system"),
            Message(role="user", content="task"),
            Message(role="assistant", tool_calls=[finish]),
            Message(role="tool", name="finish", tool_call_id="finish-1", content=feedback),
        ], feedback

    def test_emergency_compaction_retains_failed_finish_feedback(self):
        messages, feedback = self._failed_finish_messages()
        index = WorkspaceIndex()
        compacted, _, reasons = compact_messages(messages, index, "task", budget_tokens=200)

        assert any(feedback in (message.content or "") for message in compacted)
        assert compacted[-2].tool_calls[0].id == compacted[-1].tool_call_id == "finish-1"
        assert compacted[-1].role == "tool"
        assert "retained_failed_check" in reasons

        from operator_core.provider.anthropic import AnthropicProvider
        from operator_core.provider.openai_compat import OpenAICompatProvider

        wire = [OpenAICompatProvider()._serialize_message(message) for message in compacted]
        assert wire[-2]["tool_calls"][0]["id"] == wire[-1]["tool_call_id"] == "finish-1"
        _, wire = AnthropicProvider(api_key="test")._convert_messages(compacted)
        assert wire[-2]["content"][0]["id"] == wire[-1]["content"][0]["tool_use_id"] == "finish-1"

    def test_reduced_summary_still_retains_failed_check_feedback(self):
        messages, feedback = self._failed_finish_messages()
        index = WorkspaceIndex()
        for step in range(100):
            index.record_write(f"file_{step:03}.txt", None, step)

        compacted, _, reasons = compact_messages(messages, index, "task", budget_tokens=200)

        assert compacted[-1].role == "tool"
        assert compacted[-1].content == feedback
        assert "reduced_summary" in reasons

    def test_oversized_failed_check_is_shortened_without_breaking_utf8_or_pairing(self):
        messages, _ = self._failed_finish_messages()
        messages[-1].content = "NOT DONE: checks failed.\n" + "\U0001f642" * 3000 + "END"

        compacted, _, reasons = compact_messages(messages, WorkspaceIndex(), "task", budget_tokens=200)

        feedback = compacted[-1]
        assert feedback.role == "tool" and feedback.tool_call_id == compacted[-2].tool_calls[0].id
        assert feedback.content.startswith("NOT DONE:") and feedback.content.endswith("END")
        assert "feedback omitted" in feedback.content and "\ufffd" not in feedback.content
        assert "shortened_failed_check" in reasons
        assert estimate_messages_tokens(compacted) <= 200

    def test_compaction_fails_if_failed_finish_feedback_cannot_fit(self):
        messages, _ = self._failed_finish_messages()
        index = WorkspaceIndex()
        pinned = messages[:2] + [Message(role="user", content=RunningSummary.render(index, "task", 0))]
        budget = estimate_messages_tokens(pinned)

        with pytest.raises(ContextOverflowError):
            compact_messages(messages, index, "task", budget_tokens=budget)

    def test_fixed_context_triggers_compaction(self):
        msgs = _make_messages(exchanges=5, tool_content_size=100)
        result, level, _ = compact_messages(
            msgs, WorkspaceIndex(), "task", budget_tokens=1000, fixed_context_tokens=700
        )
        assert level != CompactionLevel.NONE
        assert any("RUNNING SUMMARY" in (msg.content or "") for msg in result)

    def test_noop_below_threshold(self):
        # Small messages, large budget → no compaction
        msgs = _make_messages(exchanges=1)
        result, level, reasons = compact_messages(
            msgs, WorkspaceIndex(), "task", budget_tokens=10000
        )
        assert level == CompactionLevel.NONE
        assert result == msgs
        assert reasons == []

    def test_correct_layout_after_compaction(self):
        # Build large messages that exceed 75% of a small budget
        msgs = _make_messages(exchanges=10, tool_content_size=200)
        idx = WorkspaceIndex()
        idx.record_read("a.py", "abc", 1)

        result, level, reasons = compact_messages(
            msgs, idx, "Do the task.", budget_tokens=500, step_id=10
        )
        assert level != CompactionLevel.NONE
        # Layout: system, user task, summary, tail...
        assert result[0].role == "system"
        assert result[1].role == "user"
        assert result[1].content == "Do the task."
        assert "RUNNING SUMMARY" in result[2].content

    def test_aggressive_escalation(self):
        # Very tight budget forces escalation
        msgs = _make_messages(exchanges=5, tool_content_size=300)
        idx = WorkspaceIndex()

        result, level, reasons = compact_messages(
            msgs, idx, "task", budget_tokens=200, step_id=5
        )
        assert level in (CompactionLevel.AGGRESSIVE, CompactionLevel.EMERGENCY)

    def test_emergency_reduces_k_then_strips(self):
        # Extremely tight budget — just enough for system+user+summary
        msgs = _make_messages(exchanges=10, tool_content_size=500)
        idx = WorkspaceIndex()

        result, level, reasons = compact_messages(
            msgs, idx, "task", budget_tokens=60, step_id=10
        )
        assert level == CompactionLevel.EMERGENCY

    def test_context_overflow_when_nothing_fits(self):
        # Budget too small for even system + user + summary
        msgs = _make_messages(
            system="x" * 1000,
            task="y" * 1000,
            exchanges=1,
        )
        idx = WorkspaceIndex()
        for i in range(50):
            idx.record_read(f"file{i}.py", f"hash{i}", i)

        with pytest.raises(ContextOverflowError):
            compact_messages(msgs, idx, "task", budget_tokens=50, step_id=1)

    def test_idempotent(self):
        msgs = _make_messages(exchanges=5, tool_content_size=200)
        idx = WorkspaceIndex()
        idx.record_read("a.py", "abc", 1)

        r1, l1, rc1 = compact_messages(msgs, idx, "task", budget_tokens=400, step_id=5)
        r2, l2, rc2 = compact_messages(msgs, idx, "task", budget_tokens=400, step_id=5)
        assert len(r1) == len(r2)
        assert l1 == l2
        for m1, m2 in zip(r1, r2):
            assert m1.role == m2.role
            assert m1.content == m2.content

    def test_deterministic(self):
        msgs = _make_messages(exchanges=5, tool_content_size=200)
        idx = WorkspaceIndex()
        idx.record_read("file.py", "h123", 3)
        idx.record_write("out.txt", "h456", 4)

        results = []
        for _ in range(5):
            r, lvl, rc = compact_messages(msgs, idx, "task", budget_tokens=400, step_id=5)
            results.append((r, lvl, rc))

        for r, lvl, rc in results[1:]:
            assert lvl == results[0][1]
            assert len(r) == len(results[0][0])

    def test_tail_preserved_after_compaction(self):
        msgs = _make_messages(exchanges=8, tool_content_size=100)
        idx = WorkspaceIndex()

        result, level, reasons = compact_messages(
            msgs, idx, "task", budget_tokens=300, step_id=8
        )
        assert level != CompactionLevel.NONE
        assert result[-2:] == msgs[-2:]

    def test_pinning_uses_role_not_index(self):
        """Ensure we pin first system and first user by role, not position."""
        msgs = [
            Message(role="system", content="sys"),
            Message(role="user", content="original task"),
            Message(role="assistant", content="a1"),
            Message(role="tool", content="t" * 300, tool_call_id="tc1", name="tool"),
            Message(role="user", content="protocol violation prompt"),
            Message(role="assistant", content="a2"),
            Message(role="tool", content="t" * 300, tool_call_id="tc2", name="tool"),
        ]
        idx = WorkspaceIndex()
        result, level, reasons = compact_messages(
            msgs, idx, "original task", budget_tokens=300, step_id=5
        )
        if level != CompactionLevel.NONE:
            assert result[0].content == "sys"
            assert result[1].content == "original task"

    def test_protocol_violation_prompt_not_pinned(self):
        """Protocol violation prompts must not displace the original task."""
        # Simulate a run where the engine inserts protocol-violation user
        # messages. Compaction must still pin the *task* user message, not
        # the protocol prompt.
        msgs = [
            Message(role="system", content="system prompt"),
            Message(role="user", content="the real task"),
            Message(role="assistant", content="response without tools"),
            Message(role="user", content="Please use the finish tool to complete the task."),
            Message(role="assistant", content="a2"),
            Message(role="tool", content="x" * 500, tool_call_id="tc1", name="read_file"),
            Message(role="user", content="Error: stop tool must be the only tool call"),
            Message(role="assistant", content="a3"),
            Message(role="tool", content="x" * 500, tool_call_id="tc2", name="read_file"),
        ]
        idx = WorkspaceIndex()
        idx.record_read("file.py", "abc", 2)

        result, level, reasons = compact_messages(
            msgs, idx, "the real task", budget_tokens=400, step_id=5
        )
        assert level != CompactionLevel.NONE
        assert result[0].role == "system"
        assert result[0].content == "system prompt"
        assert result[1].role == "user"
        assert result[1].content == "the real task"
        assert "RUNNING SUMMARY" in result[2].content
        # Protocol violation prompts must NOT appear as pinned messages
        pinned_user_contents = [m.content for m in result if m.role == "user"]
        assert "Please use the finish tool to complete the task." not in pinned_user_contents[:2]

    def test_byte_identical_determinism(self):
        """Compaction on identical inputs must produce byte-identical output."""
        msgs = _make_messages(exchanges=6, tool_content_size=200)
        idx = WorkspaceIndex()
        idx.record_read("a.py", "hash_a", 1)
        idx.record_write("b.py", "hash_b", 3)
        idx.record_failure(2, "write_file", "DENIED", "nope")
        idx.record_cmd("echo hi", 4)

        r1, l1, rc1 = compact_messages(msgs, idx, "task", budget_tokens=350, step_id=6)
        r2, l2, rc2 = compact_messages(msgs, idx, "task", budget_tokens=350, step_id=6)

        assert l1 == l2
        assert rc1 == rc2
        assert len(r1) == len(r2)
        for m1, m2 in zip(r1, r2):
            assert m1.role == m2.role
            assert m1.content == m2.content
            assert m1.tool_call_id == m2.tool_call_id
            assert m1.name == m2.name


# ===================================================================
# format_cmd_summary
# ===================================================================


class TestFormatCmdSummary:
    def test_same_head_different_tail_different_hash(self):
        s1 = format_cmd_summary(["git", "diff", "--cached", "--stat", "a.py"])
        s2 = format_cmd_summary(["git", "diff", "--cached", "--name-only", "b.py"])
        # Same head ("git diff --cached"), different rest hash
        assert s1.startswith("git diff --cached")
        assert s2.startswith("git diff --cached")
        # Extract hashes
        h1 = s1.split("rest=")[1].rstrip(")")
        h2 = s2.split("rest=")[1].rstrip(")")
        assert h1 != h2

    def test_different_head(self):
        s1 = format_cmd_summary(["echo", "hello"])
        s2 = format_cmd_summary(["cat", "file.txt"])
        assert s1.startswith("echo")
        assert s2.startswith("cat")

    def test_args_with_spaces_stable_hash(self):
        """Args with spaces/quotes must hash stably (no shell splitting)."""
        s1 = format_cmd_summary(["cmd", "/c", "echo", "hello world", "foo bar"])
        s2 = format_cmd_summary(["cmd", "/c", "echo", "hello world", "foo bar"])
        assert s1 == s2
        # Different whitespace in args → different hash
        s3 = format_cmd_summary(["cmd", "/c", "echo", "helloworld", "foobar"])
        h1 = s1.split("rest=")[1].rstrip(")")
        h3 = s3.split("rest=")[1].rstrip(")")
        assert h1 != h3

    def test_short_command_no_hash(self):
        assert format_cmd_summary(["echo", "hi"]) == "echo hi"
        assert format_cmd_summary(["ls"]) == "ls"

    def test_empty_argv(self):
        assert format_cmd_summary([]) == "cmd"

    def test_exactly_three_args(self):
        result = format_cmd_summary(["git", "add", "."])
        assert result == "git add ."
        assert "rest=" not in result
