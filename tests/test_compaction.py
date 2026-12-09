"""Unit tests for context compaction pure functions."""

from __future__ import annotations

import pytest

from operator_core.chat.errors import ContextOverflowError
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
from operator_core.provider import Message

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
        assert idx.dirty is True

    def test_record_write_new_file(self):
        idx = WorkspaceIndex()
        idx.record_write("new.txt", "def456", 2)
        assert idx.files["new.txt"].status == FileStatus.CREATED
        assert idx.files["new.txt"].hash == "def456"

    def test_record_write_existing_file(self):
        idx = WorkspaceIndex()
        idx.record_read("existing.txt", "old", 1)
        idx.record_write("existing.txt", "new", 2)
        assert idx.files["existing.txt"].status == FileStatus.MODIFIED

    def test_record_patch(self):
        idx = WorkspaceIndex()
        idx.record_patch("file.py", "old", "new", 3)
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

    def test_dirty_flag_semantics(self):
        idx = WorkspaceIndex()
        assert idx.dirty is False
        idx.record_read("f.txt", "h", 1)
        assert idx.dirty is True
        idx.mark_clean()
        assert idx.dirty is False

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
        assert "WORKSPACE STATE" not in result

    def test_with_files(self):
        idx = WorkspaceIndex()
        idx.record_read("a.py", "abc", 1)
        idx.record_write("b.py", "def", 2)
        result = RunningSummary.render(idx, "task", 2)
        assert "a.py [read, hash: abc, step 1]" in result
        assert "b.py [created, hash: def, step 2]" in result
        assert "WORKSPACE STATE (2 files)" in result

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
            msgs, idx, "task", budget_tokens=600, step_id=8, tail_k=2
        )
        if level != CompactionLevel.NONE:
            # The last assistant message from input should be in result
            last_assistant = [m for m in msgs if m.role == "assistant"][-1]
            result_assistants = [m for m in result if m.role == "assistant"]
            assert any(m.content == last_assistant.content for m in result_assistants)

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
