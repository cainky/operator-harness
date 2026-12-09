"""Context compaction for the agent engine.

Pure functions and data types for compacting conversation history.
No I/O, no provider calls — deterministic and testable.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from enum import Enum

from operator_core.chat.context import estimate_messages_tokens
from operator_core.chat.errors import ContextOverflowError
from operator_core.provider import Message

# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class CompactionLevel(str, Enum):
    """How aggressively to compact."""

    NONE = "none"
    NORMAL = "normal"
    AGGRESSIVE = "aggressive"
    EMERGENCY = "emergency"


class FileStatus(str, Enum):
    """Tracked file status."""

    READ = "read"
    CREATED = "created"
    MODIFIED = "modified"
    DELETED = "deleted"


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class TrackedFile:
    """A file the agent has interacted with."""

    path: str
    hash: str | None
    status: FileStatus
    last_step: int


@dataclass
class FailureRecord:
    """A recorded tool failure."""

    step_id: int
    tool: str
    error_code: str
    error_message: str


@dataclass
class ProgressEntry:
    """A recorded action in the progress log."""

    step_id: int
    action: str


# ---------------------------------------------------------------------------
# WorkspaceIndex
# ---------------------------------------------------------------------------

# Caps to keep summary bounded
_MAX_FAILURES = 10
_MAX_PROGRESS = 50


class WorkspaceIndex:
    """Tracks workspace state from tool results. No filesystem access."""

    def __init__(self) -> None:
        self.files: dict[str, TrackedFile] = {}
        self.failures: list[FailureRecord] = []
        self.progress: list[ProgressEntry] = []
        self.dirty: bool = False

    def record_read(self, path: str, content_hash: str | None, step_id: int) -> None:
        existing = self.files.get(path)
        if existing is None:
            self.files[path] = TrackedFile(
                path=path, hash=content_hash, status=FileStatus.READ, last_step=step_id
            )
        else:
            existing.hash = content_hash
            existing.last_step = step_id
        self._add_progress(step_id, f"read {path}")
        self.dirty = True

    def record_write(self, path: str, new_hash: str | None, step_id: int) -> None:
        existing = self.files.get(path)
        if existing is None:
            status = FileStatus.CREATED
        else:
            status = FileStatus.MODIFIED
        self.files[path] = TrackedFile(
            path=path, hash=new_hash, status=status, last_step=step_id
        )
        self._add_progress(step_id, f"wrote {path}")
        self.dirty = True

    def record_patch(
        self, path: str, old_hash: str | None, new_hash: str | None, step_id: int
    ) -> None:
        self.files[path] = TrackedFile(
            path=path, hash=new_hash, status=FileStatus.MODIFIED, last_step=step_id
        )
        self._add_progress(step_id, f"patched {path}")
        self.dirty = True

    def record_delete(self, path: str, step_id: int) -> None:
        self.files[path] = TrackedFile(
            path=path, hash=None, status=FileStatus.DELETED, last_step=step_id
        )
        self._add_progress(step_id, f"deleted {path}")
        self.dirty = True

    def record_cmd(self, cmd_summary: str, step_id: int) -> None:
        self._add_progress(step_id, f"ran {cmd_summary}")
        self.dirty = True

    def record_failure(
        self, step_id: int, tool: str, error_code: str, error_message: str
    ) -> None:
        self.failures.append(
            FailureRecord(
                step_id=step_id,
                tool=tool,
                error_code=error_code,
                error_message=error_message,
            )
        )
        if len(self.failures) > _MAX_FAILURES:
            self.failures = self.failures[-_MAX_FAILURES:]
        self.dirty = True

    def mark_clean(self) -> None:
        self.dirty = False

    def _add_progress(self, step_id: int, action: str) -> None:
        self.progress.append(ProgressEntry(step_id=step_id, action=action))
        if len(self.progress) > _MAX_PROGRESS:
            self.progress = self.progress[-_MAX_PROGRESS:]


# ---------------------------------------------------------------------------
# RunningSummary
# ---------------------------------------------------------------------------


class RunningSummary:
    """Renders a deterministic structured summary from WorkspaceIndex."""

    @staticmethod
    def render(index: WorkspaceIndex, objective: str, step_id: int) -> str:
        parts: list[str] = []
        parts.append(f"--- RUNNING SUMMARY (step {step_id}) ---")
        parts.append(f"OBJECTIVE: {objective}")

        # Progress
        if index.progress:
            parts.append(f"\nPROGRESS ({len(index.progress)} actions):")
            for entry in index.progress:
                parts.append(f"- [step {entry.step_id}] {entry.action}")

        # Workspace state
        active_files = {
            p: f for p, f in sorted(index.files.items()) if f.status != FileStatus.DELETED
        }
        deleted_files = {
            p: f for p, f in sorted(index.files.items()) if f.status == FileStatus.DELETED
        }

        if active_files or deleted_files:
            total = len(active_files) + len(deleted_files)
            parts.append(f"\nWORKSPACE STATE ({total} files):")
            for path, tf in active_files.items():
                hash_str = f", hash: {tf.hash}" if tf.hash else ""
                parts.append(
                    f"- {path} [{tf.status.value}{hash_str}, step {tf.last_step}]"
                )
            for path, tf in deleted_files.items():
                parts.append(f"- {path} [deleted, step {tf.last_step}]")

        # Recent failures
        if index.failures:
            parts.append(f"\nRECENT FAILURES ({len(index.failures)}):")
            for fr in index.failures:
                parts.append(
                    f"- [step {fr.step_id}] {fr.tool} {fr.error_code}: {fr.error_message}"
                )

        parts.append("---")
        return "\n".join(parts)


# ---------------------------------------------------------------------------
# Pure functions
# ---------------------------------------------------------------------------


def determine_compaction_level(
    estimated_tokens: int, budget_tokens: int
) -> CompactionLevel:
    """Determine compaction level from token usage ratio.

    Boundary semantics (strict >):
      estimated <= 0.75 * budget  → NONE
      estimated >  0.75 * budget and <= 0.90 * budget → NORMAL
      estimated >  0.90 * budget and <= 0.95 * budget → AGGRESSIVE
      estimated >  0.95 * budget  → EMERGENCY
    """
    if budget_tokens <= 0:
        return CompactionLevel.EMERGENCY
    ratio = estimated_tokens / budget_tokens
    if ratio > 0.95:
        return CompactionLevel.EMERGENCY
    if ratio > 0.90:
        return CompactionLevel.AGGRESSIVE
    if ratio > 0.75:
        return CompactionLevel.NORMAL
    return CompactionLevel.NONE


def extract_objective(user_task: str, max_len: int = 200) -> str:
    """Extract a short objective from the user task.

    Takes the first sentence or first max_len chars, whichever is shorter.
    """
    if not user_task:
        return ""
    # Find the earliest sentence terminator within max_len
    earliest = max_len
    found = False
    for terminator in (".", "!", "?"):
        idx = user_task.find(terminator)
        if idx != -1 and idx < earliest:
            earliest = idx
            found = True
    if found:
        return user_task[: earliest + 1]
    # No sentence terminator found within max_len
    if len(user_task) <= max_len:
        return user_task
    return user_task[:max_len] + "..."


def _find_tail_window(messages: list[Message], k: int) -> list[Message]:
    """Find the last k assistant exchanges from a message list.

    An "exchange" = one assistant message + all subsequent tool/user messages
    until the next assistant message.

    Args:
        messages: The message list to scan (should NOT include pinned messages).
        k: Number of exchanges to keep.

    Returns:
        The messages forming the last k exchanges.
    """
    if k <= 0 or not messages:
        return []

    # Walk backwards to find exchange boundaries.
    # An exchange starts at each assistant message.
    exchange_starts: list[int] = []
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].role == "assistant":
            exchange_starts.append(i)
            if len(exchange_starts) == k:
                break

    if not exchange_starts:
        return []

    # exchange_starts is in reverse order; the last element is the earliest
    start_idx = exchange_starts[-1]
    return list(messages[start_idx:])


def _strip_tool_contents(messages: list[Message]) -> list[Message]:
    """Replace tool message bodies with a short header, preserving metadata.

    For tool messages, keeps a short status header (first 3 lines of content,
    capped at 200 chars) and replaces the rest with an omission notice.
    Preserves role, tool_call_id, and name.
    """
    result: list[Message] = []
    for msg in messages:
        if msg.role == "tool":
            # Keep a short header from original content
            header = _extract_tool_header(msg.content)
            result.append(
                Message(
                    role="tool",
                    content=header,
                    tool_call_id=msg.tool_call_id,
                    name=msg.name,
                )
            )
        else:
            result.append(msg)
    return result


def _extract_tool_header(content: str | None, max_lines: int = 3, max_chars: int = 200) -> str:
    """Extract a short header from tool content for stripped messages."""
    if not content:
        return "[output omitted, see summary above]"
    lines = content.split("\n", max_lines)
    header = "\n".join(lines[:max_lines])
    if len(header) > max_chars:
        header = header[:max_chars]
    return header + "\n[output omitted, see summary above]"


def _find_pinned_messages(
    messages: list[Message],
) -> tuple[Message | None, Message | None, list[Message]]:
    """Find the first system message and first user message to pin.

    Returns (system_msg, user_task_msg, remaining_messages).
    Remaining messages are everything not pinned.
    """
    system_msg: Message | None = None
    user_task_msg: Message | None = None
    remaining: list[Message] = []

    for msg in messages:
        if system_msg is None and msg.role == "system":
            system_msg = msg
        elif user_task_msg is None and msg.role == "user":
            user_task_msg = msg
        else:
            remaining.append(msg)

    return system_msg, user_task_msg, remaining


def compact_messages(
    messages: list[Message],
    workspace_index: WorkspaceIndex,
    objective: str,
    budget_tokens: int,
    step_id: int = 0,
    tail_k: int = 2,
) -> tuple[list[Message], CompactionLevel, list[str]]:
    """Compact a message list to fit within budget.

    Returns:
        (compacted_messages, level_applied, reason_codes)

    Raises:
        ContextOverflowError: If even emergency compaction can't fit.
    """
    estimated = estimate_messages_tokens(messages)
    level = determine_compaction_level(estimated, budget_tokens)

    if level == CompactionLevel.NONE:
        return list(messages), CompactionLevel.NONE, []

    # Pin first system + first user task
    system_msg, user_task_msg, history = _find_pinned_messages(messages)

    # Build summary message
    summary_text = RunningSummary.render(workspace_index, objective, step_id)
    summary_msg = Message(role="user", content=summary_text)

    reason_codes: list[str] = [f"level={level.value}"]
    current_tail_k = tail_k
    stripped = False

    # Escalation loop — monotonic: reduce tail, strip, drop tail, overflow.
    while True:
        tail = _find_tail_window(history, current_tail_k)
        if stripped:
            tail = _strip_tool_contents(tail)

        # Assemble candidate: [system?, user_task?, summary, ...tail]
        candidate: list[Message] = [
            m for m in (system_msg, user_task_msg) if m is not None
        ]
        candidate.append(summary_msg)
        candidate.extend(tail)

        candidate_tokens = estimate_messages_tokens(candidate)
        if candidate_tokens <= budget_tokens:
            reason_codes.append(f"tail_k={current_tail_k}")
            if stripped:
                reason_codes.append("stripped_tool_contents")
            return candidate, level, reason_codes

        # Escalate one step
        if current_tail_k > 1:
            current_tail_k -= 1
            level = CompactionLevel.AGGRESSIVE
            reason_codes.append("reduced_tail")
        elif current_tail_k == 1 and not stripped:
            stripped = True
            level = CompactionLevel.AGGRESSIVE
        elif current_tail_k >= 1:
            current_tail_k = 0
            level = CompactionLevel.EMERGENCY
        else:
            # tail_k=0 and still over budget — nothing left to try
            raise ContextOverflowError(candidate_tokens, budget_tokens)


def format_cmd_summary(argv: list[str]) -> str:
    """Format a command argv into a compact, deterministic summary.

    Keeps the first 3 args for readability.  When there are more args,
    appends the total count and a short hash of the remaining args so
    materially different invocations are distinguishable without leaking
    long argument strings into the running summary.

    Examples:
        ["echo", "hi"]           → "echo hi"
        ["git", "diff", "--cached", "--stat", "f.py"]
            → "git diff --cached … (argc=5 rest=a1b2c3d4)"
    """
    if not argv:
        return "cmd"
    head = " ".join(argv[:3])
    if len(argv) <= 3:
        return head
    rest_bytes = b"\0".join(a.encode("utf-8") for a in argv[3:])
    rest_hash = hashlib.sha256(rest_bytes).hexdigest()[:8]
    return f"{head} \u2026 (argc={len(argv)} rest={rest_hash})"


__all__ = [
    "CompactionLevel",
    "FileStatus",
    "TrackedFile",
    "FailureRecord",
    "ProgressEntry",
    "WorkspaceIndex",
    "RunningSummary",
    "compact_messages",
    "determine_compaction_level",
    "extract_objective",
    "format_cmd_summary",
]
