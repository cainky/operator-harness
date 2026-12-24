"""Context compaction for the agent engine.

Pure functions and data types for compacting conversation history.
No I/O, no provider calls — deterministic and testable.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import Enum
from functools import partial
from typing import Any

from jsonschema import Draft202012Validator

from operator_core.engine.context import ContextOverflowError, estimate_messages_tokens
from operator_core.provider import Message, ToolCall

CHECK_FAILURE_PREFIX = "NOT DONE:"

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
    WRITTEN = "written"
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

    def record_read(self, path: str, content_hash: str | None, step_id: int) -> None:
        existing = self.files.get(path)
        if existing is None or existing.status == FileStatus.DELETED:
            self.files[path] = TrackedFile(
                path=path, hash=content_hash, status=FileStatus.READ, last_step=step_id
            )
        else:
            existing.hash = content_hash
            existing.last_step = step_id
        self._add_progress(step_id, f"read {path}")

    def record_write(self, path: str, new_hash: str | None, step_id: int) -> None:
        self.files[path] = TrackedFile(
            path=path, hash=new_hash, status=FileStatus.WRITTEN, last_step=step_id
        )
        self._add_progress(step_id, f"wrote {path}")

    def record_patch(
        self, path: str, new_hash: str | None, step_id: int
    ) -> None:
        self.files[path] = TrackedFile(
            path=path, hash=new_hash, status=FileStatus.MODIFIED, last_step=step_id
        )
        self._add_progress(step_id, f"patched {path}")

    def record_delete(self, path: str, step_id: int) -> None:
        self.files[path] = TrackedFile(
            path=path, hash=None, status=FileStatus.DELETED, last_step=step_id
        )
        self._add_progress(step_id, f"deleted {path}")

    def record_cmd(self, cmd_summary: str, step_id: int) -> None:
        self._add_progress(step_id, f"ran {cmd_summary}")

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
    def render(
        index: WorkspaceIndex, objective: str, step_id: int, *, max_items: int | None = None,
    ) -> str:
        def recent(items):
            return items if max_items is None else items[-max_items:] if max_items else []

        parts: list[str] = []
        parts.append(f"--- RUNNING SUMMARY (step {step_id}) ---")
        parts.append(f"OBJECTIVE: {objective}")

        # Progress
        if index.progress:
            parts.append(f"\nPROGRESS ({len(index.progress)} actions):")
            progress = recent(index.progress)
            for entry in progress:
                parts.append(f"- [step {entry.step_id}] {entry.action}")
            if len(progress) < len(index.progress):
                parts.append(f"- {len(index.progress) - len(progress)} earlier actions omitted")

        # Workspace state
        files = sorted(index.files.items(), key=lambda item: (item[1].last_step, item[0]))
        selected_files = dict(recent(files))
        active_files = {
            p: f for p, f in sorted(selected_files.items()) if f.status != FileStatus.DELETED
        }
        deleted_files = {
            p: f for p, f in sorted(selected_files.items()) if f.status == FileStatus.DELETED
        }

        if index.files:
            total = len(index.files)
            parts.append(f"\nWORKSPACE OBSERVATIONS ({total} files; commands may change them):")
            for path, tf in active_files.items():
                hash_str = f", hash: {tf.hash}" if tf.hash else ""
                parts.append(
                    f"- {path} [{tf.status.value}{hash_str}, step {tf.last_step}]"
                )
            for path, tf in deleted_files.items():
                parts.append(f"- {path} [deleted, step {tf.last_step}]")
            if len(selected_files) < total:
                parts.append(f"- {total - len(selected_files)} earlier file observations omitted")

        # Recent failures
        if index.failures:
            parts.append(f"\nRECENT FAILURES ({len(index.failures)}):")
            failures = recent(index.failures)
            for fr in failures:
                parts.append(
                    f"- [step {fr.step_id}] {fr.tool} {fr.error_code}: {fr.error_message}"
                )
            if len(failures) < len(index.failures):
                parts.append(f"- {len(index.failures) - len(failures)} earlier failures omitted")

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


def _latest_tool_exchange(history: list[Message]) -> tuple[Message, list[Message]] | None:
    """Return the final complete assistant/tool batch, if history ends with one."""
    end = len(history)
    start = end
    while start and history[start - 1].role == "tool":
        start -= 1
    if start == end or not start:
        return None
    assistant = history[start - 1]
    calls = assistant.tool_calls if assistant.role == "assistant" else None
    results = history[start:end]
    if not calls or len(calls) != len(results):
        return None
    if any(call.id != result.tool_call_id for call, result in zip(calls, results, strict=True)):
        return None
    return assistant, results


def _compact_tool_results(results: list[Message], limit: int) -> list[Message]:
    """Keep both ends of recent tool output while preserving its metadata."""
    compacted = []
    marker = b"\n[tool output omitted during compaction]\n"
    for result in results:
        raw = (result.content or "").encode("utf-8")
        if len(raw) > limit:
            available = limit - len(marker)
            head = available // 2
            tail = available - head
            content = (raw[:head] + marker + raw[-tail:]).decode("utf-8", errors="ignore")
            result = replace(result, content=content)
        elif result.content is None:
            result = replace(result, content="")
        compacted.append(result)
    return compacted


def _compact_argument_value(value: Any, depth: int = 0) -> Any:
    """Abbreviate large JSON values while preserving their basic types."""
    if depth >= 16:
        return value
    if isinstance(value, str):
        return "[omitted during compaction]" if len(value.encode("utf-8")) > 128 else value
    if isinstance(value, list):
        items = value if len(value) <= 8 else value[:4] + value[-4:]
        return [_compact_argument_value(item, depth + 1) for item in items]
    if isinstance(value, dict):
        return {key: _compact_argument_value(item, depth + 1) for key, item in value.items()}
    return value


def _compact_tool_exchange(
    exchange: tuple[Message, list[Message]], limit: int,
    validators: Mapping[str, Draft202012Validator] | None,
) -> list[Message]:
    """Keep paired results and abbreviate arguments only when the schema permits."""
    assistant, results = exchange
    calls = []
    omitted = False
    for call in assistant.tool_calls or []:
        parsed = json.dumps(call.arguments, ensure_ascii=True) if call.arguments is not None else ""
        if max(len(parsed.encode("utf-8")), len(call.arguments_raw.encode("utf-8"))) > 256:
            validator = validators.get(call.name) if validators else None
            args = _compact_argument_value(call.arguments)
            if validator is not None and isinstance(args, dict) and validator.is_valid(args):
                raw = json.dumps(args, ensure_ascii=True, separators=(",", ":"))
                if len(raw.encode("utf-8")) < max(len(parsed), len(call.arguments_raw.encode("utf-8"))):
                    omitted |= args != call.arguments
                    call = replace(call, arguments=args, arguments_raw=raw, arguments_error=None)
        calls.append(call)
    note = "[Some tool arguments omitted during compaction]" if omitted else None
    return [Message(role="assistant", content=note, tool_calls=calls), *_compact_tool_results(results, limit)]


def _pending_finish_call(history: list[Message], result: Message) -> ToolCall | None:
    """The finish call a failed check answers, if history still pairs them."""
    assistant = history[-2] if len(history) >= 2 else None
    calls = assistant.tool_calls if assistant is not None and assistant.role == "assistant" else None
    if not calls or len(calls) != 1 or calls[0].id != result.tool_call_id or calls[0].name != "finish":
        return None
    return calls[0]


# Exchanges to keep before anything harsher is tried, even when they take more than their share.
_MIN_RECENT = 2


class _Compactor:
    """One compaction: builds a candidate, and gives up more context on each escalation."""

    def __init__(self, messages: list[Message], index: WorkspaceIndex, objective: str, step_id: int,
                 level: CompactionLevel,
                 validators: Mapping[str, Draft202012Validator] | None) -> None:
        system, task, self.history = _find_pinned_messages(messages)
        self.pinned = [message for message in (system, task) if message is not None]
        self.render = partial(RunningSummary.render, index, objective, step_id)
        self.summary = self.render()
        self.summary_limit: int | None = None
        self.tail_k = _MIN_RECENT
        self.stripped = False
        self.level = level
        self.validators = validators
        self.reasons = [f"level={level.value}"]

        last = self.history[-1] if self.history else None
        self.check = last if last is not None and (
            last.role == "tool"
            and last.name == "finish"
            and (last.content or "").startswith(CHECK_FAILURE_PREFIX)
        ) else None
        self.user = last if last is not None and last.role == "user" else None
        self.tools = None if self.check is not None else _latest_tool_exchange(self.history)
        self.tool_limit = 1024

    def _note(self, reason: str) -> None:
        if reason not in self.reasons:
            self.reasons.append(reason)

    def keep_recent(self, max_tokens: int) -> None:
        """Keep every recent exchange that fits, so the model need not repeat its reads."""
        used = estimate_messages_tokens([*self.pinned, Message(role="user", content=self.summary)])
        exchanges = 0
        end = len(self.history)
        for start in range(len(self.history) - 1, -1, -1):
            if self.history[start].role != "assistant":
                continue
            used += estimate_messages_tokens(self.history[start:end])
            if used > max_tokens:
                break
            exchanges += 1
            end = start
        self.tail_k = max(_MIN_RECENT, exchanges)

    def candidate(self) -> tuple[list[Message], list[str]] | None:
        """Messages at the current level and what they retain; None if a failed check lost its call."""
        tail = _find_tail_window(self.history, self.tail_k)
        if self.stripped:
            tail = _strip_tool_contents(tail)
            if self.check is not None and tail:
                # The check failure is the reason the model must continue; keep
                # its diagnostics rather than replacing them with a short header.
                tail[-1] = self.check
            elif self.tools is not None and tail:
                results = self.tools[1]
                tail[-len(results):] = _compact_tool_results(results, self.tool_limit)

        messages = [*self.pinned, Message(role="user", content=self.summary)]
        retained = []
        if self.tail_k == 0 and self.check is not None:
            # Retain the tool result with a small, valid finish call. This avoids
            # promoting untrusted check output into a higher-trust user message.
            call = _pending_finish_call(self.history, self.check)
            if call is None:
                return None
            args = {"message": "[finish message omitted during compaction]"}
            call = replace(call, arguments=args, arguments_raw=json.dumps(args))
            messages.extend([Message(role="assistant", tool_calls=[call]), self.check])
            retained.append("retained_failed_check")
        elif self.tail_k == 0 and self.tools is not None:
            messages.extend(_compact_tool_exchange(self.tools, self.tool_limit, self.validators))
            retained.append("retained_latest_tool_results")
        messages.extend(tail)
        if self.user is not None and (not tail or tail[-1] is not self.user):
            messages.append(self.user)
            retained.append("retained_latest_user")
        if self.stripped:
            retained.append("stripped_tool_contents")
        return messages, retained

    def drop_history(self) -> bool:
        """Keep fewer recent exchanges, then only their outlines, then none."""
        if self.tail_k > 1:
            self.tail_k -= 1
            self.level = CompactionLevel.AGGRESSIVE
            self.reasons.append("reduced_tail")
        elif self.tail_k == 1 and not self.stripped:
            self.stripped = True
            self.level = CompactionLevel.AGGRESSIVE
        elif self.tail_k >= 1:
            self.tail_k = 0
            self.level = CompactionLevel.EMERGENCY
        else:
            return False
        return True

    def shorten_summary(self) -> bool:
        if self.summary_limit == 0:
            return False
        self.summary_limit = 10 if self.summary_limit is None else 0
        self.summary = self.render(max_items=self.summary_limit)
        self._note("reduced_summary")
        return True

    def shorten_latest(self) -> bool:
        """Shorten what the model must still answer: a failed check, or its last tool results."""
        # Check output is untrusted tool data and must stay paired with its
        # finish call, but retaining it in full can itself prevent recovery.
        feedback = (self.check.content or "").encode("utf-8") if self.check else b""
        if self.check is not None and len(feedback) > 256:
            marker = b"\n[check feedback omitted during compaction]\n"
            head = 96
            tail = max(0, len(feedback) // 2 - head - len(marker))
            shortened = feedback[:head] + marker + (feedback[-tail:] if tail else b"")
            self.check = replace(self.check, content=shortened.decode("utf-8", errors="ignore"))
            self._note("shortened_failed_check")
            return True
        if self.tools is not None and self.tool_limit > 128:
            self.tool_limit = max(128, self.tool_limit // 2)
            self._note("shortened_latest_tool_results")
            return True
        return False


def compact_messages(
    messages: list[Message],
    workspace_index: WorkspaceIndex,
    objective: str,
    budget_tokens: int,
    step_id: int = 0,
    fixed_context_tokens: int = 0,
    tool_validators: Mapping[str, Draft202012Validator] | None = None,
) -> tuple[list[Message], CompactionLevel, list[str]]:
    """Compact a message list to fit within budget.

    Returns:
        (compacted_messages, level_applied, reason_codes)

    Raises:
        ContextOverflowError: If even emergency compaction can't fit.
    """
    unchanged = list(messages), CompactionLevel.NONE, []
    estimated = estimate_messages_tokens(messages) + fixed_context_tokens
    level = determine_compaction_level(estimated, budget_tokens)
    if level == CompactionLevel.NONE:
        return unchanged

    state = _Compactor(messages, workspace_index, objective, step_id, level, tool_validators)
    state.keep_recent(budget_tokens // 2 - fixed_context_tokens)
    while True:
        built = state.candidate()
        if built is None:
            raise ContextOverflowError(estimated, budget_tokens)
        candidate, retained = built
        tokens = estimate_messages_tokens(candidate) + fixed_context_tokens
        if tokens <= budget_tokens and (tokens <= estimated or estimated > budget_tokens):
            return candidate, state.level, [*state.reasons, f"tail_k={state.tail_k}", *retained]
        if state.drop_history():
            continue
        if state.shorten_summary():
            continue
        if estimated <= budget_tokens:
            return unchanged
        if not state.shorten_latest():
            raise ContextOverflowError(tokens, budget_tokens)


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
    "CHECK_FAILURE_PREFIX",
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
