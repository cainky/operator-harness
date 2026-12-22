"""Event types for run logging."""

import itertools
from datetime import UTC, datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

# Thread-safe event counter using itertools.count()
_event_counter = itertools.count(1)


def reset_event_counter() -> None:
    """Reset the event counter. Useful for testing."""
    global _event_counter
    _event_counter = itertools.count(1)


def _next_event_id() -> int:
    """Get the next monotonic event ID."""
    return next(_event_counter)


class StopReason(str, Enum):
    """Reasons for run termination."""

    SUCCESS = "success"
    NEEDS_INPUT = "needs_input"
    ABORT = "abort"
    LOOP = "loop"
    BUDGET = "budget"
    PROTOCOL_VIOLATION = "protocol_violation"
    ERROR = "error"
    USER_ABORT = "user_abort"
    CHECK_FAILED = "check_failed"


class BaseEvent(BaseModel):
    """Base class for all events."""

    event: str
    event_id: int = Field(default_factory=_next_event_id)
    run_id: str
    timestamp: str = Field(
        default_factory=lambda: datetime.now(UTC).isoformat()
    )
    step_id: int | None = None
    span_id: str | None = None
    parent_span_id: str | None = None

    def to_jsonl(self) -> str:
        """Serialize to compact JSON for JSONL output."""
        return self.model_dump_json(exclude_none=True)


class RunStartEvent(BaseEvent):
    """Event emitted at the start of a run."""

    event: str = "run_start"
    schema_version: str
    core_api_version: int | None = None
    workspace_root: str
    source_workspace: str | None = None
    mode: str
    model: str
    tool_schema_hash: str | None = None
    continued_from: str | None = None


class RunEndEvent(BaseEvent):
    """Event emitted at the end of a run."""

    event: str = "run_end"
    stop_reason: StopReason
    total_steps: int
    total_tool_calls: int
    total_tokens: int
    wall_time_s: float
    final_message: str | None = None
    budget_reason: str | None = None
    total_spend_usd: float | None = None  # only present when a spend budget was set
    checks: str | None = None  # passed, failed, not_run or interrupted; absent when not configured


class ModelRequestEvent(BaseEvent):
    """Event emitted when sending a request to the model."""

    event: str = "model_request"
    model: str
    provider: str
    message_count: int
    context_bytes: int
    tools_provided: int
    messages_artifact: str | None = None


class ModelResponseEvent(BaseEvent):
    """Event emitted when receiving a response from the model."""

    event: str = "model_response"
    finish_reason: str
    provider_finish_reason: str | None = None
    tool_calls: int
    content_length: int
    usage_prompt_tokens: int | None = None
    usage_completion_tokens: int | None = None
    latency_ms: float
    raw_response_artifact: str | None = None


class ToolCallEvent(BaseEvent):
    """Event emitted when a tool is called."""

    event: str = "tool_call"
    tool_call_id: str
    tool: str
    args_summary: dict[str, Any]
    args_artifact: str | None = None


class ToolResultEvent(BaseEvent):
    """Event emitted when a tool returns a result."""

    event: str = "tool_result"
    tool_call_id: str
    tool: str
    success: bool
    error_code: str | None = None
    exit_code: int | None = None
    result_summary: str
    result_artifact: str | None = None
    bytes_read: int | None = None
    bytes_written: int | None = None
    duration_ms: float
    truncated: bool
    # Redaction metadata (set when --redact-artifacts is enabled)
    redaction_applied: bool | None = None
    redaction_counts: dict[str, int] | None = None
    redaction_warnings: list[str] | None = None


class PolicyDecisionEvent(BaseEvent):
    """Event emitted when a policy decision is made."""

    event: str = "policy_decision"
    tool: str
    decision: str
    reason_codes: list[str]
    resolved_executable: str | None = None


class SpendEvent(BaseEvent):
    """Event emitted for every payment attempt (including denied ones)."""

    event: str = "spend"
    tool_call_id: str
    url: str  # sanitized: no query string, fragment or userinfo
    verdict: str  # ok | caution | do_not_pay (from the signer backend, not the model)
    policy_decision: str
    quoted_usd: float
    settled_usd: float | None = None
    network: str
    pay_to: str
    tx_hash: str | None = None
    settlement_status: str  # mock | settled | failed | mismatch | not_attempted
    cumulative_usd: float


class UserPromptEvent(BaseEvent):
    """Event emitted when user input is requested."""

    event: str = "user_prompt"
    prompt_kind: str
    tool: str | None = None
    default_action: str


class UserResponseEvent(BaseEvent):
    """Event emitted when user provides a response."""

    event: str = "user_response"
    response: str
    prompt_kind: str


class CompactionEvent(BaseEvent):
    """Event emitted when context compaction occurs."""

    event: str = "compaction"
    level: str
    before_tokens: int
    after_tokens: int
    messages_before: int
    messages_after: int
    reason_codes: list[str]
    tail_k: int
    files_tracked: int
    budget_tokens: int
    cadence_triggered: bool = False
    stripped_tool_contents: bool = False


class ErrorEvent(BaseEvent):
    """Event emitted when an error occurs."""

    event: str = "error"
    error_type: str
    error_message: str
    recoverable: bool
