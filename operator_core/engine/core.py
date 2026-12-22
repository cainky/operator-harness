"""Agent engine with state machine and step loop."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import math
import re
import socket
import threading
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from enum import Enum
from itertools import islice
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from operator_core import spend as _spend
from operator_core._async_cleanup import (
    SKIPPED_ON_CANCEL,
    await_cleanup,
    call_unless_cancelled,
    retry_cleanup,
    run_owned_sync,
)
from operator_core._json_values import validate_json_values
from operator_core.chat.context import estimate_messages_tokens, estimate_tool_schemas_tokens
from operator_core.chat.errors import ContextOverflowError
from operator_core.engine.checks import (
    DEFAULT_CHECK_TIMEOUT_S,
    CheckFailureSummary,
    validate_done_checks,
)
from operator_core.engine.compaction import (
    CHECK_FAILURE_PREFIX,
    CompactionLevel,
    WorkspaceIndex,
    compact_messages,
    determine_compaction_level,
    extract_objective,
    format_cmd_summary,
)
from operator_core.engine.repair_hints import format_error_with_hint
from operator_core.events import (
    CompactionEvent,
    ErrorEvent,
    ModelRequestEvent,
    ModelResponseEvent,
    PolicyDecisionEvent,
    RunEndEvent,
    RunStartEvent,
    SpendEvent,
    StopReason,
    ToolCallEvent,
    ToolResultEvent,
)
from operator_core.isolated_workspace import (
    UnrepresentableDirectoryError,
    UnrepresentablePermissionsError,
)
from operator_core.policy.classifier import (
    MAX_CLASSIFIER_ARGUMENTS,
    MAX_CLASSIFIER_CHARACTERS,
)
from operator_core.policy.display import content_preview, show_command, visible
from operator_core.policy.engine import PolicyDecision, PolicyEngine
from operator_core.provider import (
    CompletionResult,
    FinishReason,
    LLMProvider,
    Message,
    ToolCall,
    ToolSchema,
    _normalize_usage,
    _read_provider_field,
)
from operator_core.provider._http import MAX_PROVIDER_RESPONSE_BYTES
from operator_core.provider.text_tool_fallback import (
    make_fallback_id,
    parse_tool_call_from_text,
    validate_text_tool_fallback,
    validate_tool_name,
)
from operator_core.redaction import RedactionInfo, Redactor
from operator_core.run_log import RunLog
from operator_core.runners import NativeRunner, Runner
from operator_core.runners.base import normalize_command_result, redact_command_result
from operator_core.sensitive import SensitivePathChecker
from operator_core.tools.base import ToolResult
from operator_core.tools.command import COMMAND_FAILED, KILL_FAILED, CmdResult
from operator_core.tools.filesystem import (
    ApplyPatchResult,
    DeleteResult,
    ListDirResult,
    ReadResult,
    WriteResult,
    apply_patch,
    delete_file,
    list_dir,
    read_file,
    write_file,
)


class EngineState(str, Enum):
    """States in the engine state machine."""

    INIT = "init"
    READY = "ready"
    THINKING = "thinking"
    DISPATCH = "dispatch"
    EXECUTING = "executing"
    CHECK_BUDGETS = "check_budgets"
    DONE = "done"
    NEEDS_INPUT = "needs_input"
    ERROR = "error"


class ExitCode(int, Enum):
    """Exit codes for engine completion."""

    SUCCESS = 0
    ERROR = 1
    NEEDS_INPUT = 2
    LOOP_DETECTED = 3
    BUDGET_EXCEEDED = 4
    USER_ABORT = 5
    PROTOCOL_VIOLATION = 6
    MODEL_ABORT = 7
    CHECK_FAILED = 8


def _finite_nonnegative(value: object) -> bool:
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value) and value >= 0
    except OverflowError:
        return False


@dataclass
class BudgetConfig:
    """Budget configuration for the engine."""

    max_steps: int = 50
    max_tool_calls: int = 100
    max_wall_time_s: float = 600
    max_consecutive_failures: int = 5
    max_total_failures: int = 20
    max_tool_calls_per_step: int = 8
    max_protocol_violations: int = 3
    max_context_tokens: int = 16_000
    compaction_cadence: int = 5
    # Optional (v1 contract: absent unless set). Caps USD spent through the signer.
    max_spend_usd: float | None = None
    max_output_tokens: int = 4096

    def __post_init__(self) -> None:
        self._validate()

    def _validate(self) -> None:
        for name in ("max_steps", "max_tool_calls", "max_consecutive_failures",
                     "max_total_failures", "max_tool_calls_per_step",
                     "max_protocol_violations", "compaction_cadence"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        for name in ("max_context_tokens", "max_output_tokens"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("max_wall_time_s", "max_spend_usd"):
            value = getattr(self, name)
            if name == "max_spend_usd" and value is None:
                continue
            if not _finite_nonnegative(value):
                raise ValueError(f"{name} must be a finite non-negative number")


@dataclass
class EngineStats:
    """Runtime statistics for the engine."""

    steps: int = 0
    tool_calls: int = 0
    consecutive_failures: int = 0
    total_failures: int = 0
    protocol_violations: int = 0
    start_time: float = 0.0
    total_tokens: int = 0
    compactions: int = 0
    spend_micro: int = 0  # integer micro-USD: exact arithmetic, no float drift

    @property
    def spend_usd(self) -> float:
        return _spend.from_micro(self.spend_micro)


# Stop tools that terminate the agent loop
STOP_TOOLS = frozenset({"finish", "need_input", "abort"})
_DEADLINE_NOT_STARTED = object()


def _canonicalize_args(args: dict[str, Any]) -> str:
    """Canonicalize tool arguments for hashing.

    Produces a deterministic string representation by sorting keys.
    """
    return json.dumps(args, sort_keys=True, separators=(",", ":"))


def _compute_tool_call_hash(tool_name: str, args: dict[str, Any]) -> str:
    """Compute hash of tool call for loop detection."""
    canonical = f"{tool_name}:{_canonicalize_args(args)}"
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


_LOOP_WINDOW = 6  # enough for 3 repetitions of a 2-step cycle


class AgentEngine:
    """Orchestrate one run and close its owned resources at the end."""

    def __init__(
        self,
        provider: LLMProvider,
        workspace: Path,
        run_log: RunLog,
        policy: PolicyEngine,
        budget: BudgetConfig | None = None,
        model: str = "",
        system_prompt: str | None = None,
        confirmation_callback: Callable[[str, str], Awaitable[bool]] | None = None,
        runner: Runner | None = None,
        check_runner: Runner | None = None,
        text_tool_fallback: str = "auto",
        allow_sensitive: bool = False,
        redact_artifacts: bool = False,
        signer: _spend.SignerBackend | None = None,
        done_checks: Sequence[Sequence[str]] | None = None,
        max_check_rounds: int = 3,
        check_timeout_s: float = DEFAULT_CHECK_TIMEOUT_S,
        finalize_success: Callable[[], None] | None = None,
        before_finalize_success: Callable[[], Awaitable[None]] | None = None,
        prepare_check_workspace: Callable[[], Path] | None = None,
        source_workspace: Path | None = None,
    ):
        """Initialize the agent engine.

        Args:
            provider: LLM provider for chat completions
            workspace: Workspace root directory
            source_workspace: Original project root for an isolated workspace, if any.
            run_log: Run log for event recording
            policy: Policy engine for authorization
            budget: Budget configuration (uses defaults if None)
            model: Model identifier to use
            system_prompt: Optional system prompt override
            confirmation_callback: Async callback for policy prompts; only True approves.
            runner: Command execution backend (default NativeRunner)
            prepare_check_workspace: Optional snapshot factory for each check round.
            text_tool_fallback: "off", "on", or "auto" (default "auto")
                Controls fallback parsing of tool calls from text content
                when models output JSON instead of structured tool_calls.
            allow_sensitive: If True, disable sensitive path blocking
            redact_artifacts: If True, scrub credentials from command output
            signer: Optional payment backend. When set, the x402_pay tool is
                exposed to the model. The engine never holds keys.
            done_checks: Operator-supplied argv lists run by the engine after the
                model calls finish. All must exit 0 for the run to succeed. They come
                from the operator, never the model, and run through the same runner.
            max_check_rounds: Times a failed check may bounce the model back to work
                before the run ends as CHECK_FAILED.
            check_timeout_s: Per-check timeout.
        """
        try:
            validated_checks = validate_done_checks(done_checks)
        except ValueError as exc:
            raise ValueError(f"done_checks: {exc}") from exc
        if type(max_check_rounds) is not int or max_check_rounds < 0:
            raise ValueError("max_check_rounds must be a non-negative integer")
        if not _finite_nonnegative(check_timeout_s) or check_timeout_s <= 0:
            raise ValueError("check_timeout_s must be a finite positive number")
        text_tool_fallback = validate_text_tool_fallback(text_tool_fallback)

        self.provider = provider
        self.workspace = workspace.resolve()
        self.source_workspace = source_workspace
        self.run_log = run_log
        self.policy = policy
        self.budget = budget if budget is not None else BudgetConfig()
        self.budget._validate()
        self.model = model
        self.system_prompt = system_prompt or self._default_system_prompt()
        self.confirmation_callback = confirmation_callback
        self.runner = runner if runner is not None else NativeRunner()
        self.check_runner = check_runner if check_runner is not None else self.runner
        self.prepare_check_workspace = prepare_check_workspace
        self.text_tool_fallback = text_tool_fallback
        self._sensitive: SensitivePathChecker | None = (
            None if allow_sensitive else SensitivePathChecker(self.workspace)
        )
        self._redactor: Redactor | None = Redactor() if redact_artifacts else None
        self.signer = signer
        self.done_checks = validated_checks
        self.max_check_rounds = max_check_rounds
        self.check_timeout_s = check_timeout_s
        self.finalize_success = finalize_success
        self.before_finalize_success = before_finalize_success
        self._check_rounds = 0
        self._checks_outcome: str | None = "not_run" if self.done_checks else None
        self._started = False
        self._resources_closed = False
        self._cancelled_command_worker: asyncio.Task | None = None

        self._state = EngineState.INIT
        self._stats = EngineStats()
        self._messages: list[Message] = []
        self._recent_tool_hashes: list[str] = []  # Last _LOOP_WINDOW steps
        self._exit_code: ExitCode | None = None
        self._budget_reason: str | None = None
        self._final_message: str | None = None
        self._step_id = 0
        self._workspace_index = WorkspaceIndex()
        self._objective: str = ""
        self._last_compaction_step: int = 0
        self._tool_validators: dict[str, Draft202012Validator] = {}

    def _default_system_prompt(self) -> str:
        """Return the default system prompt."""
        return f"""You are an AI assistant with access to tools for file operations and command execution.

Workspace: {self.workspace}

Available tools:
- read_file: Read file contents
- write_file: Write content to a file
- list_dir: List directory contents
- delete_file: Delete a file
- apply_patch: Apply a unified diff patch
- run_cmd: Execute a program with an argument array; no shell is started automatically
- finish: Complete the task with a final message
- need_input: Request clarification from the user
- abort: Abort the task with an error message

Rules:
1. Always use tools through proper tool calls, not by describing actions.
2. When you complete a task, call the finish tool with a summary.
3. If you need user input, call need_input.
4. If you cannot proceed, call abort.
5. Stop tools (finish, need_input, abort) must be the ONLY tool call when used.
"""

    @property
    def state(self) -> EngineState:
        """Current engine state."""
        return self._state

    @property
    def stats(self) -> EngineStats:
        """Current engine statistics."""
        return self._stats

    def _get_tool_schemas(self) -> list[ToolSchema]:
        """Get tool schemas for the LLM."""
        tools = self._base_tool_schemas()
        if self.signer is not None:
            # Only exposed when a signer is configured, so default runs keep the
            # exact v1 tool surface.
            tools.insert(-3, ToolSchema(
                name="x402_pay",
                description=(
                    "Pay for an x402 (HTTP 402) endpoint through the run's spending "
                    "wallet. The wallet is outside your control: it quotes the price, "
                    "may refuse the payment, and enforces a hard USD cap."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "url": {"type": "string", "description": "http(s) URL of the paid endpoint"},
                        "max_price_usd": {
                            "type": "number",
                            "description": "Refuse if the quoted price is higher than this",
                        },
                    },
                    "required": ["url"],
                },
            ))
        return tools

    def _base_tool_schemas(self) -> list[ToolSchema]:
        return [
            ToolSchema(
                name="read_file",
                description="Read the contents of a file.",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Path to the file to read"},
                        "start_line": {"type": "integer", "minimum": 1, "description": "Line to start from (1-indexed)", "default": 1},
                        "max_lines": {"type": "integer", "minimum": 0, "description": "Maximum lines to return", "default": 200},
                    },
                    "required": ["path"],
                },
            ),
            ToolSchema(
                name="write_file",
                description="Write content to a file. Creates parent directories as needed.",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Path to the file to write"},
                        "content": {"type": "string", "description": "Content to write"},
                    },
                    "required": ["path", "content"],
                },
            ),
            ToolSchema(
                name="list_dir",
                description="List directory contents.",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Path to directory (use '.' for workspace root)"},
                    },
                    "required": ["path"],
                },
            ),
            ToolSchema(
                name="delete_file",
                description="Delete a file.",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Path to the file to delete"},
                    },
                    "required": ["path"],
                },
            ),
            ToolSchema(
                name="apply_patch",
                description="Apply a unified diff patch to a file.",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Path to the file to patch"},
                        "patch": {"type": "string", "description": "Unified diff format patch"},
                        "expected_hash": {"type": "string", "description": "Expected file hash before patching"},
                    },
                    "required": ["path", "patch"],
                },
            ),
            ToolSchema(
                name="run_cmd",
                description="Execute a program from an argument array; no shell is started automatically.",
                parameters={
                    "type": "object",
                    "properties": {
                        "cmd": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Executable followed by arguments; shell operators are literal unless a shell is explicitly invoked.",
                        },
                        "cwd": {"type": "string", "description": "Working directory (default '.')", "default": "."},
                        "timeout_s": {"type": "integer", "description": "Timeout in seconds", "default": 60},
                    },
                    "required": ["cmd"],
                },
            ),
            ToolSchema(
                name="finish",
                description="Complete the task. Must be the only tool call in the response.",
                parameters={
                    "type": "object",
                    "properties": {
                        "message": {"type": "string", "description": "Final summary message"},
                    },
                    "required": ["message"],
                },
            ),
            ToolSchema(
                name="need_input",
                description="Request clarification from user. Must be the only tool call in the response.",
                parameters={
                    "type": "object",
                    "properties": {
                        "question": {"type": "string", "description": "Question to ask the user"},
                    },
                    "required": ["question"],
                },
            ),
            ToolSchema(
                name="abort",
                description="Abort the task with an error. Must be the only tool call in the response.",
                parameters={
                    "type": "object",
                    "properties": {
                        "reason": {"type": "string", "description": "Reason for aborting"},
                    },
                    "required": ["reason"],
                },
            ),
        ]

    def _record_policy_decision(self, tool: str, policy_result: Any) -> PolicyDecision:
        """Record a validated decision, denying unrecognized policy outcomes."""
        decision = policy_result.decision
        reason_codes = policy_result.reason_codes
        if not isinstance(decision, PolicyDecision):
            decision = PolicyDecision.DENY
            reason_codes = [*reason_codes, "invalid_policy_decision"]
        self.run_log.write(
            PolicyDecisionEvent(
                run_id=self.run_log.run_id,
                step_id=self._step_id,
                tool=tool,
                decision=decision.value,
                reason_codes=reason_codes,
            )
        )
        return decision

    async def _policy_gate(
        self, tool: str, policy_result: Any, default_prompt: str, noun: str,
        details: str = "",
    ) -> tuple[str, str] | None:
        """Return a denial or None after logging and resolving the policy decision."""
        decision = self._record_policy_decision(tool, policy_result)
        if decision == PolicyDecision.HARD_DENY:
            return ("POLICY_DENIED", f"{noun} denied by policy")
        if decision == PolicyDecision.DENY:
            return ("POLICY_DENIED", f"{noun} denied (non-interactive)")
        if decision == PolicyDecision.PROMPT:
            if self.confirmation_callback is None:
                return ("POLICY_DENIED", "Confirmation required but no callback available")
            # The approver must see exactly what runs: the full, escaped details
            # always follow the policy's one-line question.
            message = policy_result.prompt_message or default_prompt
            if details:
                message = f"{message}\n{details}"
            allowed = await self.confirmation_callback(tool, message)
            if allowed is not True:
                return ("USER_DENIED", f"User denied {noun.lower()}")
        return None

    def _write_spend(
        self,
        tool_call: ToolCall,
        quote: _spend.Quote,
        decision: str,
        status: str,
        settled_usd: float | None = None,
        tx_hash: str | None = None,
    ) -> None:
        self.run_log.write(
            SpendEvent(
                run_id=self.run_log.run_id,
                step_id=self._step_id,
                tool_call_id=tool_call.id,
                url=quote.url,
                verdict=quote.verdict,
                policy_decision=decision,
                quoted_usd=quote.quoted_usd,
                settled_usd=settled_usd,
                network=quote.network,
                pay_to=quote.pay_to,
                tx_hash=tx_hash,
                settlement_status=status,
                cumulative_usd=self._stats.spend_usd,
            )
        )

    def _interrupt_signer(self) -> None:
        try:
            interrupt = getattr(self.signer, "cancel_pending", None)
            if callable(interrupt):
                interrupt()
        except Exception:
            pass  # Best effort; cancellation must still close owned resources.

    async def _run_signer_call(
        self, call: Callable, argument: Any,
    ) -> tuple[Any, BaseException | None, str | None]:
        """Keep signer work owned until its outcome is known, even on cancellation."""
        cancelled_event = threading.Event()
        worker = asyncio.create_task(
            asyncio.to_thread(call_unless_cancelled, cancelled_event, call, argument)
        )
        try:
            done, _ = await asyncio.wait({worker}, timeout=self._wall_time_left())
            if not done:
                cancelled_event.set()
                self._mark_wall_time_expired()
                self._interrupt_signer()
                result, error, cancelled = await await_cleanup(worker)
                return result, error, "cancelled" if cancelled else "timeout"
            return worker.result(), None, None
        except asyncio.CancelledError:
            cancelled_event.set()
            self._interrupt_signer()
            result, error, _ = await await_cleanup(worker)
            return result, error, "cancelled"
        except Exception as exc:
            return None, exc, None

    async def _execute_payment(self, tool_call: ToolCall) -> ToolResult:
        """Quote -> budget check -> policy -> pay, logging a spend event throughout."""
        args = tool_call.arguments
        signer = self.signer
        if signer is None:
            return ToolResult(
                success=False,
                error_code="SPEND_DISABLED",
                error_message="No payment wallet is configured for this run",
            )
        raw_url = args.get("url")
        url = _spend.sanitize_url(raw_url) if isinstance(raw_url, str) else None
        if url is None:
            return ToolResult(
                success=False, error_code="INVALID_URL",
                error_message="url must be an http(s) URL",
            )
        remaining = self._wall_time_left()
        if remaining <= 0:
            self._wall_time_expired()
            return ToolResult(success=False, error_code="TIMEOUT",
                              error_message="Run wall-time budget expired")
        refusal = await _spend.target_refusal_bounded(
            url,
            resolve=bool(getattr(signer, "makes_network_requests", False)),
            resolver=getattr(signer, "resolver", None) or socket.getaddrinfo,
            timeout_s=min(_spend.DNS_LOOKUP_TIMEOUT_S, remaining),
        )
        if self._wall_time_expired():
            return ToolResult(success=False, error_code="TIMEOUT",
                              error_message="Run wall-time budget expired")
        if refusal is not None:
            return ToolResult(success=False, error_code="TARGET_REFUSED", error_message=refusal)
        cap = args.get("max_price_usd")
        if cap is not None and not _spend.is_finite_usd(cap):
            return ToolResult(
                success=False, error_code="INVALID_ARGS",
                error_message="max_price_usd must be a non-negative number",
            )

        quote, quote_error, stop_reason = await self._run_signer_call(
            lambda value: self._call_before_deadline(signer.quote, value), url
        )
        if stop_reason == "cancelled":
            raise asyncio.CancelledError
        if stop_reason == "timeout":
            return ToolResult(success=False, error_code="TIMEOUT",
                              error_message="Run wall-time budget expired")
        if quote is _DEADLINE_NOT_STARTED:
            self._wall_time_expired()
            return ToolResult(success=False, error_code="TIMEOUT",
                              error_message="Run wall-time budget expired")
        if quote_error is not None:
            quote = _spend.Quote(url=url, verdict=_spend.VERDICT_DO_NOT_PAY, quoted_usd=0.0,
                                 network="", pay_to="",
                                 findings=(f"quote_error:{type(quote_error).__name__}",))
        quote = _checked_quote(quote, url)

        def denied(code: str, message: str, decision: str) -> ToolResult:
            self._write_spend(tool_call, quote, decision, _spend.STATUS_NOT_ATTEMPTED)
            return _spend.PaymentResult(
                success=False, error_code=code, error_message=message, url=quote.url,
                remaining_usd=self._remaining_spend(),
            )

        if self._wall_time_expired():
            return denied("TIMEOUT", "Run wall-time budget expired", _spend.DECISION_DENY)

        # Budget checks come first: no point prompting for a payment we can't make.
        quoted_micro = _spend.to_micro(quote.quoted_usd)
        remaining = self._remaining_spend()
        if remaining is not None and quoted_micro > _spend.to_micro(remaining):
            return denied("BUDGET_EXCEEDED",
                          f"Quote ${quote.quoted_usd:.4f} exceeds remaining spend budget "
                          f"${remaining:.4f}", _spend.DECISION_BUDGET_EXCEEDED)
        if cap is not None and quoted_micro > _spend.to_micro(cap):
            return denied("PRICE_TOO_HIGH",
                          f"Quote ${quote.quoted_usd:.4f} exceeds your max_price_usd ${cap:.4f}",
                          _spend.DECISION_DENY)

        policy_result = self.policy.check_payment(quote.verdict)
        policy_decision = self._record_policy_decision("x402_pay", policy_result)
        decision = _spend.DECISION_ALLOW
        if policy_decision == PolicyDecision.HARD_DENY:
            return denied("POLICY_DENIED", "Payment denied by policy", _spend.DECISION_HARD_DENY)
        if policy_decision == PolicyDecision.DENY:
            return denied("POLICY_DENIED", "Payment denied (non-interactive)", _spend.DECISION_DENY)
        if policy_decision == PolicyDecision.PROMPT:
            if self.confirmation_callback is None:
                return denied("POLICY_DENIED", "Confirmation required but no callback available",
                              _spend.DECISION_DENY)
            message = (f"Pay ${quote.quoted_usd:.4f} ({visible(quote.network)}) to "
                       f"{visible(quote.pay_to)} for {visible(quote.url)}? "
                       f"Verdict: {visible(quote.verdict)}")
            if quote.findings:
                message += "\nFindings: " + ", ".join(visible(f) for f in quote.findings)
            if await self.confirmation_callback("x402_pay", message) is not True:
                return denied("USER_DENIED", "User denied payment", _spend.DECISION_PROMPT_DENIED)
            decision = _spend.DECISION_PROMPT_APPROVED

        if self._wall_time_expired():
            return denied("TIMEOUT", "Run wall-time budget expired", decision)
        outcome, pay_error, stop_reason = await self._run_signer_call(
            lambda value: self._call_before_deadline(signer.authorize_and_pay, value), quote
        )
        if outcome is _DEADLINE_NOT_STARTED or outcome is SKIPPED_ON_CANCEL:
            if outcome is _DEADLINE_NOT_STARTED or stop_reason == "timeout":
                self._wall_time_expired()
                result = denied("TIMEOUT", "Run wall-time budget expired", decision)
            else:
                result = denied("CANCELLED", "Payment cancelled before it started", decision)
            if stop_reason == "cancelled":
                raise asyncio.CancelledError
            return result
        if pay_error is not None:
            # We cannot tell whether money moved. Count the quote as spent so the budget
            # stays conservative, and flag the settlement as a mismatch.
            outcome = _spend.PayOutcome(_spend.STATUS_MISMATCH, settled_usd=quote.quoted_usd,
                                        error=f"signer error: {type(pay_error).__name__}")
        status, settled, tx_hash = _checked_outcome(outcome, quote)
        if status in _spend.SPENT_STATUSES:
            settled_micro = _spend.to_micro(settled)
            if status == _spend.STATUS_MISMATCH or settled_micro != quoted_micro:
                status = _spend.STATUS_MISMATCH
                # Any settlement discrepancy is uncertain. Charge at least the
                # approved quote so a low/refunded report cannot replenish budget;
                # retain a larger reported outflow so it still counts in full.
                settled_micro = max(settled_micro, quoted_micro)
                settled = _spend.from_micro(settled_micro)
            self._stats.spend_micro += settled_micro
        self._write_spend(tool_call, quote, decision, status,
                          settled_usd=settled, tx_hash=tx_hash)
        if stop_reason == "cancelled":
            raise asyncio.CancelledError
        ok = status in (_spend.STATUS_MOCK, _spend.STATUS_SETTLED)
        error_message = None
        if not ok:
            error_message = f"settlement {status}"
            try:
                payment_error = getattr(outcome, "error", None)
                if isinstance(payment_error, str) and payment_error:
                    error_message = _LOG_REDACTOR.redact(_safe_signer_text(payment_error[:1000]))[0][:200]
            except Exception:
                pass  # The settlement event is already recorded; retain a safe fallback.
        return _spend.PaymentResult(
            success=ok,
            error_code=None if ok else "PAYMENT_FAILED",
            error_message=error_message,
            url=quote.url, settled_usd=settled, tx_hash=tx_hash,
            settlement_status=status, remaining_usd=self._remaining_spend(),
        )

    def _wall_time_left(self) -> float:
        """Return the remaining wall-time budget in seconds."""
        elapsed = time.monotonic() - self._stats.start_time
        return max(0.0, self.budget.max_wall_time_s - elapsed)

    def _call_before_deadline(self, operation: Callable, *args: Any, **kwargs: Any) -> Any:
        """Avoid starting a queued synchronous operation after the run deadline."""
        if self._wall_time_left() <= 0:
            return _DEADLINE_NOT_STARTED
        return operation(*args, **kwargs)

    async def _run_file_tool(self, operation: Callable, result_type: type, **kwargs: Any) -> ToolResult:
        result = await run_owned_sync(self._call_before_deadline, operation, **kwargs)
        if result is _DEADLINE_NOT_STARTED:
            self._wall_time_expired()
            return result_type(success=False, error_code="TIMEOUT",
                               error_message="Run wall-time budget expired")
        return result

    def _wall_time_expired(self) -> bool:
        if time.monotonic() - self._stats.start_time < self.budget.max_wall_time_s:
            return False
        self._mark_wall_time_expired()
        return True

    def _mark_wall_time_expired(self) -> None:
        self._exit_code = ExitCode.BUDGET_EXCEEDED
        self._budget_reason = "max_wall_time_s"
        self._state = EngineState.ERROR
        self._final_message = "Run exceeded its wall-time budget"

    def _remaining_spend(self) -> float | None:
        """USD left under this run's spend budget, or None if no budget is set."""
        if self.budget.max_spend_usd is None:
            return None
        return _spend.from_micro(
            max(_spend.to_micro(self.budget.max_spend_usd) - self._stats.spend_micro, 0)
        )

    def _check_budgets(self) -> tuple[ExitCode, str] | None:
        """Check if any budget is exceeded.

        Returns:
            (ExitCode, budget_reason) if budget exceeded, None to continue.
        """
        # Wall time check
        elapsed = time.monotonic() - self._stats.start_time
        if elapsed >= self.budget.max_wall_time_s:
            return (ExitCode.BUDGET_EXCEEDED, "max_wall_time_s")

        # Steps check
        if self._stats.steps >= self.budget.max_steps:
            return (ExitCode.BUDGET_EXCEEDED, "max_steps")

        # Tool calls check
        if self._stats.tool_calls >= self.budget.max_tool_calls:
            return (ExitCode.BUDGET_EXCEEDED, "max_tool_calls")

        # Consecutive failures check
        if self._stats.consecutive_failures >= self.budget.max_consecutive_failures:
            return (ExitCode.BUDGET_EXCEEDED, "max_consecutive_failures")

        # Total failures check
        if self._stats.total_failures >= self.budget.max_total_failures:
            return (ExitCode.BUDGET_EXCEEDED, "max_total_failures")

        # Protocol violations check
        if self._stats.protocol_violations >= self.budget.max_protocol_violations:
            return (ExitCode.PROTOCOL_VIOLATION, "max_protocol_violations")

        return None

    def _detect_loop(self, tool_calls: list[ToolCall]) -> bool:
        """Check if we're in a tool call loop.

        Detects the same step 3 times in a row, or a 2-step cycle repeated 3 times.

        Args:
            tool_calls: List of tool calls to check.

        Returns:
            True if loop detected, False otherwise.
        """
        if not tool_calls:
            return False

        # Compute hash for this set of tool calls
        combined = "".join(
            _compute_tool_call_hash(tc.name, tc.arguments)
            for tc in tool_calls
        )
        current_hash = hashlib.sha256(combined.encode()).hexdigest()[:16]

        # A loop is the same step 3 times in a row (A A A) or the same 2-step cycle 3
        # times in a row (A B A B A B). Arguments must match exactly, so a model that
        # is making progress (different paths, edits, commands) never trips this.
        self._recent_tool_hashes.append(current_hash)
        del self._recent_tool_hashes[:-_LOOP_WINDOW]
        recent = self._recent_tool_hashes
        for period in (1, 2):
            window = recent[-3 * period:]
            if len(window) == 3 * period and window == window[:period] * 3:
                return True

        return False

    def _validate_stop_tool(self, tool_calls: list[ToolCall]) -> str | None:
        """Validate stop tool usage.

        Stop tools must be the ONLY tool call in a response.

        Args:
            tool_calls: List of tool calls.

        Returns:
            Error message if invalid, None if valid.
        """
        stop_tools_present = [tc for tc in tool_calls if tc.name in STOP_TOOLS]

        if not stop_tools_present:
            return None

        if len(tool_calls) > 1:
            return f"Stop tool '{stop_tools_present[0].name}' must be the only tool call"

        return None

    def _reject_tool_calls(self, message: str) -> None:
        """Keep retry history valid after rejecting an entire tool-call response."""
        assistant = self._messages[-1]
        self._messages[-1] = Message(
            role="assistant", content=assistant.content or "I attempted invalid tool calls."
        )
        self._messages.append(Message(role="user", content=message))

    def _reject_protocol(self, message: str) -> bool:
        """Count an invalid batch; return whether the violation budget is exhausted."""
        self._stats.protocol_violations += 1
        if self._stats.protocol_violations >= self.budget.max_protocol_violations:
            self._exit_code = ExitCode.PROTOCOL_VIOLATION
            self._state = EngineState.ERROR
            return True
        self._reject_tool_calls(message)
        return False

    def _fail_provider_response(self, message: str, *, error_type: str = "invalid_provider_response") -> None:
        self.run_log.write(
            ErrorEvent(run_id=self.run_log.run_id, step_id=self._step_id,
                       error_type=error_type, error_message=message,
                       recoverable=False)
        )
        self._exit_code = ExitCode.ERROR
        self._state = EngineState.ERROR
        self._final_message = message

    async def _execute_tool(self, tool_call: ToolCall) -> ToolResult:
        """Execute a tool call; an unexpected exception becomes a failed ToolResult.

        Model-supplied arguments can be malformed in ways individual tools do not
        anticipate. That must cost the model a failure (counted against the failure
        budgets), not crash the run and leave the log without a run_end event.
        """
        try:
            return await self._dispatch_tool(tool_call)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            error_type = type(exc).__name__
            self.run_log.write(
                ToolResultEvent(
                    run_id=self.run_log.run_id,
                    step_id=self._step_id,
                    tool_call_id=tool_call.id,
                    tool=_loggable(tool_call.name),
                    success=False,
                    error_code="TOOL_EXCEPTION",
                    result_summary=f"Error: TOOL_EXCEPTION: {error_type}",
                    duration_ms=0.0,
                    truncated=False,
                )
            )
            return ToolResult(
                success=False,
                error_code="TOOL_EXCEPTION",
                error_message=f"Tool raised {error_type}; check the arguments",
            )

    async def _dispatch_tool(self, tool_call: ToolCall) -> ToolResult:
        """Execute a single tool call.

        Args:
            tool_call: The tool call to execute.

        Returns:
            ToolResult from the tool execution.
        """
        name = tool_call.name
        log_name = _loggable(name)
        args = tool_call.arguments
        start_time = time.monotonic()

        # Log tool call event
        self.run_log.write(
            ToolCallEvent(
                run_id=self.run_log.run_id,
                step_id=self._step_id,
                tool_call_id=tool_call.id,
                tool=log_name,
                args_summary=_summarize_args(
                    _loggable_payment_args(args) if name == "x402_pay" else args
                ),
            )
        )

        # Execute based on tool name
        result: ToolResult

        validator = self._tool_validators.get(name)
        validation_error = next(validator.iter_errors(args), None) if validator else None
        if validation_error is not None:
            location = ".".join(str(part) for part in validation_error.absolute_path)
            detail = f" at {location}" if location else ""
            result = ToolResult(success=False, error_code="INVALID_ARGS", error_message=(
                f"Tool arguments do not match the schema{detail} ({validation_error.validator})"
            ))

        elif name == "read_file":
            result = await self._run_file_tool(
                read_file, ReadResult,
                path=args.get("path", ""),
                workspace_root=self.workspace,
                start_line=args.get("start_line", 1),
                max_lines=args.get("max_lines", 200),
                sensitive_checker=self._sensitive,
            )

        elif name == "write_file":
            blocked = await self._policy_gate(
                "write_file", self.policy.check_filesystem_tool("write_file"),
                "Allow write operation?", "Operation",
                details=(f"Path: {visible(args.get('path', ''))}\n"
                         f"Content ({len(str(args.get('content', '')))} characters):\n"
                         f"{content_preview(args.get('content', ''))}"),
            )
            if blocked:
                result = WriteResult(success=False, error_code=blocked[0], error_message=blocked[1])
            else:
                result = await self._run_file_tool(
                    write_file, WriteResult,
                    path=args.get("path", ""),
                    content=args.get("content", ""),
                    workspace_root=self.workspace,
                    sensitive_checker=self._sensitive,
                )

        elif name == "list_dir":
            result = await self._run_file_tool(
                list_dir, ListDirResult,
                path=args.get("path", "."),
                workspace_root=self.workspace,
                sensitive_checker=self._sensitive,
            )

        elif name == "delete_file":
            blocked = await self._policy_gate(
                "delete_file", self.policy.check_filesystem_tool("delete_file"),
                "Allow delete operation?", "Operation",
                details=f"Path: {visible(args.get('path', ''))}",
            )
            if blocked:
                result = DeleteResult(success=False, error_code=blocked[0], error_message=blocked[1])
            else:
                result = await self._run_file_tool(
                    delete_file, DeleteResult,
                    path=args.get("path", ""),
                    workspace_root=self.workspace,
                    sensitive_checker=self._sensitive,
                )

        elif name == "apply_patch":
            blocked = await self._policy_gate(
                "apply_patch", self.policy.check_filesystem_tool("apply_patch"),
                "Allow patch operation?", "Operation",
                details=(f"Path: {visible(args.get('path', ''))}\n"
                         f"Patch:\n{content_preview(args.get('patch', ''))}"),
            )
            if blocked:
                result = ApplyPatchResult(
                    success=False, error_code=blocked[0], error_message=blocked[1]
                )
            else:
                result = await self._run_file_tool(
                    apply_patch, ApplyPatchResult,
                    path=args.get("path", ""),
                    patch=args.get("patch", ""),
                    workspace_root=self.workspace,
                    expected_hash=args.get("expected_hash"),
                    sensitive_checker=self._sensitive,
                )

        elif name == "run_cmd":
            cmd = args.get("cmd", [])
            timeout_s = args.get("timeout_s", 60)
            cwd_arg = args.get("cwd", ".")
            arg_error = _validate_run_cmd_args(cmd, timeout_s, cwd_arg)
            if arg_error:
                result = CmdResult(
                    success=False,
                    error_code="INVALID_ARGS",
                    error_message=arg_error,
                )
            else:
                blocked = await self._policy_gate(
                    "run_cmd", self.policy.check_command(cmd),
                    "Allow command?", "Command",
                    details=f"Command: {show_command(cmd)}\nIn: {visible(cwd_arg)}",
                )
                if blocked:
                    result = CmdResult(success=False, error_code=blocked[0], error_message=blocked[1])
                elif (remaining := self._wall_time_left()) <= 0:
                    self._wall_time_expired()
                    result = CmdResult(success=False, error_code="TIMEOUT",
                                       error_message="Run wall-time budget expired")
                else:
                    result = await self._run_runner_command(
                        self.runner,
                        cmd=cmd,
                        workspace_root=self.workspace,
                        cwd=cwd_arg,
                        timeout_s=min(timeout_s, MAX_CMD_TIMEOUT_S, remaining),
                    )

        elif name in STOP_TOOLS:
            field = {"finish": "message", "need_input": "question", "abort": "reason"}[name]
            value = args.get(field)
            if not isinstance(value, str):
                result = ToolResult(success=False, error_code="INVALID_ARGS",
                                    error_message=f"{field} must be a string")
            else:
                self._final_message = value
                result = ToolResult(success=True)

        elif name == "x402_pay" and self.signer is not None:
            result = await self._execute_payment(tool_call)

        else:
            result = ToolResult(
                success=False,
                error_code="UNKNOWN_TOOL",
                error_message=f"Unknown tool: {log_name}",
            )

        # Apply redaction to command output if enabled
        redaction_info: RedactionInfo | None = None
        if self._redactor and isinstance(result, CmdResult):
            redaction_info = redact_command_result(result, self._redactor)

        # Log tool result event
        error_code, code_truncated = _bounded_log_text(result.error_code, 256, keep_tail=False)
        if result.success:
            result_summary, summary_truncated = _bounded_log_text(_summarize_result(result), 2300)
        else:
            summary_code, summary_message = _failure_details(result)
            summary_code, _ = _bounded_log_text(summary_code, 256, keep_tail=False)
            error_message, summary_truncated = _bounded_log_text(summary_message, 2048)
            result_summary = f"Error: {summary_code}: {error_message}"
        duration_ms = (time.monotonic() - start_time) * 1000
        event_kwargs: dict[str, Any] = dict(
            run_id=self.run_log.run_id,
            step_id=self._step_id,
            tool_call_id=tool_call.id,
            tool=log_name,
            success=result.success,
            error_code=error_code,
            result_summary=result_summary,
            duration_ms=duration_ms,
            truncated=code_truncated or summary_truncated,
        )
        if isinstance(result, CmdResult):
            event_kwargs["exit_code"] = result.exit_code
        if redaction_info is not None:
            event_kwargs["redaction_applied"] = redaction_info.applied
            event_kwargs["redaction_counts"] = redaction_info.counts
            if redaction_info.warnings:
                event_kwargs["redaction_warnings"] = redaction_info.warnings

        self.run_log.write(ToolResultEvent(**event_kwargs))

        return result

    def _maybe_compact(self, fixed_tokens: int = 0) -> bool:
        """Check and perform context compaction if needed.

        Returns True if the engine should abort (ContextOverflowError).
        """
        estimated = estimate_messages_tokens(self._messages) + fixed_tokens
        budget = self.budget.max_context_tokens
        level = determine_compaction_level(estimated, budget)

        # Cadence trigger: every N steps if dirty
        cadence_triggered = (
            self._step_id - self._last_compaction_step >= self.budget.compaction_cadence
            and self._workspace_index.dirty
        )

        if level == CompactionLevel.NONE and not cadence_triggered:
            return False
        before_count = len(self._messages)
        before_tokens = estimated

        try:
            new_messages, actual_level, reasons = compact_messages(
                self._messages,
                self._workspace_index,
                self._objective,
                budget,
                step_id=self._step_id,
                force=cadence_triggered,
                fixed_context_tokens=fixed_tokens,
                tool_validators=self._tool_validators,
            )
        except ContextOverflowError as exc:
            self.run_log.write(
                ErrorEvent(
                    run_id=self.run_log.run_id,
                    step_id=self._step_id,
                    error_type="context_overflow",
                    error_message=str(exc),
                    recoverable=False,
                )
            )
            self._exit_code = ExitCode.ERROR
            self._state = EngineState.ERROR
            return True

        if actual_level == CompactionLevel.NONE:
            # A cadence-only summary may be larger than the original history.
            # Keep the dirty index and retry on a later cadence.
            self._last_compaction_step = self._step_id
            return False

        self._messages = new_messages
        self._workspace_index.mark_clean()
        self._last_compaction_step = self._step_id
        self._stats.compactions += 1

        after_tokens = estimate_messages_tokens(self._messages) + fixed_tokens

        # Determine tail_k and stripped from reasons
        tail_k = 2  # default
        stripped = False
        for r in reasons:
            if r.startswith("tail_k="):
                tail_k = int(r.split("=")[1])
            if r == "stripped_tool_contents":
                stripped = True

        self.run_log.write(
            CompactionEvent(
                run_id=self.run_log.run_id,
                step_id=self._step_id,
                level=actual_level.value,
                before_tokens=before_tokens,
                after_tokens=after_tokens,
                messages_before=before_count,
                messages_after=len(self._messages),
                reason_codes=reasons,
                tail_k=tail_k,
                files_tracked=len(self._workspace_index.files),
                budget_tokens=self.budget.max_context_tokens,
                cadence_triggered=cadence_triggered,
                stripped_tool_contents=stripped,
            )
        )
        return False

    def _update_workspace_index(self, tool_call: ToolCall, result: ToolResult) -> None:
        """Update workspace index from a tool result."""
        step = self._step_id

        # Record failures
        if not result.success:
            error_code, error_message = _failure_details(result)
            bounded_code, _ = _bounded_log_text(error_code, 256, keep_tail=False)
            bounded_message, _ = _bounded_log_text(error_message, 2048)
            self._workspace_index.record_failure(
                step, _loggable(tool_call.name), bounded_code or "UNKNOWN", bounded_message or ""
            )
            return

        if isinstance(result, ReadResult) and result.success:
            path = (tool_call.arguments or {}).get("path", "")
            self._workspace_index.record_read(path, result.content_hash, step)

        elif isinstance(result, WriteResult) and result.success:
            path = (tool_call.arguments or {}).get("path", "")
            self._workspace_index.record_write(path, result.new_hash, step)

        elif isinstance(result, ApplyPatchResult) and result.success:
            path = (tool_call.arguments or {}).get("path", "")
            self._workspace_index.record_patch(
                path, result.old_hash, result.new_hash, step
            )

        elif isinstance(result, DeleteResult) and result.success:
            path = (tool_call.arguments or {}).get("path", "")
            self._workspace_index.record_delete(path, step)

        elif isinstance(result, CmdResult) and result.success:
            cmd = (tool_call.arguments or {}).get("cmd", [])
            self._workspace_index.record_cmd(format_cmd_summary(cmd), step)

    def _run_command_before_deadline(self, runner: Runner, kwargs: dict[str, Any]) -> CmdResult:
        remaining = self._wall_time_left()
        if remaining <= 0:
            return CmdResult(success=False, error_code="TIMEOUT",
                             error_message="Run wall-time budget expired")
        kwargs["timeout_s"] = min(kwargs["timeout_s"], remaining)
        return runner.run_cmd(**kwargs)

    async def _run_runner_command(self, runner: Runner, **kwargs) -> CmdResult:
        """Own the command worker and validate its result before either caller uses it."""
        cancelled_event = threading.Event()
        worker = asyncio.create_task(
            asyncio.to_thread(call_unless_cancelled, cancelled_event,
                              self._run_command_before_deadline, runner, kwargs)
        )
        try:
            result = await asyncio.shield(worker)
        except asyncio.CancelledError:
            cancelled_event.set()
            self._cancelled_command_worker = worker
            raise
        except Exception:
            # The runner may have started a process before it failed. Without
            # a result confirming cleanup, no further workspace access is safe.
            return CmdResult(success=False, error_code=KILL_FAILED,
                             error_message="Runner failed unexpectedly; command cleanup was not confirmed")
        return normalize_command_result(result)

    async def run(self, task: str) -> ExitCode:
        """Run the agent loop and finalize resources even when its task is cancelled."""
        if self._started:
            raise RuntimeError("AgentEngine instances support only one run")
        self._started = True
        self._stats.start_time = time.monotonic()
        try:
            self.budget._validate()
            validate_text_tool_fallback(self.text_tool_fallback)
            return await self._run_loop(task)
        except asyncio.CancelledError:
            # Cancellation is not an ordinary provider/tool failure: preserve its
            # propagation, but record a terminal state and close host-side children
            # before handing control back to the caller. In particular, cancelling
            # asyncio.to_thread() does not stop its worker; closing the runner/sign
            # client here is what tears down work that the cancelled await abandoned.
            was_successful = self._exit_code == ExitCode.SUCCESS
            self._exit_code = ExitCode.ERROR
            self._state = EngineState.ERROR
            if was_successful or not self._final_message:
                self._final_message = "Run cancelled"
            try:
                self.run_log.write(
                    ErrorEvent(
                        run_id=self.run_log.run_id,
                        step_id=self._step_id,
                        error_type="run_cancelled",
                        error_message="Run cancelled by caller",
                        recoverable=False,
                    )
                )
            except Exception:
                pass
            self._interrupt_signer()
            _, cleanup_error, _ = await await_cleanup(
                asyncio.to_thread(self._close_runtime_resources)
            )
            if self._cancelled_command_worker is not None:
                # close() requests cancellation for built-in runners, but custom
                # runners may return before their worker exits. Do not release
                # the workspace or return to the caller while it is still active.
                result, worker_error, _ = await await_cleanup(self._cancelled_command_worker)
                self._cancelled_command_worker = None
                if worker_error is not None or (
                    result is not SKIPPED_ON_CANCEL and
                    normalize_command_result(result).error_code in (KILL_FAILED, "INVALID_RUNNER_RESULT")
                ):
                    self._final_message = "Run cancelled; command cleanup was not confirmed"
                    try:
                        self.run_log.write(
                            ErrorEvent(
                                run_id=self.run_log.run_id,
                                step_id=self._step_id,
                                error_type="kill_failed",
                                error_message="Cancelled command cleanup was not confirmed",
                                recoverable=False,
                            )
                        )
                    except Exception:
                        pass
            if cleanup_error is not None:
                raise cleanup_error
            try:
                self._write_run_end()
            except Exception:
                pass
            raise
        except Exception:
            # Unexpected failures (including log I/O errors) must not leave
            # runner or signer resources alive. Preserve the original error.
            self._exit_code = ExitCode.ERROR
            self._state = EngineState.ERROR
            self._final_message = "Run failed unexpectedly"
            try:
                await await_cleanup(asyncio.to_thread(self._close_runtime_resources))
            except Exception:
                pass
            try:
                self._write_run_end()
            except Exception:
                pass
            raise

    async def _run_loop(self, task: str) -> ExitCode:
        """Run the agent loop until completion or budget exceeded.

        Args:
            task: The task description to execute.

        Returns:
            ExitCode indicating how the run completed.
        """
        # Initialize
        self._state = EngineState.INIT
        self._stats = EngineStats(start_time=time.monotonic())
        self._messages = [
            Message(role="system", content=self.system_prompt),
            Message(role="user", content=task),
        ]
        self._recent_tool_hashes = []
        self._exit_code = None
        self._final_message = None
        self._step_id = 0
        self._objective = extract_objective(task)
        self._workspace_index = WorkspaceIndex()
        self._last_compaction_step = 0

        # Log run start
        from operator_core.version import CORE_API_VERSION

        self.run_log.write(
            RunStartEvent(
                run_id=self.run_log.run_id,
                schema_version="1.0",
                core_api_version=CORE_API_VERSION,
                workspace_root=str(self.workspace),
                source_workspace=str(self.source_workspace) if self.source_workspace is not None else None,
                mode=self.policy.mode.value,
                model=self.model,
            )
        )

        self._state = EngineState.READY
        tools = self._get_tool_schemas()
        self._tool_validators = {
            tool.name: Draft202012Validator(tool.parameters) for tool in tools
        }
        tool_tokens = estimate_tool_schemas_tokens(tools)
        # Leave the bulk of a small context for instructions and tool schemas,
        # while bounding provider output by the remaining context estimate.
        output_tokens = min(
            self.budget.max_output_tokens,
            max(1, (self.budget.max_context_tokens - tool_tokens) // 4),
        )
        used_tool_ids: set[str] = set()

        # Main loop
        while True:
            # Check budgets before each step
            self._state = EngineState.CHECK_BUDGETS
            budget_result = self._check_budgets()
            if budget_result:
                if budget_result[1] == "max_wall_time_s":
                    self._mark_wall_time_expired()
                else:
                    self._exit_code, self._budget_reason = budget_result
                    self._state = EngineState.ERROR
                break

            # Thinking - call the LLM
            self._state = EngineState.THINKING
            self._step_id += 1
            self._stats.steps += 1

            # Context compaction check
            if self._maybe_compact(tool_tokens + output_tokens):
                break  # ContextOverflowError — abort

            # Log model request
            self.run_log.write(
                ModelRequestEvent(
                    run_id=self.run_log.run_id,
                    step_id=self._step_id,
                    model=self.model,
                    provider=_provider_name(self.provider),
                    message_count=len(self._messages),
                    context_bytes=sum(len(m.content or "") for m in self._messages),
                    tools_provided=len(tools),
                )
            )

            remaining = max(0.0, self.budget.max_wall_time_s -
                            (time.monotonic() - self._stats.start_time))
            deadline = asyncio.timeout(remaining)
            request_started = time.monotonic()
            try:
                async with deadline:
                    request_messages, request_tools = copy.deepcopy((self._messages, tools))
                    response = await self.provider.chat_completion(
                        messages=request_messages,
                        tools=request_tools,
                        model=self.model,
                        max_tokens=output_tokens,
                    )
                    # Providers may retain their response objects. Detach before
                    # recording history or allowing any callback to yield control.
                    response = copy.deepcopy(response)
            except Exception as e:
                if (deadline.expired() or
                        time.monotonic() - self._stats.start_time >= self.budget.max_wall_time_s):
                    self._mark_wall_time_expired()
                    break
                try:
                    detail = str(e).encode("utf-8", errors="replace").decode("utf-8")
                except Exception:
                    detail = type(e).__name__
                detail = _bounded_log_text(_LOG_REDACTOR.redact(detail)[0], 2048)[0]
                self.run_log.write(
                    ErrorEvent(
                        run_id=self.run_log.run_id,
                        step_id=self._step_id,
                        error_type="provider_error",
                        error_message=detail or "Provider request failed",
                        recoverable=False,
                    )
                )
                self._exit_code = ExitCode.ERROR
                self._state = EngineState.ERROR
                self._final_message = "Provider request failed"
                break

            # A provider may block the event loop or suppress cancellation.
            # Never accept its response as success after the deadline.
            if self._wall_time_expired():
                break

            # Provider metadata is untrusted, including from custom adapters.
            usage = _normalize_usage(_read_provider_field(response, "usage"))
            if usage:
                self._stats.total_tokens += usage.total_tokens

            if not isinstance(response, CompletionResult):
                self._fail_provider_response("Provider returned an invalid response object")
                break
            finish_reason = _read_provider_field(response, "finish_reason")
            if not isinstance(finish_reason, FinishReason):
                self._fail_provider_response("Provider returned an invalid finish reason")
                break

            try:
                # Snapshot provider-owned objects once so validation and dispatch
                # use the same fields, even for custom provider implementations.
                content = response.content
                finish_reason_raw = response.finish_reason_raw
                calls = response.tool_calls
                if not isinstance(calls, list):
                    raise ValueError("provider tool calls are malformed")
                copied_calls = []
                for call in calls:
                    if not isinstance(call, ToolCall):
                        raise ValueError("provider tool calls are malformed")
                    copied_calls.append(ToolCall(
                        id=call.id, name=call.name, arguments=call.arguments,
                        arguments_raw=call.arguments_raw, arguments_error=call.arguments_error,
                    ))
                response = CompletionResult(
                    content=content, tool_calls=copied_calls, finish_reason=finish_reason,
                    finish_reason_raw=finish_reason_raw, usage=usage,
                    latency_ms=_read_provider_field(response, "latency_ms"),
                )
            except Exception:
                self._fail_provider_response("Provider returned invalid response text or tool calls")
                break

            try:
                if any(value is not None and not isinstance(value, str)
                       for value in (response.content, response.finish_reason_raw)):
                    raise ValueError("provider response text must be a string")
                if any(
                    not isinstance(call.name, str)
                    or not isinstance(call.arguments_raw, str)
                    or (call.arguments is not None and not isinstance(call.arguments, dict))
                    or (call.arguments_error is not None and not isinstance(call.arguments_error, str))
                    for call in response.tool_calls
                ):
                    raise ValueError("provider tool calls are malformed")
                validate_json_values(
                    [response.content, response.finish_reason_raw, *(
                        [call.name, call.arguments, call.arguments_raw, call.arguments_error]
                        for call in response.tool_calls
                    )],
                    check_finite=False,
                    max_string_chars=MAX_PROVIDER_RESPONSE_BYTES,
                )
                encoder = json.JSONEncoder(ensure_ascii=True)
                for call in response.tool_calls:
                    if call.arguments is None:
                        continue
                    remaining = MAX_PROVIDER_RESPONSE_BYTES
                    for chunk in encoder.iterencode(call.arguments):
                        remaining -= len(chunk)
                        if remaining < 0:
                            raise ValueError("provider tool arguments exceed the size limit")
            except (UnicodeEncodeError, ValueError, TypeError, RecursionError, OverflowError):
                self._fail_provider_response("Provider returned invalid response text or tool calls")
                break

            # Log model response
            latency = (float(response.latency_ms) if _finite_nonnegative(response.latency_ms)
                       else (time.monotonic() - request_started) * 1000)
            self.run_log.write(
                ModelResponseEvent(
                    run_id=self.run_log.run_id,
                    step_id=self._step_id,
                    finish_reason=response.finish_reason.value,
                    provider_finish_reason=response.finish_reason_raw,
                    tool_calls=len(response.tool_calls),
                    content_length=len(response.content or ""),
                    usage_prompt_tokens=usage.prompt_tokens if usage else None,
                    usage_completion_tokens=usage.completion_tokens if usage else None,
                    latency_ms=latency,
                )
            )

            # A failed or truncated response is not safe to dispatch, even if
            # it happens to contain tool calls.
            if response.finish_reason in (FinishReason.LENGTH, FinishReason.ERROR):
                truncated = response.finish_reason == FinishReason.LENGTH
                self._fail_provider_response(
                    "Provider response was truncated before completion" if truncated
                    else "Provider reported a failed response",
                    error_type="provider_response_truncated" if truncated else "provider_response_failed",
                )
                break

            # Add assistant message to history
            self._messages.append(
                Message(
                    role="assistant",
                    content=response.content,
                    tool_calls=response.tool_calls if response.tool_calls else None,
                )
            )

            # No tool calls - attempt fallback parsing or handle as protocol violation
            if not response.tool_calls:
                fallback_used = False
                fallback_error: str | None = None

                # Attempt text tool fallback if enabled
                if (
                    self.text_tool_fallback != "off"
                    and response.content
                    and response.finish_reason == FinishReason.STOP
                ):
                    parse_result = parse_tool_call_from_text(response.content)
                    if parse_result.ok:
                        tool_names = frozenset(t.name for t in tools)
                        name_error = validate_tool_name(parse_result.name, tool_names)
                        if name_error:
                            fallback_error = f"fallback:{name_error}"
                        else:
                            fallback_tool_call = ToolCall(
                                id=make_fallback_id(parse_result.name, parse_result.raw or ""),
                                name=parse_result.name,
                                arguments=parse_result.arguments,
                                arguments_raw=json.dumps(parse_result.arguments, ensure_ascii=True),
                                arguments_error=None,
                            )
                            response.tool_calls.append(fallback_tool_call)
                            fallback_used = True
                            self._messages[-1] = Message(
                                role="assistant", content=response.content, tool_calls=[fallback_tool_call],
                            )
                    else:
                        fallback_error = f"fallback:{parse_result.error}"

                # If fallback was used successfully, continue to dispatch
                if fallback_used:
                    pass  # Fall through to dispatch section
                elif response.finish_reason in (FinishReason.STOP, FinishReason.TOOL_CALLS):
                    # Model finished without explicit finish tool
                    # This is a protocol violation
                    self._stats.protocol_violations += 1

                    # Check if we've exceeded protocol violations budget
                    if self._stats.protocol_violations >= self.budget.max_protocol_violations:
                        self._exit_code = ExitCode.PROTOCOL_VIOLATION
                        self._state = EngineState.ERROR
                        break

                    # Add message asking model to use finish tool
                    # Include fallback error if one occurred
                    error_hint = ""
                    if fallback_error:
                        error_hint = f" (Note: {fallback_error})"
                    self._messages.append(
                        Message(
                            role="user",
                            content=f"Please use the finish tool to complete the task with a summary.{error_hint}",
                        )
                    )
                    continue
            # Dispatch tool calls
            self._state = EngineState.DISPATCH

            # Validate stop tools
            stop_error = self._validate_stop_tool(response.tool_calls)
            if stop_error:
                if self._reject_protocol(f"Error: {stop_error}. Please try again."):
                    break
                continue

            # Check for malformed tool call arguments
            malformed_calls = [
                tc for tc in response.tool_calls if tc.arguments is None
            ]
            if malformed_calls:
                # Build error message with details
                errors = []
                for tc in malformed_calls:
                    errors.append(f"- {tc.name}: {tc.arguments_error}")
                if self._reject_protocol(
                    "Error: Invalid tool call arguments or identifiers.\n"
                    + "\n".join(errors)
                    + "\n\nPlease correct the tool calls and try again."
                ):
                    break
                continue

            # Tool results are paired by ID; ambiguous identifiers make the
            # entire batch invalid, so reject it before any call can run.
            ids: set[str] = set()
            invalid_ids = False
            for call in response.tool_calls:
                if not isinstance(call.id, str) or not call.id.strip() or call.id in ids:
                    invalid_ids = True
                    break
                try:
                    call.id.encode("utf-8")
                except UnicodeEncodeError:
                    invalid_ids = True
                    break
                ids.add(call.id)
            if invalid_ids:
                if self._reject_protocol(
                    "Error: Tool call IDs must be non-empty, valid UTF-8 and unique in each response."
                ):
                    break
                continue

            # Check tool calls per step limit
            if len(response.tool_calls) > self.budget.max_tool_calls_per_step:
                if self._reject_protocol(
                    f"Error: Too many tool calls ({len(response.tool_calls)}). "
                    f"Maximum is {self.budget.max_tool_calls_per_step} per step."
                ):
                    break
                continue

            # Keep IDs bounded, portable and unambiguous across the run; avoid
            # persisting credential-shaped IDs in logs or reports.
            reserved_ids = used_tool_ids | ids
            for call in response.tool_calls:
                if (call.id in used_tool_ids or len(call.id) > 256
                        or not re.fullmatch(r"[a-zA-Z0-9_-]+", call.id)
                        or _LOG_REDACTOR.redact(call.id)[1].applied):
                    suffix = 0
                    candidate = f"operator_{self._step_id}_{suffix}"
                    while candidate in reserved_ids:
                        suffix += 1
                        candidate = f"operator_{self._step_id}_{suffix}"
                    call.id = candidate
                    reserved_ids.add(candidate)
                used_tool_ids.add(call.id)

            # Failed completion checks have their own bounded retry count.
            # Repeated finish calls must reach that limit instead of being
            # reported as a generic tool loop.
            checking_finish = (
                bool(self.done_checks)
                and len(response.tool_calls) == 1
                and response.tool_calls[0].name == "finish"
            )
            if not checking_finish and self._detect_loop(response.tool_calls):
                self._exit_code = ExitCode.LOOP_DETECTED
                self._state = EngineState.ERROR
                break

            # Execute tool calls
            self._state = EngineState.EXECUTING
            step_had_failure = False

            # Approval callbacks can yield control; keep the validated batch
            # separate from mutable conversation history during execution.
            for tool_call in copy.deepcopy(response.tool_calls):
                if self._wall_time_expired():
                    break
                if self._stats.total_failures >= self.budget.max_total_failures:
                    self._exit_code = ExitCode.BUDGET_EXCEEDED
                    self._budget_reason = "max_total_failures"
                    self._state = EngineState.ERROR
                    break
                # Check tool calls budget before counting: a call that is refused
                # must not be counted, and the stop reason must be recorded.
                if self._stats.tool_calls >= self.budget.max_tool_calls:
                    self._exit_code = ExitCode.BUDGET_EXCEEDED
                    self._budget_reason = "max_tool_calls"
                    self._state = EngineState.ERROR
                    break
                self._stats.tool_calls += 1

                # Stop tools share dispatch and failure handling; only a
                # successfully executed stop may change the terminal state.
                if tool_call.name in STOP_TOOLS:
                    result = await self._execute_tool(tool_call)
                    if self._wall_time_expired():
                        break
                    if not result.success:
                        self._messages.append(
                            Message(
                                role="tool",
                                content=_result_to_content(result),
                                tool_call_id=tool_call.id,
                                name=tool_call.name,
                            )
                        )
                        self._stats.total_failures += 1
                        step_had_failure = True
                        break

                if tool_call.name == "finish":
                    check_failure = await self._run_done_checks()
                    if self._exit_code is not None:
                        self._final_message = check_failure
                        break
                    if check_failure is None:
                        self._exit_code = ExitCode.SUCCESS
                        self._state = EngineState.DONE
                        break
                    if self._check_rounds >= self.max_check_rounds:
                        self._exit_code = ExitCode.CHECK_FAILED
                        self._state = EngineState.ERROR
                        self._final_message = check_failure
                        break
                    # Bounce: the model is not done. Answer the finish call with the
                    # failure output and let the loop continue.
                    self._check_rounds += 1
                    self._final_message = None
                    self._messages.append(
                        Message(
                            role="tool",
                            content=(
                                f"{CHECK_FAILURE_PREFIX} the operator's checks failed. Fix the problem "
                                "and call finish again.\n" + check_failure
                            ),
                            tool_call_id=tool_call.id,
                            name=tool_call.name,
                        )
                    )
                    break

                if tool_call.name == "need_input":
                    self._exit_code = ExitCode.NEEDS_INPUT
                    self._state = EngineState.NEEDS_INPUT
                    break

                if tool_call.name == "abort":
                    self._exit_code = ExitCode.MODEL_ABORT
                    self._state = EngineState.ERROR
                    break

                # Execute regular tool
                result = await self._execute_tool(tool_call)

                # A malformed result cannot establish process cleanup either.
                if result.error_code in (KILL_FAILED, "INVALID_RUNNER_RESULT"):
                    invalid_result = result.error_code == "INVALID_RUNNER_RESULT"
                    self.run_log.write(
                        ErrorEvent(
                            run_id=self.run_log.run_id,
                            step_id=self._step_id,
                            error_type="invalid_runner_result" if invalid_result else "kill_failed",
                            error_message=(
                                "Process-tree cleanup was not confirmed; descendants may still be "
                                "running. Terminating for safety."
                            ),
                            recoverable=False,
                        )
                    )
                    self._exit_code = ExitCode.ERROR
                    self._state = EngineState.ERROR
                    self._final_message = (
                        "Runner returned an invalid result; cleanup was not confirmed"
                        if invalid_result else result.error_message
                    )
                    break

                # Update workspace index
                self._update_workspace_index(tool_call, result)

                # Track failures
                if not result.success:
                    step_had_failure = True
                    self._stats.total_failures += 1

                # Add tool result to messages
                self._messages.append(
                    Message(
                        role="tool",
                        content=_result_to_content(
                            result,
                            max_command_bytes=max(
                                128,
                                min(4096, (self.budget.max_context_tokens - tool_tokens - output_tokens) // 4),
                            ),
                        ),
                        tool_call_id=tool_call.id,
                        name=tool_call.name,
                    )
                )
                if self._wall_time_expired():
                    break

            # Check if we should exit
            if self._exit_code is not None:
                break

            # Update consecutive failures
            if step_had_failure:
                self._stats.consecutive_failures += 1
            else:
                self._stats.consecutive_failures = 0

            # Continue to next step
            self._state = EngineState.READY

        await run_owned_sync(self._close_runtime_resources)
        if self._exit_code == ExitCode.SUCCESS and self.before_finalize_success is not None:
            try:
                await self.before_finalize_success()
            except Exception as exc:
                self._exit_code = ExitCode.ERROR
                self._state = EngineState.ERROR
                self._final_message = f"Provider cleanup failed: {type(exc).__name__}"
                self.run_log.write(
                    ErrorEvent(
                        run_id=self.run_log.run_id,
                        step_id=self._step_id,
                        error_type="provider_cleanup_failed",
                        error_message=self._final_message,
                        recoverable=False,
                    )
                )
        if self._exit_code == ExitCode.SUCCESS:
            # Cleanup is part of the run; do not publish a result after it
            # has exhausted the deadline.
            self._wall_time_expired()
        if self._exit_code == ExitCode.SUCCESS and self.finalize_success is not None:
            try:
                # Finish publication before cancellation can tear down the
                # disposable workspace or leave a detached publisher running.
                published = await run_owned_sync(self._call_before_deadline, self.finalize_success)
                if published is _DEADLINE_NOT_STARTED:
                    self._wall_time_expired()
            except Exception as exc:
                self._exit_code = ExitCode.ERROR
                self._state = EngineState.ERROR
                self._final_message = (
                    str(exc) if isinstance(exc, (UnrepresentableDirectoryError,
                                                  UnrepresentablePermissionsError))
                    else f"Run finalization failed: {type(exc).__name__}"
                )
                self.run_log.write(
                    ErrorEvent(
                        run_id=self.run_log.run_id,
                        step_id=self._step_id,
                        error_type="run_finalization_failed",
                        error_message=self._final_message,
                        recoverable=False,
                    )
                )
        self._write_run_end()
        return self._exit_code if self._exit_code is not None else ExitCode.ERROR

    def _done_check_budget_expired(self) -> bool:
        if not self._wall_time_expired():
            return False
        self._checks_outcome = "failed"
        return True

    def _done_check_failed(self, report: str, *, fatal: bool = False) -> str:
        self._checks_outcome = "failed"
        if fatal:
            self._exit_code = ExitCode.ERROR
            self._state = EngineState.ERROR
        self.run_log.write(
            ErrorEvent(
                run_id=self.run_log.run_id,
                step_id=self._step_id,
                error_type="done_check_failed",
                error_message=report,
                recoverable=self._exit_code is None and self._check_rounds < self.max_check_rounds,
            )
        )
        return report

    async def _run_done_checks(self) -> str | None:
        """Run operator-supplied checks. None means all passed (or none configured).

        Checks go through the runner, so a container tier checks inside the container.
        They skip the command policy because the operator wrote them, not the model.
        Any non-zero exit, timeout or runner error counts as a failure: a check that
        cannot run never counts as a pass.
        """
        if not self.done_checks:
            return None
        self._checks_outcome = "interrupted"
        failures = CheckFailureSummary()

        def timed_out() -> str:
            failures.add("Completion checks exceeded the run's wall-time budget")
            return self._done_check_failed(failures.render())

        if self._done_check_budget_expired():
            return timed_out()
        try:
            if self.prepare_check_workspace is None:
                check_workspace = self.workspace
            else:
                check_workspace = await run_owned_sync(
                    self._call_before_deadline, self.prepare_check_workspace
                )
                if check_workspace is _DEADLINE_NOT_STARTED:
                    self._done_check_budget_expired()
                    return timed_out()
        except Exception as exc:
            if self._done_check_budget_expired():
                return timed_out()
            return self._done_check_failed(
                f"Completion checks could not prepare their workspace: {type(exc).__name__}"
            )
        for index, argv in enumerate(self.done_checks, start=1):
            shown = f"Check {index}"
            if self._done_check_budget_expired():
                return timed_out()
            remaining = self._wall_time_left()
            if remaining <= 0:
                self._done_check_budget_expired()
                return timed_out()
            try:
                res = await self._run_runner_command(
                    self.check_runner,
                    cmd=list(argv),
                    workspace_root=check_workspace,
                    cwd=".",
                    timeout_s=min(self.check_timeout_s, remaining),
                )
            except asyncio.CancelledError:
                if failures:
                    try:
                        self.run_log.write(ErrorEvent(
                            run_id=self.run_log.run_id, step_id=self._step_id,
                            error_type="done_check_interrupted", error_message=failures.render(),
                            recoverable=False,
                        ))
                    except Exception:
                        pass  # Logging must not prevent cancellation cleanup.
                raise
            except Exception:
                res = CmdResult(success=False, error_code=KILL_FAILED)
            if res.error_code in (KILL_FAILED, "INVALID_RUNNER_RESULT"):
                reason = ("check runner returned an invalid result; cleanup was not confirmed"
                          if res.error_code == "INVALID_RUNNER_RESULT"
                          else "check process cleanup was not confirmed")
                failures.add(f"{shown}\n{reason}")
                return self._done_check_failed(failures.render(), fatal=True)
            if self._done_check_budget_expired():
                return timed_out()
            if (res.success is True and type(res.exit_code) is int and res.exit_code == 0
                    and res.error_code is None and res.error_message is None):
                continue
            if self._redactor:
                redact_command_result(res, self._redactor)
            output = _command_output(res, max_bytes=2000)
            why = res.error_code or "runner reported failure"
            why_bytes = why.encode("utf-8")
            if len(why_bytes) > 128:
                why = why_bytes[:128].decode("utf-8", errors="ignore") + " [error code truncated]"
            if res.exit_code is not None:
                why += f", exit {res.exit_code}"
            failures.add(f"{shown}\n[{why}]\n{output}".rstrip())
        if not failures:
            self._checks_outcome = "passed"
            return None
        return self._done_check_failed(failures.render())

    def _close_runtime_resources(self) -> None:
        """Close host-side resources owned by this run; cleanup must not mask errors."""
        if self._resources_closed:
            return
        self._resources_closed = True
        failures: list[str] = []
        retry_closers: list[Callable[[], object]] = []
        if self.check_runner is not self.runner:
            try:
                if self.check_runner.close() is not True:
                    failures.append("check runner cleanup was not confirmed")
                    retry_closers.append(lambda: self.check_runner.close())
            except Exception as exc:
                failures.append(f"check runner cleanup raised {type(exc).__name__}")
                retry_closers.append(lambda: self.check_runner.close())
        try:
            if self.runner.close() is not True:
                failures.append("runner reported that resource removal was not confirmed")
                retry_closers.append(lambda: self.runner.close())
        except Exception as exc:
            failures.append(f"runner cleanup raised {type(exc).__name__}")
            retry_closers.append(lambda: self.runner.close())

        try:
            close = getattr(self.signer, "close", None)
        except Exception as exc:
            failures.append(f"signer cleanup raised {type(exc).__name__}")
            retry_closers.append(lambda: getattr(self.signer, "close")())
            close = None
        if callable(close):
            try:
                if not _spend.signer_cleanup_confirmed(self.signer, close()):
                    failures.append("signer reported that child-process exit was not confirmed")
                    retry_closers.append(close)
            except Exception as exc:
                failures.append(f"signer cleanup raised {type(exc).__name__}")
                retry_closers.append(close)

        # Give unconfirmed resources one more chance to release their handles.
        # The first failure remains fatal even if this best-effort retry works.
        retry_cleanup(retry_closers)

        if failures:
            was_successful = self._exit_code == ExitCode.SUCCESS
            self._exit_code = ExitCode.ERROR
            self._state = EngineState.ERROR
            if was_successful or not self._final_message:
                self._final_message = "Run resource cleanup failed"
            for failure in failures:
                try:
                    self.run_log.write(
                        ErrorEvent(
                            run_id=self.run_log.run_id,
                            step_id=self._step_id,
                            error_type="resource_cleanup_failed",
                            error_message=failure,
                            recoverable=False,
                        )
                    )
                except Exception:
                    pass

    def _write_run_end(self) -> None:
        """Append the terminal event for the current engine state."""
        final_exit_code = self._exit_code if self._exit_code is not None else ExitCode.ERROR
        stop_reason = _exit_code_to_stop_reason(final_exit_code)
        elapsed = time.monotonic() - self._stats.start_time

        self.run_log.write(
            RunEndEvent(
                run_id=self.run_log.run_id,
                stop_reason=stop_reason,
                total_steps=self._stats.steps,
                total_tool_calls=self._stats.tool_calls,
                total_tokens=self._stats.total_tokens,
                wall_time_s=elapsed,
                final_message=self._final_message,
                budget_reason=self._budget_reason,
                checks=self._checks_outcome,
                total_spend_usd=(
                    self._stats.spend_usd if self.budget.max_spend_usd is not None else None
                ),
            )
        )


def _loggable_payment_args(args: dict[str, Any]) -> dict[str, Any]:
    """x402_pay args for run.jsonl: the URL loses its query string, fragment and userinfo."""
    out = dict(args)
    url = out.get("url")
    if isinstance(url, str):
        out["url"] = _spend.sanitize_url(url) or "<invalid url>"
    return out


_LOG_REDACTOR = Redactor()


def _loggable(value: Any, depth: int = 0) -> Any:
    """Redact credentials and bound the size of a tool argument before it hits run.jsonl."""
    if isinstance(value, str):
        text, _ = _LOG_REDACTOR.redact(value)
        return f"{text[:100]}... ({len(value)} chars)" if len(text) > 100 else text
    if depth >= 4:
        return "<nested>"
    if isinstance(value, list):
        items = [_loggable(v, depth + 1) for v in value[:20]]
        if len(value) > 20:
            items.append(f"... ({len(value)} items)")
        return items
    if isinstance(value, dict):
        result = {}
        for key, item in islice(value.items(), 20):
            clean_key, _ = _LOG_REDACTOR.redact(key)
            label = _loggable(clean_key, depth + 1)
            base = label
            suffix = 2
            while label in result:
                label = f"{base}#{suffix}"
                suffix += 1
            if isinstance(item, str):
                prefix = f"{clean_key}="
                redacted, _ = _LOG_REDACTOR.redact(prefix + item)
                item = redacted[len(prefix):] if redacted.startswith(prefix) else "[REDACTED]"
            result[label] = _loggable(item, depth + 1)
        return result
    return value


def _summarize_args(args: dict[str, Any]) -> dict[str, Any]:
    """Create a summary of tool arguments for logging (secrets redacted, sizes bounded)."""
    # Reports use these fields even if a model puts them after many extra keys.
    selected = {key: args[key] for key in ("path", "cmd") if key in args}
    for key, value in args.items():
        if len(selected) == 20:
            break
        selected.setdefault(key, value)
    return _loggable(selected)


MAX_CMD_TIMEOUT_S = 3600


_MAX_QUOTE_FIELD = 128


def _safe_signer_text(value: str) -> str:
    """Make untrusted signer text safe for JSON and provider messages."""
    return value.encode("utf-8", errors="replace").decode("utf-8")


def _checked_quote(quote: Any, url: str) -> _spend.Quote:
    """The signer's quote, or a do_not_pay quote for `url` if anything about it is off.

    Off means: not a Quote-shaped object, a verdict outside ok/caution/do_not_pay, a
    price that is not a finite non-negative number, blank/overlong network or pay_to,
    or a quote for a different URL than the one that passed the SSRF check.
    """
    try:
        return _read_checked_quote(quote, url)
    except Exception:
        return _spend.Quote(url=url, verdict=_spend.VERDICT_DO_NOT_PAY, quoted_usd=0.0,
                            network="", pay_to="", findings=("malformed_quote:unreadable",))


def _read_checked_quote(quote: Any, url: str) -> _spend.Quote:
    findings: list[str] = []
    raw_findings = getattr(quote, "findings", ())
    if isinstance(raw_findings, (list, tuple)):
        findings = [_safe_signer_text(str(f)[:_MAX_QUOTE_FIELD]) for f in raw_findings[:20]]

    verdict = getattr(quote, "verdict", None)
    price = getattr(quote, "quoted_usd", None)
    network = getattr(quote, "network", None)
    pay_to = getattr(quote, "pay_to", None)
    problems: list[str] = []
    if not isinstance(verdict, str) or verdict not in _spend.VERDICTS:
        problems.append("bad_verdict")
    if not _spend.is_finite_usd(price):
        problems.append("bad_price")
        price = 0.0
    for name, value in (("network", network), ("pay_to", pay_to)):
        if (
            not isinstance(value, str)
            or not value
            or value != value.strip()
            or len(value) > _MAX_QUOTE_FIELD
            or _safe_signer_text(value) != value
        ):
            problems.append(f"bad_{name}")
    if getattr(quote, "url", None) != url:
        problems.append("quote_url_mismatch")

    if not problems:
        return _spend.Quote(url=url, verdict=verdict, quoted_usd=float(price),
                            network=network, pay_to=pay_to, findings=tuple(findings))
    return _spend.Quote(
        url=url, verdict=_spend.VERDICT_DO_NOT_PAY, quoted_usd=float(price),
        network=_safe_signer_text(network[:_MAX_QUOTE_FIELD]) if isinstance(network, str) else "",
        pay_to=_safe_signer_text(pay_to[:_MAX_QUOTE_FIELD]) if isinstance(pay_to, str) else "",
        findings=tuple(findings + [f"malformed_quote:{p}" for p in problems]),
    )

_KNOWN_STATUSES = frozenset({
    _spend.STATUS_MOCK, _spend.STATUS_SETTLED, _spend.STATUS_FAILED,
    _spend.STATUS_MISMATCH, _spend.STATUS_NOT_ATTEMPTED,
})
_MAX_TX_HASH = 200


def _checked_outcome(outcome: Any, quote: Any) -> tuple[str, float, str | None]:
    """(status, settled_usd, tx_hash) from a signer's report, read conservatively.

    The signer may be another process. A report the engine cannot trust (an
    unknown status, or a settled amount that is not a finite, non-negative number)
    means money may have moved by an unknown amount: it is recorded as a mismatch
    and charged at the quoted price, so the budget never grows back and the spend
    event is always written.
    """
    try:
        return _read_checked_outcome(outcome, quote)
    except Exception:
        return _spend.STATUS_MISMATCH, quote.quoted_usd, None


def _read_checked_outcome(outcome: Any, quote: Any) -> tuple[str, float, str | None]:
    status = getattr(outcome, "status", None)
    settled = getattr(outcome, "settled_usd", None)
    try:
        tx_hash = getattr(outcome, "tx_hash", None)
    except Exception:
        tx_hash = None
    tx_hash = tx_hash[:_MAX_TX_HASH] if isinstance(tx_hash, str) else None
    if tx_hash is not None and _safe_signer_text(tx_hash) != tx_hash:
        tx_hash = None

    if not isinstance(status, str) or status not in _KNOWN_STATUSES:
        return _spend.STATUS_MISMATCH, quote.quoted_usd, tx_hash
    if not _spend.is_finite_usd(settled):
        return _spend.STATUS_MISMATCH, quote.quoted_usd, tx_hash
    if status not in _spend.SPENT_STATUSES:
        # A no-spend status is only coherent with a zero amount. Do not let a
        # contradictory child report discard a positive or malformed settlement.
        if _spend.to_micro(settled) != 0:
            return _spend.STATUS_MISMATCH, float(settled), tx_hash
        return status, 0.0, tx_hash
    return status, float(settled), tx_hash


def _validate_run_cmd_args(cmd: Any, timeout_s: Any, cwd: Any) -> str | None:
    """Return an error message if run_cmd arguments are malformed, else None."""
    if not isinstance(cmd, list) or not cmd:
        return "cmd is required and must be a non-empty list of strings (argv)"
    if not isinstance(cmd[0], str) or not cmd[0]:
        return "cmd executable must be a non-empty string"
    if not all(isinstance(c, str) and "\x00" not in c for c in cmd):
        return "every cmd element must be a string without NUL bytes"
    if len(cmd) > MAX_CLASSIFIER_ARGUMENTS:
        return f"cmd exceeds the {MAX_CLASSIFIER_ARGUMENTS}-argument limit"
    if sum(len(arg) for arg in cmd) > MAX_CLASSIFIER_CHARACTERS:
        return f"cmd exceeds the {MAX_CLASSIFIER_CHARACTERS}-character limit"
    if (
        not _spend.is_finite_usd(timeout_s)
        or timeout_s < 1
    ):
        return "timeout_s must be a number >= 1"
    if not isinstance(cwd, str):
        return "cwd must be a string"
    return None


def _failure_details(result: ToolResult) -> tuple[str, str]:
    """Provide consistent failure details even when a runner omits its error fields."""
    if isinstance(result, CmdResult):
        code = result.error_code or COMMAND_FAILED
        message = result.error_message or (
            f"Command exited with code {result.exit_code}" if result.exit_code is not None
            else "Command failed without an exit code"
        )
        return code, message
    return result.error_code or "UNKNOWN", result.error_message or "Unknown error"


def _bounded_log_text(
    value: str | None, max_bytes: int, *, keep_tail: bool = True,
) -> tuple[str | None, bool]:
    """Bound log fields without splitting Unicode, indicating omitted text."""
    if value is None:
        return None, False
    raw = value.encode("utf-8")
    if len(raw) <= max_bytes:
        return value, False
    if keep_tail:
        marker = "[truncated] "
        return marker + raw[-(max_bytes - len(marker)):].decode("utf-8", errors="ignore"), True
    marker = " [truncated]"
    return raw[:max_bytes - len(marker)].decode("utf-8", errors="ignore") + marker, True


def _summarize_result(result: ToolResult) -> str:
    """Create a summary of a successful tool result for logging."""
    # Handle specific result types
    if isinstance(result, ReadResult):
        if result.is_binary:
            return f"Binary file, {result.total_bytes} bytes"
        return f"Read {result.lines_in_excerpt} lines ({result.start_line}-{result.end_line})"

    if isinstance(result, WriteResult):
        return f"Wrote {result.bytes_written} bytes"

    if isinstance(result, ListDirResult):
        qualifier = "at least " if result.count_is_lower_bound else ""
        suffix = " (scan capped)" if result.count_is_lower_bound else ""
        return f"Listed {qualifier}{result.total_count} entries{suffix}"

    if isinstance(result, CmdResult):
        return f"Exit code {result.exit_code}"

    if isinstance(result, ApplyPatchResult):
        return f"+{result.lines_added}/-{result.lines_removed} lines"

    if isinstance(result, _spend.PaymentResult):
        return f"Paid ${result.settled_usd:.4f} ({result.settlement_status})"

    return "Success"


def _command_output(result: CmdResult, max_bytes: int | None = None) -> str:
    """Format captured streams and indicate incomplete output."""
    parts: list[str] = []
    streams = [("stdout", result.stdout, result.stdout_truncated),
               ("stderr", result.stderr, result.stderr_truncated)]
    encoded_streams = [content.encode("utf-8") for _, content, _ in streams]
    limits = [len(content) for content in encoded_streams]
    if max_bytes is not None:
        active = sum(bool(content) for content in encoded_streams)
        share = max(0, max_bytes) // active if active else 0
        limits = [min(len(content), share) for content in encoded_streams]
        remaining = max(0, max_bytes) - sum(limits)
        for index, content in enumerate(encoded_streams):
            extra = min(len(content) - limits[index], remaining)
            limits[index] += extra
            remaining -= extra
    for (name, content, truncated), encoded, limit in zip(streams, encoded_streams, limits, strict=True):
        if len(encoded) > limit:
            content = encoded[-limit:].decode("utf-8", errors="ignore") if limit else ""
            truncated = True
        if truncated:
            parts.append(f"[{name} truncated; output omitted]")
        if content:
            parts.append(f"{name}:\n{content}")
    return "\n".join(parts)


def _result_to_content(result: ToolResult, *, max_command_bytes: int | None = None) -> str:
    """Convert tool result to message content."""
    if not result.success:
        error_code, error_message = _failure_details(result)
        output_limit = max_command_bytes
        if isinstance(result, CmdResult) and max_command_bytes is not None:
            code_bytes = error_code.encode("utf-8")
            code_limit = min(128, max_command_bytes // 4)
            if len(code_bytes) > code_limit:
                code_bytes = code_bytes[:code_limit]
                error_code = code_bytes.decode("utf-8", errors="ignore") + " [error code truncated]"
            message_bytes = error_message.encode("utf-8")
            message_limit = (max_command_bytes // 2 if result.stdout or result.stderr
                             else max_command_bytes - len(code_bytes))
            if len(message_bytes) > message_limit:
                message_bytes = message_bytes[-message_limit:] if message_limit else b""
                error_message = "[error message truncated; output omitted] " + message_bytes.decode(
                    "utf-8", errors="ignore"
                )
            output_limit = max(0, max_command_bytes - len(code_bytes) - len(message_bytes))
        # Use structured repair hints for errors
        message = format_error_with_hint(error_code, error_message)
        output = _command_output(result, output_limit) if isinstance(result, CmdResult) else ""
        return f"{message}\n{output}" if output else message

    # Handle specific result types
    if isinstance(result, ReadResult):
        if result.is_binary:
            return f"[Binary file, {result.total_bytes} bytes, hash: {result.content_hash}]"
        content = result.content or ""
        if result.truncated:
            content += f"\n[Truncated, showing lines {result.start_line}-{result.end_line}]"
        return content

    if isinstance(result, WriteResult):
        return f"File written successfully. {result.bytes_written} bytes, hash: {result.new_hash}"

    if isinstance(result, ListDirResult):
        lines = []
        for entry in result.entries:
            prefix = "[DIR]" if entry.is_dir else f"{entry.size:>8}"
            lines.append(f"{prefix} {entry.name}")
        if result.truncated:
            if result.count_is_lower_bound:
                lines.append(f"[Scan capped; at least {result.total_count} entries]")
            else:
                lines.append(f"[...and {result.total_count - len(result.entries)} more]")
        return "\n".join(lines) or "[Empty directory]"

    if isinstance(result, DeleteResult):
        return "File deleted successfully."

    if isinstance(result, ApplyPatchResult):
        return f"Patch applied. +{result.lines_added}/-{result.lines_removed} lines. New hash: {result.new_hash}"

    if isinstance(result, _spend.PaymentResult):
        left = "" if result.remaining_usd is None else f" Budget remaining: ${result.remaining_usd:.4f}."
        return (f"Paid ${result.settled_usd:.4f} for {result.url} "
                f"(status: {result.settlement_status}, tx: {result.tx_hash}).{left}")

    if isinstance(result, CmdResult):
        return _command_output(result, max_command_bytes) or f"[No output, exit code {result.exit_code}]"

    return "Success"


def _exit_code_to_stop_reason(exit_code: ExitCode) -> StopReason:
    """Convert exit code to stop reason for logging."""
    mapping = {
        ExitCode.SUCCESS: StopReason.SUCCESS,
        ExitCode.ERROR: StopReason.ERROR,
        ExitCode.NEEDS_INPUT: StopReason.NEEDS_INPUT,
        ExitCode.LOOP_DETECTED: StopReason.LOOP,
        ExitCode.BUDGET_EXCEEDED: StopReason.BUDGET,
        ExitCode.USER_ABORT: StopReason.USER_ABORT,
        ExitCode.PROTOCOL_VIOLATION: StopReason.PROTOCOL_VIOLATION,
        ExitCode.MODEL_ABORT: StopReason.ABORT,
        ExitCode.CHECK_FAILED: StopReason.CHECK_FAILED,
    }
    return mapping.get(exit_code, StopReason.ERROR)


def _provider_name(provider: object) -> str:
    """Provider label for model_request events ("ollama", "anthropic", "openai")."""
    name = getattr(provider, "name", None)
    return name if isinstance(name, str) and name else "unknown"
