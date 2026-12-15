"""Agent engine with state machine and step loop."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import socket
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from operator_core import spend as _spend
from operator_core.chat.context import estimate_messages_tokens
from operator_core.chat.errors import ContextOverflowError
from operator_core.engine.compaction import (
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
from operator_core.policy.display import content_preview, show_command, visible
from operator_core.policy.engine import PolicyDecision, PolicyEngine
from operator_core.provider import (
    FinishReason,
    LLMProvider,
    Message,
    ToolCall,
    ToolSchema,
)
from operator_core.provider.text_tool_fallback import (
    make_fallback_id,
    parse_tool_call_from_text,
    validate_tool_name,
)
from operator_core.redaction import RedactionInfo, Redactor
from operator_core.run_log import RunLog
from operator_core.runners import NativeRunner, Runner
from operator_core.sensitive import SensitivePathChecker
from operator_core.tools.base import ToolResult
from operator_core.tools.command import KILL_FAILED, CmdResult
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


@dataclass
class BudgetConfig:
    """Budget configuration for the engine."""

    max_steps: int = 50
    max_tool_calls: int = 100
    max_wall_time_s: int = 600
    max_consecutive_failures: int = 5
    max_total_failures: int = 20
    max_tool_calls_per_step: int = 8
    max_protocol_violations: int = 3
    max_context_tokens: int = 16_000
    compaction_cadence: int = 5
    # Optional (v1 contract: absent unless set). Caps USD spent through the signer.
    max_spend_usd: float | None = None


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
    """Agent engine that orchestrates the step loop."""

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
        text_tool_fallback: str = "auto",
        allow_sensitive: bool = False,
        redact_artifacts: bool = False,
        signer: _spend.SignerBackend | None = None,
    ):
        """Initialize the agent engine.

        Args:
            provider: LLM provider for chat completions
            workspace: Workspace root directory
            run_log: Run log for event recording
            policy: Policy engine for authorization
            budget: Budget configuration (uses defaults if None)
            model: Model identifier to use
            system_prompt: Optional system prompt override
            confirmation_callback: Async callback for policy prompts
            runner: Command execution backend (default NativeRunner)
            text_tool_fallback: "off", "on", or "auto" (default "auto")
                Controls fallback parsing of tool calls from text content
                when models output JSON instead of structured tool_calls.
            allow_sensitive: If True, disable sensitive path blocking
            redact_artifacts: If True, scrub credentials from command output
            signer: Optional payment backend. When set, the x402_pay tool is
                exposed to the model. The engine never holds keys.
        """
        self.provider = provider
        self.workspace = workspace.resolve()
        self.run_log = run_log
        self.policy = policy
        self.budget = budget or BudgetConfig()
        self.model = model
        self.system_prompt = system_prompt or self._default_system_prompt()
        self.confirmation_callback = confirmation_callback
        self.runner = runner or NativeRunner()
        self.text_tool_fallback = text_tool_fallback
        self._sensitive: SensitivePathChecker | None = (
            None if allow_sensitive else SensitivePathChecker(self.workspace)
        )
        self._redactor: Redactor | None = Redactor() if redact_artifacts else None
        self.signer = signer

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
- run_cmd: Execute a shell command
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
                        "start_line": {"type": "integer", "description": "Line to start from (1-indexed)", "default": 1},
                        "max_lines": {"type": "integer", "description": "Maximum lines to return", "default": 200},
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
                description="Execute a shell command.",
                parameters={
                    "type": "object",
                    "properties": {
                        "cmd": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Command and arguments as array",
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

    async def _policy_gate(
        self, tool: str, policy_result: Any, default_prompt: str, noun: str,
        details: str = "",
    ) -> tuple[str, str] | None:
        """Log a policy decision and resolve it (prompting if needed).

        Returns None when the tool may run, else (error_code, message) for the result.
        """
        self.run_log.write(
            PolicyDecisionEvent(
                run_id=self.run_log.run_id,
                step_id=self._step_id,
                tool=tool,
                decision=policy_result.decision.value,
                reason_codes=policy_result.reason_codes,
            )
        )
        decision = policy_result.decision
        if decision == PolicyDecision.HARD_DENY:
            return ("POLICY_DENIED", f"{noun} denied by policy")
        if decision == PolicyDecision.DENY:
            return ("POLICY_DENIED", f"{noun} denied (non-interactive)")
        if decision == PolicyDecision.PROMPT:
            if not self.confirmation_callback:
                return ("POLICY_DENIED", "Confirmation required but no callback available")
            # The approver must see exactly what runs: the full, escaped details
            # always follow the policy's one-line question.
            message = policy_result.prompt_message or default_prompt
            if details:
                message = f"{message}\n{details}"
            allowed = await self.confirmation_callback(tool, message)
            if not allowed:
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
        refusal = _spend.target_refusal(
            url,
            resolve=bool(getattr(signer, "makes_network_requests", False)),
            resolver=getattr(signer, "resolver", None) or socket.getaddrinfo,
        )
        if refusal is not None:
            return ToolResult(success=False, error_code="TARGET_REFUSED", error_message=refusal)
        cap = args.get("max_price_usd")
        if cap is not None and (
            isinstance(cap, bool)
            or not isinstance(cap, (int, float))
            or not math.isfinite(cap)
            or cap < 0
        ):
            return ToolResult(
                success=False, error_code="INVALID_ARGS",
                error_message="max_price_usd must be a non-negative number",
            )

        try:
            quote = await asyncio.to_thread(signer.quote, url)
        except Exception as exc:  # noqa: BLE001 - backend bug: refuse, but log it
            quote = _spend.Quote(url=url, verdict=_spend.VERDICT_DO_NOT_PAY, quoted_usd=0.0,
                                 network="", pay_to="",
                                 findings=(f"quote_error:{type(exc).__name__}",))
        quote = _checked_quote(quote, url)

        def denied(code: str, message: str, decision: str) -> ToolResult:
            self._write_spend(tool_call, quote, decision, _spend.STATUS_NOT_ATTEMPTED)
            return _spend.PaymentResult(
                success=False, error_code=code, error_message=message, url=quote.url,
                remaining_usd=self._remaining_spend(),
            )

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
        self.run_log.write(
            PolicyDecisionEvent(
                run_id=self.run_log.run_id,
                step_id=self._step_id,
                tool="x402_pay",
                decision=policy_result.decision.value,
                reason_codes=policy_result.reason_codes,
            )
        )
        decision = _spend.DECISION_ALLOW
        if policy_result.decision == PolicyDecision.HARD_DENY:
            return denied("POLICY_DENIED", "Payment denied by policy", _spend.DECISION_HARD_DENY)
        if policy_result.decision == PolicyDecision.DENY:
            return denied("POLICY_DENIED", "Payment denied (non-interactive)", _spend.DECISION_DENY)
        if policy_result.decision == PolicyDecision.PROMPT:
            if not self.confirmation_callback:
                return denied("POLICY_DENIED", "Confirmation required but no callback available",
                              _spend.DECISION_DENY)
            message = (f"Pay ${quote.quoted_usd:.4f} ({visible(quote.network)}) to "
                       f"{visible(quote.pay_to)} for {visible(quote.url)}? "
                       f"Verdict: {visible(quote.verdict)}")
            if quote.findings:
                message += "\nFindings: " + ", ".join(visible(f) for f in quote.findings)
            if not await self.confirmation_callback("x402_pay", message):
                return denied("USER_DENIED", "User denied payment", _spend.DECISION_PROMPT_DENIED)
            decision = _spend.DECISION_PROMPT_APPROVED

        try:
            outcome = await asyncio.to_thread(signer.authorize_and_pay, quote)
        except Exception as exc:  # noqa: BLE001
            # We cannot tell whether money moved. Count the quote as spent so the budget
            # stays conservative, and flag the settlement as a mismatch.
            outcome = _spend.PayOutcome(_spend.STATUS_MISMATCH, settled_usd=quote.quoted_usd,
                                        error=f"signer error: {type(exc).__name__}")
        status, settled, tx_hash = _checked_outcome(outcome, quote)
        if status in _spend.SPENT_STATUSES:
            if _spend.to_micro(settled) != quoted_micro:
                status = _spend.STATUS_MISMATCH
            self._stats.spend_micro += _spend.to_micro(settled)
        self._write_spend(tool_call, quote, decision, status,
                          settled_usd=settled, tx_hash=tx_hash)
        ok = status in (_spend.STATUS_MOCK, _spend.STATUS_SETTLED)
        return _spend.PaymentResult(
            success=ok,
            error_code=None if ok else "PAYMENT_FAILED",
            error_message=None if ok else (
                str(outcome.error)[:200] if isinstance(getattr(outcome, "error", None), str)
                and outcome.error else f"settlement {status}"),
            url=quote.url, settled_usd=settled, tx_hash=tx_hash,
            settlement_status=status, remaining_usd=self._remaining_spend(),
        )

    def _wall_time_left(self) -> int:
        """Whole seconds left in the run's wall-time budget (at least 1).

        A command's timeout is capped by this, so one long command can't carry the run
        past --timeout (the budget itself is only checked between steps).
        """
        elapsed = time.monotonic() - self._stats.start_time
        return max(1, math.ceil(self.budget.max_wall_time_s - elapsed))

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
        if elapsed > self.budget.max_wall_time_s:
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
                    tool=tool_call.name,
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
        args = tool_call.arguments
        start_time = time.monotonic()

        # Log tool call event
        self.run_log.write(
            ToolCallEvent(
                run_id=self.run_log.run_id,
                step_id=self._step_id,
                tool_call_id=tool_call.id,
                tool=name,
                args_summary=_summarize_args(
                    _loggable_payment_args(args) if name == "x402_pay" else args
                ),
            )
        )

        # Execute based on tool name
        result: ToolResult

        if name == "read_file":
            result = read_file(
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
                result = write_file(
                    path=args.get("path", ""),
                    content=args.get("content", ""),
                    workspace_root=self.workspace,
                    sensitive_checker=self._sensitive,
                )

        elif name == "list_dir":
            result = list_dir(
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
                result = delete_file(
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
                result = apply_patch(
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
                else:
                    result = self.runner.run_cmd(
                        cmd=cmd,
                        workspace_root=self.workspace,
                        cwd=cwd_arg,
                        timeout_s=min(timeout_s, MAX_CMD_TIMEOUT_S, self._wall_time_left()),
                    )

        elif name == "finish":
            self._final_message = args.get("message", "")
            result = ToolResult(success=True)

        elif name == "need_input":
            self._final_message = args.get("question", "")
            result = ToolResult(success=True)

        elif name == "abort":
            self._final_message = args.get("reason", "")
            result = ToolResult(success=True)

        elif name == "x402_pay" and self.signer is not None:
            result = await self._execute_payment(tool_call)

        else:
            result = ToolResult(
                success=False,
                error_code="UNKNOWN_TOOL",
                error_message=f"Unknown tool: {name}",
            )

        # Apply redaction to command output if enabled
        redaction_info: RedactionInfo | None = None
        if self._redactor and isinstance(result, CmdResult):
            redaction_info = self._redact_cmd_result(result)

        # Log tool result event
        duration_ms = (time.monotonic() - start_time) * 1000
        event_kwargs: dict[str, Any] = dict(
            run_id=self.run_log.run_id,
            step_id=self._step_id,
            tool_call_id=tool_call.id,
            tool=name,
            success=result.success,
            error_code=result.error_code,
            result_summary=_summarize_result(result),
            duration_ms=duration_ms,
            truncated=False,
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

    def _redact_cmd_result(self, result: CmdResult) -> RedactionInfo:
        """Apply redaction to CmdResult stdout/stderr in-place.

        Returns combined RedactionInfo from both streams.
        """
        assert self._redactor is not None
        combined = RedactionInfo()

        if result.stdout:
            redacted, info = self._redactor.redact(result.stdout)
            result.stdout = redacted
            for k, v in info.counts.items():
                combined.counts[k] = combined.counts.get(k, 0) + v
            combined.warnings.extend(info.warnings)

        if result.stderr:
            redacted, info = self._redactor.redact(result.stderr)
            result.stderr = redacted
            for k, v in info.counts.items():
                combined.counts[k] = combined.counts.get(k, 0) + v
            combined.warnings.extend(info.warnings)

        combined.applied = sum(combined.counts.values()) > 0
        # Deduplicate warnings
        combined.warnings = list(dict.fromkeys(combined.warnings))
        return combined

    def _maybe_compact(self) -> bool:
        """Check and perform context compaction if needed.

        Returns True if the engine should abort (ContextOverflowError).
        """
        estimated = estimate_messages_tokens(self._messages)
        budget = self.budget.max_context_tokens
        level = determine_compaction_level(estimated, budget)

        # Cadence trigger: every N steps if dirty
        cadence_triggered = (
            self._step_id - self._last_compaction_step >= self.budget.compaction_cadence
            and self._workspace_index.dirty
        )

        if level == CompactionLevel.NONE and not cadence_triggered:
            return False
        if level == CompactionLevel.NONE:
            level = CompactionLevel.NORMAL

        before_count = len(self._messages)
        before_tokens = estimated

        try:
            new_messages, actual_level, reasons = compact_messages(
                self._messages,
                self._workspace_index,
                self._objective,
                budget,
                step_id=self._step_id,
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

        self._messages = new_messages
        self._workspace_index.mark_clean()
        self._last_compaction_step = self._step_id
        self._stats.compactions += 1

        after_tokens = estimate_messages_tokens(self._messages)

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
        if not result.success and result.error_code:
            self._workspace_index.record_failure(
                step, tool_call.name, result.error_code, result.error_message or ""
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

    async def run(self, task: str) -> ExitCode:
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
                mode=self.policy.mode.value,
                model=self.model,
            )
        )

        self._state = EngineState.READY
        tools = self._get_tool_schemas()

        # Main loop
        while True:
            # Check budgets before each step
            self._state = EngineState.CHECK_BUDGETS
            budget_result = self._check_budgets()
            if budget_result:
                self._exit_code, self._budget_reason = budget_result
                self._state = EngineState.ERROR
                break

            # Thinking - call the LLM
            self._state = EngineState.THINKING
            self._step_id += 1
            self._stats.steps += 1

            # Context compaction check
            if self._maybe_compact():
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

            try:
                response = await self.provider.chat_completion(
                    messages=self._messages,
                    tools=tools,
                    model=self.model,
                )
            except Exception as e:
                self.run_log.write(
                    ErrorEvent(
                        run_id=self.run_log.run_id,
                        step_id=self._step_id,
                        error_type="provider_error",
                        error_message=_LOG_REDACTOR.redact(str(e))[0],
                        recoverable=False,
                    )
                )
                self._exit_code = ExitCode.ERROR
                self._state = EngineState.ERROR
                break

            # Log model response
            self.run_log.write(
                ModelResponseEvent(
                    run_id=self.run_log.run_id,
                    step_id=self._step_id,
                    finish_reason=response.finish_reason.value,
                    provider_finish_reason=response.finish_reason_raw,
                    tool_calls=len(response.tool_calls),
                    content_length=len(response.content or ""),
                    usage_prompt_tokens=response.usage.prompt_tokens if response.usage else None,
                    usage_completion_tokens=response.usage.completion_tokens if response.usage else None,
                    latency_ms=float(response.latency_ms),
                )
            )

            # Track tokens
            if response.usage:
                self._stats.total_tokens += response.usage.total_tokens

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
                    # Check if fallback should be attempted
                    # "auto" enables for all models, "on" forces it
                    should_attempt = self.text_tool_fallback in ("on", "auto")

                    if should_attempt:
                        parse_result = parse_tool_call_from_text(response.content)

                        if parse_result.ok:
                            # Validate tool name exists
                            tool_names = frozenset(t.name for t in tools)
                            name_error = validate_tool_name(parse_result.name, tool_names)

                            if name_error:
                                fallback_error = f"fallback:{name_error}"
                            else:
                                # Success - synthesize ToolCall
                                fallback_tool_call = ToolCall(
                                    id=make_fallback_id(parse_result.name, parse_result.raw or ""),
                                    name=parse_result.name,
                                    arguments=parse_result.arguments,
                                    arguments_raw=parse_result.raw or "{}",
                                    arguments_error=None,
                                )
                                # Replace response.tool_calls with our synthesized call
                                response.tool_calls.append(fallback_tool_call)
                                fallback_used = True

                                # Update the assistant message we just added to include tool_calls
                                self._messages[-1] = Message(
                                    role="assistant",
                                    content=response.content,
                                    tool_calls=[fallback_tool_call],
                                )
                        else:
                            fallback_error = f"fallback:{parse_result.error}"

                # If fallback was used successfully, continue to dispatch
                if fallback_used:
                    pass  # Fall through to dispatch section
                elif response.finish_reason == FinishReason.STOP:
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
                elif response.finish_reason == FinishReason.LENGTH:
                    # Context too long - error
                    self._exit_code = ExitCode.ERROR
                    self._state = EngineState.ERROR
                    break
                elif response.finish_reason == FinishReason.ERROR:
                    # Provider-level error (content filter, API error, etc.)
                    self._exit_code = ExitCode.ERROR
                    self._state = EngineState.ERROR
                    break

            # Dispatch tool calls
            self._state = EngineState.DISPATCH

            # Validate stop tools
            stop_error = self._validate_stop_tool(response.tool_calls)
            if stop_error:
                self._stats.protocol_violations += 1
                if self._stats.protocol_violations >= self.budget.max_protocol_violations:
                    self._exit_code = ExitCode.PROTOCOL_VIOLATION
                    self._state = EngineState.ERROR
                    break
                # Add error message
                self._messages.append(
                    Message(
                        role="user",
                        content=f"Error: {stop_error}. Please try again.",
                    )
                )
                continue

            # Check for malformed tool call arguments
            malformed_calls = [
                tc for tc in response.tool_calls if tc.arguments is None
            ]
            if malformed_calls:
                self._stats.protocol_violations += 1
                if self._stats.protocol_violations >= self.budget.max_protocol_violations:
                    self._exit_code = ExitCode.PROTOCOL_VIOLATION
                    self._state = EngineState.ERROR
                    break
                # Build error message with details
                errors = []
                for tc in malformed_calls:
                    errors.append(f"- {tc.name}: {tc.arguments_error}")
                self._messages.append(
                    Message(
                        role="user",
                        content="Error: Malformed JSON in tool call arguments.\n"
                        + "\n".join(errors)
                        + "\n\nPlease fix the JSON and try again.",
                    )
                )
                continue

            # Check for loop detection
            if self._detect_loop(response.tool_calls):
                self._exit_code = ExitCode.LOOP_DETECTED
                self._state = EngineState.ERROR
                break

            # Check tool calls per step limit
            if len(response.tool_calls) > self.budget.max_tool_calls_per_step:
                self._stats.protocol_violations += 1
                if self._stats.protocol_violations >= self.budget.max_protocol_violations:
                    self._exit_code = ExitCode.PROTOCOL_VIOLATION
                    self._state = EngineState.ERROR
                    break
                self._messages.append(
                    Message(
                        role="user",
                        content=f"Error: Too many tool calls ({len(response.tool_calls)}). "
                        f"Maximum is {self.budget.max_tool_calls_per_step} per step.",
                    )
                )
                continue

            # Execute tool calls
            self._state = EngineState.EXECUTING
            step_had_failure = False

            for tool_call in response.tool_calls:
                # Check tool calls budget before counting: a call that is refused
                # must not be counted, and the stop reason must be recorded.
                if self._stats.tool_calls >= self.budget.max_tool_calls:
                    self._exit_code = ExitCode.BUDGET_EXCEEDED
                    self._budget_reason = "max_tool_calls"
                    self._state = EngineState.ERROR
                    break
                self._stats.tool_calls += 1

                # Check for stop tools
                if tool_call.name == "finish":
                    result = await self._execute_tool(tool_call)
                    self._exit_code = ExitCode.SUCCESS
                    self._state = EngineState.DONE
                    break

                if tool_call.name == "need_input":
                    result = await self._execute_tool(tool_call)
                    self._exit_code = ExitCode.NEEDS_INPUT
                    self._state = EngineState.NEEDS_INPUT
                    break

                if tool_call.name == "abort":
                    result = await self._execute_tool(tool_call)
                    self._exit_code = ExitCode.MODEL_ABORT
                    self._state = EngineState.ERROR
                    break

                # Execute regular tool
                result = await self._execute_tool(tool_call)

                # KILL_FAILED is fatal - orphaned process is a safety risk
                if result.error_code == KILL_FAILED:
                    self.run_log.write(
                        ErrorEvent(
                            run_id=self.run_log.run_id,
                            step_id=self._step_id,
                            error_type="kill_failed",
                            error_message="Process survived kill attempts. "
                                          "PID may still be running. Terminating for safety.",
                            recoverable=False,
                        )
                    )
                    self._exit_code = ExitCode.ERROR
                    self._state = EngineState.ERROR
                    self._final_message = result.error_message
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
                        content=_result_to_content(result),
                        tool_call_id=tool_call.id,
                        name=tool_call.name,
                    )
                )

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

        # Clean up runner resources
        try:
            self.runner.close()
        except Exception:
            pass  # Never fail during cleanup

        # Log run end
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
                total_spend_usd=(
                    self._stats.spend_usd if self.budget.max_spend_usd is not None else None
                ),
            )
        )

        close = getattr(self.signer, "close", None)
        if callable(close):
            try:
                close()  # e.g. stop a paycheck-mcp subprocess
            except Exception:
                pass

        return final_exit_code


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
        return {str(k)[:100]: _loggable(v, depth + 1) for k, v in list(value.items())[:20]}
    return value


def _summarize_args(args: dict[str, Any]) -> dict[str, Any]:
    """Create a summary of tool arguments for logging (secrets redacted, sizes bounded)."""
    return {key: _loggable(value) for key, value in args.items()}


MAX_CMD_TIMEOUT_S = 3600


_MAX_QUOTE_FIELD = 128


def _checked_quote(quote: Any, url: str) -> _spend.Quote:
    """The signer's quote, or a do_not_pay quote for `url` if anything about it is off.

    Off means: not a Quote-shaped object, a verdict outside ok/caution/do_not_pay, a
    price that is not a finite non-negative number, network/pay_to not short strings,
    or a quote for a different URL than the one that passed the SSRF check.
    """
    findings: list[str] = []
    raw_findings = getattr(quote, "findings", ())
    if isinstance(raw_findings, (list, tuple)):
        findings = [str(f)[:_MAX_QUOTE_FIELD] for f in raw_findings[:20]]

    verdict = getattr(quote, "verdict", None)
    price = getattr(quote, "quoted_usd", None)
    network = getattr(quote, "network", None)
    pay_to = getattr(quote, "pay_to", None)
    problems: list[str] = []
    if not isinstance(verdict, str) or verdict not in _spend.VERDICTS:
        problems.append("bad_verdict")
    if (isinstance(price, bool) or not isinstance(price, (int, float))
            or not math.isfinite(price) or price < 0):
        problems.append("bad_price")
        price = 0.0
    for name, value in (("network", network), ("pay_to", pay_to)):
        if not isinstance(value, str) or len(value) > _MAX_QUOTE_FIELD:
            problems.append(f"bad_{name}")
    if getattr(quote, "url", None) != url:
        problems.append("quote_url_mismatch")

    if not problems:
        return _spend.Quote(url=url, verdict=verdict, quoted_usd=float(price),
                            network=network, pay_to=pay_to, findings=tuple(findings))
    return _spend.Quote(
        url=url, verdict=_spend.VERDICT_DO_NOT_PAY, quoted_usd=float(price),
        network=network[:_MAX_QUOTE_FIELD] if isinstance(network, str) else "",
        pay_to=pay_to[:_MAX_QUOTE_FIELD] if isinstance(pay_to, str) else "",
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
    status = getattr(outcome, "status", None)
    settled = getattr(outcome, "settled_usd", None)
    tx_hash = getattr(outcome, "tx_hash", None)
    tx_hash = tx_hash[:_MAX_TX_HASH] if isinstance(tx_hash, str) else None

    if not isinstance(status, str) or status not in _KNOWN_STATUSES:
        return _spend.STATUS_MISMATCH, quote.quoted_usd, tx_hash
    if status not in _spend.SPENT_STATUSES:
        return status, 0.0, tx_hash
    if (
        isinstance(settled, bool)
        or not isinstance(settled, (int, float))
        or not math.isfinite(settled)
        or settled < 0
    ):
        return _spend.STATUS_MISMATCH, quote.quoted_usd, tx_hash
    return status, float(settled), tx_hash


def _validate_run_cmd_args(cmd: Any, timeout_s: Any, cwd: Any) -> str | None:
    """Return an error message if run_cmd arguments are malformed, else None."""
    if not isinstance(cmd, list) or not cmd:
        return "cmd is required and must be a non-empty list of strings (argv)"
    if not all(isinstance(c, str) and c and "\x00" not in c for c in cmd):
        return "every cmd element must be a non-empty string without NUL bytes"
    if (
        isinstance(timeout_s, bool)
        or not isinstance(timeout_s, (int, float))
        or not math.isfinite(timeout_s)
        or timeout_s < 1
    ):
        return "timeout_s must be a number >= 1"
    if not isinstance(cwd, str):
        return "cwd must be a string"
    return None


def _summarize_result(result: ToolResult) -> str:
    """Create a summary of tool result for logging."""
    if not result.success:
        return f"Error: {result.error_code}: {result.error_message}"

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


def _result_to_content(result: ToolResult) -> str:
    """Convert tool result to message content."""
    if not result.success:
        # Use structured repair hints for errors
        return format_error_with_hint(
            result.error_code or "UNKNOWN",
            result.error_message or "Unknown error",
        )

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
        parts = []
        if result.stdout:
            parts.append(f"stdout:\n{result.stdout}")
        if result.stderr:
            parts.append(f"stderr:\n{result.stderr}")
        if not parts:
            parts.append(f"[No output, exit code {result.exit_code}]")
        return "\n".join(parts)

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
    }
    return mapping.get(exit_code, StopReason.ERROR)


def _provider_name(provider: object) -> str:
    """Provider label for model_request events ("ollama", "anthropic", "openai")."""
    name = getattr(provider, "name", None)
    return name if isinstance(name, str) and name else "unknown"
