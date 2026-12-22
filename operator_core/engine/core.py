"""Agent engine with state machine and step loop."""

from __future__ import annotations

import asyncio
import copy
import threading
import time
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from operator_core._async_cleanup import (
    SKIPPED_ON_CANCEL,
    await_cleanup,
    call_unless_cancelled,
    run_owned_sync,
)
from operator_core.engine._cleanup import close_runners
from operator_core.engine._log_text import (
    _loggable,
    _summarize_args,
    provider_error_detail,
)
from operator_core.engine._provider_response import (
    _provider_name,
    assign_unique_tool_call_ids,
    collect_tool_call_ids,
    fallback_tool_call_from_text,
    snapshot_provider_response,
    validate_provider_response,
)
from operator_core.engine._results import (
    _result_to_content,
    tool_result_log_fields,
)
from operator_core.engine._tool_args import (
    MAX_CMD_TIMEOUT_S,
    STOP_TOOLS,
    _validate_run_cmd_args,
    validate_stop_tool,
)
from operator_core.engine.budget import BudgetConfig, _finite_nonnegative, check_budget_limits
from operator_core.engine.check_report import check_passed, format_failed_check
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
)
from operator_core.engine.context import (
    ContextOverflowError,
    estimate_messages_tokens,
    estimate_tool_schemas_tokens,
)
from operator_core.engine.loop_guard import detect_loop
from operator_core.engine.state import (
    EngineState,
    EngineStats,
    ExitCode,
    _exit_code_to_stop_reason,
)
from operator_core.engine.tool_schemas import build_tool_schemas, default_system_prompt
from operator_core.engine.workspace_tracking import record_tool_result
from operator_core.events import (
    CompactionEvent,
    ErrorEvent,
    ModelRequestEvent,
    ModelResponseEvent,
    PolicyDecisionEvent,
    RunEndEvent,
    RunStartEvent,
    ToolCallEvent,
    ToolResultEvent,
)
from operator_core.isolated_workspace import (
    UnrepresentableDirectoryError,
    UnrepresentablePermissionsError,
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
from operator_core.provider.text_tool_fallback import validate_text_tool_fallback
from operator_core.redaction import RedactionInfo, Redactor
from operator_core.run_log import RunLog
from operator_core.runners import NativeRunner, Runner
from operator_core.runners.base import normalize_command_result, redact_command_result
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

_DEADLINE_NOT_STARTED = object()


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
        return default_system_prompt(self.workspace)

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
        return build_tool_schemas()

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

    def _check_budgets(self) -> tuple[ExitCode, str] | None:
        """Check if any budget is exceeded.

        Returns:
            (ExitCode, budget_reason) if budget exceeded, None to continue.
        """
        return check_budget_limits(self._stats, self.budget)

    def _detect_loop(self, tool_calls: list[ToolCall]) -> bool:
        """Check if we're in a tool call loop.

        Detects the same step 3 times in a row, or a 2-step cycle repeated 3 times.

        Args:
            tool_calls: List of tool calls to check.

        Returns:
            True if loop detected, False otherwise.
        """
        return detect_loop(self._recent_tool_hashes, tool_calls)

    def _validate_stop_tool(self, tool_calls: list[ToolCall]) -> str | None:
        """Validate stop tool usage.

        Stop tools must be the ONLY tool call in a response.

        Args:
            tool_calls: List of tool calls.

        Returns:
            Error message if invalid, None if valid.
        """
        return validate_stop_tool(tool_calls)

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
                args_summary=_summarize_args(args),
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
        error_code, result_summary, truncated = tool_result_log_fields(result)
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
            truncated=truncated,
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
        record_tool_result(self._workspace_index, self._step_id, tool_call, result)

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
            # asyncio.to_thread() does not stop its worker; closing the runner
            # here is what tears down work that the cancelled await abandoned.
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
            # runner resources alive. Preserve the original error.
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
                detail = provider_error_detail(e)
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
                response = snapshot_provider_response(response, finish_reason, usage)
            except Exception:
                self._fail_provider_response("Provider returned invalid response text or tool calls")
                break

            try:
                validate_provider_response(response)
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
                    fallback_tool_call, fallback_error = fallback_tool_call_from_text(
                        response.content, tools
                    )
                    if fallback_tool_call is not None:
                        response.tool_calls.append(fallback_tool_call)
                        fallback_used = True
                        self._messages[-1] = Message(
                            role="assistant", content=response.content, tool_calls=[fallback_tool_call],
                        )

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
            ids = collect_tool_call_ids(response.tool_calls)
            if ids is None:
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
            assign_unique_tool_call_ids(response.tool_calls, used_tool_ids, ids, self._step_id)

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
            if check_passed(res):
                continue
            if self._redactor:
                redact_command_result(res, self._redactor)
            failures.add(format_failed_check(shown, res))
        if not failures:
            self._checks_outcome = "passed"
            return None
        return self._done_check_failed(failures.render())

    def _close_runtime_resources(self) -> None:
        """Close host-side resources owned by this run; cleanup must not mask errors."""
        if self._resources_closed:
            return
        self._resources_closed = True
        failures = close_runners(self.runner, self.check_runner)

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
            )
        )


