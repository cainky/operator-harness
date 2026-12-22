"""Policy engine that combines command classification with execution mode."""

from dataclasses import dataclass, field
from enum import Enum

from operator_core.policy.classifier import (
    CommandCategory,
    classify_command,
)


class Mode(str, Enum):
    """Execution modes controlling policy strictness."""

    NORMAL = "normal"  # Proceed silently, prompt for dangerous
    SAFE = "safe"  # Prompt before any mutation
    YOLO = "yolo"  # Allow ordinary operations; dangerous ones still prompt


class PolicyDecision(str, Enum):
    """Final policy decisions."""

    ALLOW = "allow"  # Proceed without prompting
    PROMPT = "prompt"  # Ask user for confirmation
    DENY = "deny"  # Deny with error (non-interactive)
    HARD_DENY = "hard_deny"  # Always blocked, no override


# Special error code for non-interactive sessions
USER_NOT_AVAILABLE = "USER_NOT_AVAILABLE"


@dataclass
class PolicyResult:
    """Result of policy evaluation."""

    decision: PolicyDecision
    reason_codes: list[str] = field(default_factory=list)
    prompt_message: str | None = None  # Message to show if prompting


class PolicyEngine:
    """
    Policy engine that evaluates commands and filesystem operations
    against the current execution mode.

    Modes:
        NORMAL: Proceed silently, prompt for dangerous operations
        SAFE: Prompt before any mutation
        YOLO: Allow ordinary operations; dangerous ones still prompt

    Mode Matrix (for commands):
        Tool/Category          | YOLO  | Normal | Safe
        -----------------------|-------|--------|-------
        run_cmd (allowlisted)  | allow | allow  | prompt
        run_cmd (unknown)      | allow | prompt | prompt
        run_cmd (dangerous)    | prompt| prompt | prompt
        run_cmd (hard-deny)    | block | block  | block

    Filesystem tools:
        Tool          | YOLO  | Normal | Safe
        --------------|-------|--------|-------
        list_dir      | allow | allow  | allow
        read_file     | allow | allow  | allow
        write_file    | allow | allow  | prompt
        apply_patch   | allow | allow  | prompt
        delete_file   | allow | prompt | prompt
    """

    def __init__(self, mode: Mode | str, interactive: bool = True):
        """
        Initialize the policy engine.

        Args:
            mode: Execution mode (NORMAL, SAFE, YOLO)
            interactive: Whether a user is available for prompts
        """
        self.mode = mode
        self.interactive = interactive

    @property
    def mode(self) -> Mode:
        return self._mode

    @mode.setter
    def mode(self, value: Mode | str) -> None:
        self._mode = Mode(value)

    @property
    def interactive(self) -> bool:
        return self._interactive

    @interactive.setter
    def interactive(self, value: bool) -> None:
        if type(value) is not bool:
            raise TypeError("interactive must be a boolean")
        self._interactive = value

    def _resolve_decision(
        self,
        base_decision: PolicyDecision,
        reason_codes: list[str],
        prompt_message: str | None = None,
    ) -> PolicyResult:
        """
        Resolve decision considering interactivity.

        Non-interactive behavior:
            - If prompt needed and not interactive: DENY with USER_NOT_AVAILABLE
            - HARD_DENY always blocks regardless of interactivity
        """
        if base_decision == PolicyDecision.HARD_DENY:
            return PolicyResult(
                decision=PolicyDecision.HARD_DENY,
                reason_codes=reason_codes,
                prompt_message=None,
            )

        if base_decision == PolicyDecision.PROMPT and not self.interactive:
            return PolicyResult(
                decision=PolicyDecision.DENY,
                reason_codes=reason_codes + [USER_NOT_AVAILABLE],
                prompt_message=None,
            )

        return PolicyResult(
            decision=base_decision,
            reason_codes=reason_codes,
            prompt_message=prompt_message if base_decision == PolicyDecision.PROMPT else None,
        )

    def check_filesystem_tool(self, tool: str) -> PolicyResult:
        """
        Check policy for filesystem tools.

        Args:
            tool: Tool name (list_dir, read_file, write_file, apply_patch, delete_file)

        Returns:
            PolicyResult with decision and reason codes
        """
        # Read-only operations are always allowed
        if tool in ("list_dir", "read_file"):
            return PolicyResult(
                decision=PolicyDecision.ALLOW,
                reason_codes=[f"filesystem_read_only:{tool}"],
            )

        # Write operations (write_file, apply_patch)
        if tool in ("write_file", "apply_patch"):
            if self.mode == Mode.SAFE:
                return self._resolve_decision(
                    PolicyDecision.PROMPT,
                    [f"safe_mode_mutation:{tool}"],
                    f"Safe mode: Confirm {tool} operation?",
                )
            # YOLO and NORMAL allow writes
            return PolicyResult(
                decision=PolicyDecision.ALLOW,
                reason_codes=[f"filesystem_write_allowed:{tool}"],
            )

        # Delete operations
        if tool == "delete_file":
            if self.mode == Mode.YOLO:
                return PolicyResult(
                    decision=PolicyDecision.ALLOW,
                    reason_codes=["yolo_mode_delete_allowed"],
                )
            # Both NORMAL and SAFE prompt for deletes
            return self._resolve_decision(
                PolicyDecision.PROMPT,
                [f"delete_requires_confirmation:{tool}"],
                "Confirm file deletion?",
            )

        # Unknown filesystem tool - treat as potentially dangerous
        return self._resolve_decision(
            PolicyDecision.PROMPT,
            [f"unknown_filesystem_tool:{tool}"],
            f"Unknown filesystem operation: {tool}. Allow?",
        )

    def check_payment(self, verdict: str) -> PolicyResult:
        """Check policy for a payment, given the signer backend's pre-flight verdict.

        Payment matrix:
            Verdict      | YOLO   | Normal | Safe
            -------------|--------|--------|-------
            ok           | allow  | allow  | prompt
            caution      | prompt | prompt | prompt
            do_not_pay   | block  | block  | block
            (anything else is treated as do_not_pay)

        Non-interactive sessions turn every prompt into a deny. do_not_pay is a
        hard deny in every mode, including YOLO.
        """
        if verdict == "do_not_pay":
            return PolicyResult(PolicyDecision.HARD_DENY, ["payment_do_not_pay"])
        if verdict == "ok":
            if self.mode == Mode.SAFE:
                return self._resolve_decision(
                    PolicyDecision.PROMPT,
                    ["safe_mode_payment"],
                    "Safe mode: Confirm payment?",
                )
            return PolicyResult(PolicyDecision.ALLOW, ["payment_verdict_ok"])
        if verdict == "caution":
            return self._resolve_decision(
                PolicyDecision.PROMPT,
                ["payment_verdict_caution"],
                "Payment flagged caution. Allow?",
            )
        return PolicyResult(PolicyDecision.HARD_DENY, ["payment_unknown_verdict"])

    def check_command(self, argv: list[str]) -> PolicyResult:
        """
        Check policy for run_cmd tool.

        Args:
            argv: Command as list of arguments

        Returns:
            PolicyResult with decision and reason codes
        """
        if not argv:
            return PolicyResult(
                decision=PolicyDecision.DENY,
                reason_codes=["empty_command"],
            )

        # Classify the command
        classification = classify_command(argv)
        category = classification.category
        reason_codes = classification.reason_codes.copy()

        # Add mode context to reason codes
        reason_codes.append(f"mode:{self.mode.value}")

        # HARD_DENY: Always blocked, no exceptions
        if category == CommandCategory.HARD_DENY:
            return PolicyResult(
                decision=PolicyDecision.HARD_DENY,
                reason_codes=reason_codes,
                prompt_message=None,
            )

        # DANGEROUS: Always prompts, even in YOLO mode
        if category == CommandCategory.DANGEROUS:
            return self._resolve_decision(
                PolicyDecision.PROMPT,
                reason_codes,
                "Dangerous command detected. Allow?",
            )

        # ALLOWLISTED commands
        if category == CommandCategory.ALLOWLISTED:
            if self.mode == Mode.SAFE:
                return self._resolve_decision(
                    PolicyDecision.PROMPT,
                    reason_codes,
                    "Safe mode: confirm command?",
                )
            # YOLO and NORMAL allow allowlisted commands
            return PolicyResult(
                decision=PolicyDecision.ALLOW,
                reason_codes=reason_codes,
            )

        # UNKNOWN commands
        if category == CommandCategory.UNKNOWN:
            if self.mode == Mode.YOLO:
                return PolicyResult(
                    decision=PolicyDecision.ALLOW,
                    reason_codes=reason_codes,
                )
            # NORMAL and SAFE prompt for unknown commands
            return self._resolve_decision(
                PolicyDecision.PROMPT,
                reason_codes,
                "Unknown command. Allow?",
            )

        # Fallback (shouldn't reach here)
        return self._resolve_decision(
            PolicyDecision.PROMPT,
            reason_codes + ["fallback_prompt"],
            "Confirm command?",
        )
