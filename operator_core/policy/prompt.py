"""Prompt UI for user approvals when policy requires confirmation."""

from __future__ import annotations

import sys
from enum import Enum

from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from operator_core.policy.display import visible, visible_lines


class PromptResponse(str, Enum):
    """User response to an approval prompt."""

    ALLOW = "allow"
    DENY = "deny"
    ABORT = "abort"  # User wants to stop the entire run


def _is_interactive() -> bool:
    """Check if stdin is connected to a terminal."""
    return sys.stdin.isatty()


def _build_panel_content(
    operation: str,
    details: str,
    reason_codes: list[str],
) -> Text:
    """Build the content for the approval panel."""
    content = Text()
    content.append("Operation: ", style="bold")
    content.append(f"{visible(operation)}\n")
    content.append("Details: ", style="bold")
    content.append(f"{visible_lines(details)}\n")
    content.append("Reason: ", style="bold")
    content.append(", ".join(visible(code) for code in reason_codes), style="yellow")
    return content


def prompt_for_approval(
    operation: str,
    details: str,
    reason_codes: list[str],
    default_allow: bool = False,
    console: Console | None = None,
    timeout: float | None = None,
) -> PromptResponse:
    """
    Prompt user for approval of an operation.

    Displays a Rich panel with operation details and reason codes,
    then waits for user input.

    Args:
        operation: What operation is being requested (e.g., "run command", "delete file")
        details: Details about the operation (e.g., the command, the file path)
        reason_codes: Why this requires approval
        default_allow: Default response if user just presses enter
        console: Rich console for output (created if not provided)
        timeout: Unsupported; supplying a timeout raises ValueError.

    Returns:
        PromptResponse indicating user's decision

    Non-interactive behavior:
        If stdin is not a TTY, returns DENY immediately without prompting.
    """
    if type(default_allow) is not bool:
        raise TypeError("default_allow must be a boolean")
    if timeout is not None:
        raise ValueError("approval prompt timeouts are not supported")

    if console is None:
        console = Console()

    # Build and display the approval panel
    panel_content = _build_panel_content(operation, details, reason_codes)
    panel = Panel(
        panel_content,
        title="[bold red]Approval Required[/bold red]",
        border_style="red",
    )
    console.print(panel)

    # Check if we're in an interactive session
    if not _is_interactive():
        console.print("[dim]Non-interactive mode: automatically denying[/dim]")
        return PromptResponse.DENY

    # Show the prompt with options
    default_hint = "Y/n/a" if default_allow else "y/N/a"
    prompt_text = f"Allow? [{default_hint}(bort)] "

    try:
        response = console.input(prompt_text).strip().lower()
    except (EOFError, KeyboardInterrupt):
        console.print("\n[yellow]Aborted[/yellow]")
        return PromptResponse.ABORT

    # Parse response
    if response in ("y", "yes"):
        return PromptResponse.ALLOW
    elif response in ("n", "no"):
        return PromptResponse.DENY
    elif response in ("a", "abort"):
        return PromptResponse.ABORT
    elif response == "":
        # Empty response uses default
        return PromptResponse.ALLOW if default_allow else PromptResponse.DENY
    else:
        # Unknown response treated as deny for safety
        console.print(Text(f"Unknown response '{visible(response)}', treating as deny", style="dim"))
        return PromptResponse.DENY
