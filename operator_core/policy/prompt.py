"""Prompt UI for user approvals when policy requires confirmation."""

from __future__ import annotations

import ctypes
import re
import sys
from enum import Enum

from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from operator_core.policy.display import visible, visible_lines

if sys.platform == "win32":
    import msvcrt


class PromptResponse(str, Enum):
    """User response to an approval prompt."""

    ALLOW = "allow"
    DENY = "deny"
    ABORT = "abort"  # User wants to stop the entire run


class ApprovalAborted(Exception):
    """The approver stopped the run instead of answering for one operation."""


def is_interactive() -> bool:
    """Whether a person can answer on stdin.

    On Windows isatty() is also true for NUL, and false for the terminal of Git
    Bash and MSYS2, which connects programs through a named pipe.
    """
    try:
        is_tty = sys.stdin.isatty()
        if sys.platform != "win32":
            return is_tty
        handle = msvcrt.get_osfhandle(sys.stdin.fileno())
    except (AttributeError, OSError, ValueError):
        return False
    if is_tty:
        return bool(ctypes.windll.kernel32.GetConsoleMode(
            ctypes.c_void_p(handle), ctypes.byref(ctypes.c_ulong())
        ))
    return _is_msys_terminal(_pipe_name(handle))


def _pipe_name(handle: int) -> str:
    """Name of the pipe behind a Windows handle, or an empty string."""
    buffer = ctypes.create_string_buffer(4 + 2 * 1024)  # FILE_NAME_INFO: byte length, then UTF-16
    file_name_info = 2
    if not ctypes.windll.kernel32.GetFileInformationByHandleEx(
        ctypes.c_void_p(handle), file_name_info, buffer, len(buffer)
    ):
        return ""
    length = int.from_bytes(buffer.raw[:4], "little")
    return buffer.raw[4:4 + length].decode("utf-16-le", errors="replace")


def _is_msys_terminal(pipe_name: str) -> bool:
    return re.fullmatch(r"\\(?:msys|cygwin)-[0-9a-f]+-pty\d+-from-master", pipe_name) is not None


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
    content.append(visible_lines(details))
    if reason_codes:
        content.append("\nReason: ", style="bold")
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
    if not is_interactive():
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
    if response in ("n", "no"):
        return PromptResponse.DENY
    if response in ("a", "abort"):
        return PromptResponse.ABORT
    if response == "":
        # Empty response uses default
        return PromptResponse.ALLOW if default_allow else PromptResponse.DENY
    # Unknown response treated as deny for safety
    console.print(Text(f"Unknown response '{visible(response)}', treating as deny", style="dim"))
    return PromptResponse.DENY
