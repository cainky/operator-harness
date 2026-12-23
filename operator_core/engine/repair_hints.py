"""Repair hints for tool errors.

Provides structured, actionable guidance to help models correct invalid tool calls.
Designed for weak models that struggle with path formats, argument schemas, etc.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RepairHint:
    """Structured repair hint for a tool error."""

    hint: str
    valid_examples: list[str]
    invalid_examples: list[str]


# Error code -> RepairHint mapping
REPAIR_HINTS: dict[str, RepairHint] = {
    # Path jail errors
    "PATH_ESCAPE": RepairHint(
        hint="Use workspace-relative paths only. No drive letters, no colons, no absolute paths, no backslashes.",
        valid_examples=["hello.txt", "src/main.py", "docs/readme.md"],
        invalid_examples=["C:\\Users\\...", "/absolute/path", "D:/file.txt"],
    ),
    "PATH_TRAVERSAL": RepairHint(
        hint="Parent directory traversal (..) is not allowed. Stay within the workspace.",
        valid_examples=["src/utils.py", "lib/helper.py"],
        invalid_examples=["../secret.txt", "src/../../etc/passwd"],
    ),
    "NOT_FOUND": RepairHint(
        hint="The file or directory does not exist. Check the path and try again.",
        valid_examples=["existing_file.py"],
        invalid_examples=["nonexistent_file.py"],
    ),
    "NOT_A_FILE": RepairHint(
        hint="Expected a file but found a directory. Provide a file path, not a directory.",
        valid_examples=["src/main.py"],
        invalid_examples=["src/"],
    ),
    "NOT_A_DIRECTORY": RepairHint(
        hint="Expected a directory but found a file. Provide a directory path.",
        valid_examples=["src", "docs"],
        invalid_examples=["main.py"],
    ),
    # Command errors
    "INVALID_ARGS": RepairHint(
        hint="The command arguments are invalid. Check required fields and types.",
        valid_examples=['{"cmd": ["ls", "-la"]}', '{"cmd": ["python", "script.py"]}'],
        invalid_examples=['{"cmd": "ls -la"}', '{"cmd": []}'],
    ),
    "POLICY_DENIED": RepairHint(
        hint="Do not retry this; it will be denied again. Use read_file and list_dir to inspect files. "
             "If your changes are complete, call finish; the operator's checks run afterwards.",
        valid_examples=["pytest", "python script.py", "npm test"],
        invalid_examples=["python -c ...", "bash -c ...", "curl ..."],
    ),
    "USER_DENIED": RepairHint(
        hint="The user refused this. Do not ask for it again; take another approach or call finish.",
        valid_examples=["another command", "finish"],
        invalid_examples=["the same command again"],
    ),
    # Schema errors
    "SCHEMA_ERROR": RepairHint(
        hint="The tool arguments don't match the expected schema. Check required fields and types.",
        valid_examples=['{"path": "file.txt", "content": "hello"}'],
        invalid_examples=['{"filepath": "file.txt"}', '{"path": 123}'],
    ),
    # Unknown tool
    "UNKNOWN_TOOL": RepairHint(
        hint="The tool name is not recognized. Use one of the available tools.",
        valid_examples=["read_file", "write_file", "list_dir", "run_cmd", "finish"],
        invalid_examples=["readFile", "write", "execute"],
    ),
}


def format_error_with_hint(error_code: str, error_message: str) -> str:
    """Format an error with repair hints for model consumption.

    Args:
        error_code: The error code (e.g., "PATH_ESCAPE")
        error_message: The original error message

    Returns:
        Formatted error string with hints if available
    """
    lines = [
        f"ERROR_CODE: {error_code}",
        f"MESSAGE: {error_message}",
    ]

    hint = REPAIR_HINTS.get(error_code)
    if hint:
        lines.append(f"HINT: {hint.hint}")
        if hint.valid_examples:
            lines.append(f"VALID: {', '.join(repr(e) for e in hint.valid_examples[:3])}")
        if hint.invalid_examples:
            lines.append(f"INVALID: {', '.join(repr(e) for e in hint.invalid_examples[:3])}")

    return "\n".join(lines)


__all__ = [
    "RepairHint",
    "REPAIR_HINTS",
    "format_error_with_hint",
]
