"""Tool schemas offered to the model and the default system prompt describing them."""

from __future__ import annotations

from operator_core.provider import ToolSchema


def build_tool_schemas() -> list[ToolSchema]:
    """Get tool schemas for the LLM."""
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
            name="edit_file",
            description="Replace text in a file. old_text must occur exactly once; include enough lines to make it unique.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to the file to edit"},
                    "old_text": {"type": "string", "description": "Text to replace, copied exactly from the file"},
                    "new_text": {"type": "string", "description": "Text to put in its place; empty deletes it"},
                },
                "required": ["path", "old_text", "new_text"],
            },
        ),
        ToolSchema(
            name="apply_patch",
            description="Apply a unified diff patch to a file. Line numbers must be exact; edit_file is simpler.",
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


def default_system_prompt() -> str:
    """Return the default system prompt.

    It names no host path: container runs see the project somewhere else, the file
    tools refuse absolute paths, and the path would reach a remote provider.
    """
    return """You are an AI assistant with access to tools for file operations and command execution.

Your working directory is the project workspace.

Available tools:
- read_file: Read file contents
- write_file: Write content to a file
- list_dir: List directory contents
- delete_file: Delete a file
- edit_file: Change part of a file by replacing exact text (best for small changes)
- apply_patch: Apply a unified diff patch with exact line numbers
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
6. Paths are relative to the workspace ('.' is its root); absolute paths are refused. List a directory before guessing what is in it.
7. A denied command stays denied, so do not retry it. If your changes are complete, call finish; the operator runs their own checks afterwards.
"""
