"""MCP tool definitions and handlers."""

from __future__ import annotations

from operator_core.chat.errors import BudgetExceededError, ChatError
from operator_core.chat.runtime import ChatRuntime
from operator_core.chat.session import MAX_SESSION_ID_LENGTH, _validate_optional_session_id

# Tool schemas for MCP tools/list response
TOOL_SCHEMAS = [
    {
        "name": "ask_model",
        "description": (
            "Send a prompt to an LLM and get a response, keeping conversation "
            "context within a session. Uses the server's model unless provider/model "
            "name another model the server allows (see model_status)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "The prompt to send to the model",
                },
                "provider": {
                    "type": "string",
                    "description": "Provider name (ollama, openai, anthropic). Optional; "
                    "provider/model must be one the server allows.",
                },
                "model": {
                    "type": "string",
                    "description": "Model name (e.g. gpt-4o, claude-3-5-sonnet). Optional.",
                },
                "session_id": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": MAX_SESSION_ID_LENGTH,
                    "description": (
                        "Session ID for conversation continuity. "
                        "Omit to start a new session."
                    ),
                },
                "system": {
                    "type": "string",
                    "description": "System prompt. Optional.",
                },
                "temperature": {
                    "type": "number",
                    "description": "Sampling temperature (0.0-2.0). Default 0.0.",
                },
                "max_tokens": {
                    "type": "integer",
                    "description": "Maximum response tokens. Optional.",
                },
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "chat_reset",
        "description": "Reset/delete a chat session, clearing its history.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_id": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": MAX_SESSION_ID_LENGTH,
                    "description": "The session ID to reset.",
                },
            },
            "required": ["session_id"],
        },
    },
    {
        "name": "model_status",
        "description": (
            "Get status of available providers, active sessions, "
            "and budget usage."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {},
        },
    },
]


async def handle_ask_model(runtime: ChatRuntime, arguments: dict) -> dict:
    """Handle ask_model tool call."""
    prompt = arguments.get("prompt", "")
    if not prompt:
        return {"isError": True, "content": [{"type": "text", "text": "prompt is required"}]}

    try:
        result = await runtime.ask(
            prompt=prompt,
            provider=arguments.get("provider"),
            model=arguments.get("model"),
            session_id=arguments.get("session_id"),
            system=arguments.get("system"),
            temperature=arguments.get("temperature", 0.0),
            max_tokens=arguments.get("max_tokens"),
        )
        content = [{"type": "text", "text": result.text}]
        if result.finish_reason == "length":
            content.insert(0, {"type": "text", "text": (
                "Response was truncated. Try asking for a shorter answer."
            )})
        return {
            "content": content,
            "metadata": result.to_dict(),
        }
    except BudgetExceededError as exc:
        return {
            "isError": True,
            "content": [{"type": "text", "text": f"Budget exceeded: {exc}"}],
            "metadata": {"error_code": exc.code},
        }
    except ChatError as exc:
        return {
            "isError": True,
            "content": [{"type": "text", "text": f"Chat error: {exc}"}],
            "metadata": {"error_code": exc.code},
        }


async def handle_chat_reset(runtime: ChatRuntime, arguments: dict) -> dict:
    """Handle chat_reset tool call."""
    session_id = arguments.get("session_id")
    try:
        _validate_optional_session_id(session_id, required=True)
        deleted = await runtime.reset_session(session_id)
    except ChatError as exc:
        return {"isError": True, "content": [{"type": "text", "text": str(exc)}]}
    if deleted:
        return {"content": [{"type": "text", "text": f"Session {session_id} reset."}]}
    return {
        "isError": True,
        "content": [{"type": "text", "text": f"Session {session_id} not found."}],
    }


async def handle_model_status(runtime: ChatRuntime, arguments: dict) -> dict:
    """Handle model_status tool call."""
    import json

    status = runtime.get_status()
    return {"content": [{"type": "text", "text": json.dumps(status, indent=2)}]}


# Dispatcher mapping tool name -> handler
TOOL_HANDLERS = {
    "ask_model": handle_ask_model,
    "chat_reset": handle_chat_reset,
    "model_status": handle_model_status,
}


__all__ = [
    "TOOL_HANDLERS",
    "TOOL_SCHEMAS",
    "handle_ask_model",
    "handle_chat_reset",
    "handle_model_status",
]
