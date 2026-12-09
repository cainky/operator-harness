"""Base types for tools."""

from __future__ import annotations

from pydantic import BaseModel


class ToolResult(BaseModel):
    """Base result for all tools."""

    success: bool
    error_code: str | None = None
    error_message: str | None = None
