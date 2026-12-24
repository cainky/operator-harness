"""Scripted-provider helpers shared by engine-level tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from operator_core import chain
from operator_core.provider import (
    CompletionResult,
    FinishReason,
    Message,
    ToolCall,
    ToolSchema,
    Usage,
)
from operator_core.run_log import RunLog


class ScriptedProvider:
    def __init__(self, responses: list[CompletionResult]):
        self.responses = responses
        self.i = 0
        self.tools_seen: list[list[str]] = []

    async def chat_completion(self, messages, tools=None, **kwargs) -> CompletionResult:
        self.tools_seen.append([t.name for t in tools or []])
        if self.i < len(self.responses):
            r = self.responses[self.i]
            self.i += 1
            return r
        return resp(call("finish", {"message": "done"}, "tc_fin"))

    async def close(self) -> None:
        pass


def call(name: str, args: dict[str, Any], cid: str) -> ToolCall:
    return ToolCall(id=cid, name=name, arguments=args, arguments_raw=json.dumps(args))


def resp(*calls: ToolCall) -> CompletionResult:
    return CompletionResult(
        content=None, tool_calls=list(calls), finish_reason=FinishReason.TOOL_CALLS,
        usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )


def events(run_log: RunLog, kind: str) -> list[dict[str, Any]]:
    return [event for event in read_events(run_log) if event["event"] == kind]


def read_events(run_log: RunLog) -> list[dict[str, Any]]:
    """Every event of a run, in order."""
    text = (run_log.run_dir / "run.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines()]


def chain_of_file(log_path: Path, run_id: str) -> tuple[str, int]:
    """Chain head and line count recomputed from a run.jsonl file."""
    head, lines = chain.genesis(run_id), log_path.read_text(encoding="utf-8").splitlines()
    for line in lines:
        head = chain.extend(head, line)
    return head.hex(), len(lines)


class MockProvider:
    """Mock LLM provider for testing."""

    def __init__(self, responses: list[CompletionResult] | None = None):
        """Initialize with optional list of responses to return in sequence."""
        self.responses = responses or []
        self.call_count = 0
        self.messages_received: list[list[Message]] = []

    async def chat_completion(
        self,
        messages: list[Message],
        tools: list[ToolSchema] | None = None,
        model: str = "",
        temperature: float = 0.0,
        max_tokens: int | None = None,
        tool_choice: str | dict[str, Any] | None = None,
    ) -> CompletionResult:
        """Return mocked completion result."""
        self.messages_received.append(list(messages))  # Copy messages

        if self.call_count < len(self.responses):
            response = self.responses[self.call_count]
            self.call_count += 1
            return response

        # Default response if no more responses configured
        return CompletionResult(
            content="I don't know what to do.",
            tool_calls=[
                ToolCall(
                    id="tc_finish",
                    name="finish",
                    arguments={"message": "Task completed"},
                    arguments_raw='{"message": "Task completed"}',
                )
            ],
            finish_reason=FinishReason.TOOL_CALLS,
            usage=Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
        )

    async def close(self) -> None:
        """Close the provider."""


def make_tool_call(name: str, args: dict[str, Any], call_id: str = "tc_1") -> ToolCall:
    """Helper to create a ToolCall."""
    return ToolCall(
        id=call_id,
        name=name,
        arguments=args,
        arguments_raw=json.dumps(args),
    )


def make_response(
    tool_calls: list[ToolCall] | None = None,
    content: str | None = None,
    finish_reason: FinishReason = FinishReason.TOOL_CALLS,
) -> CompletionResult:
    """Helper to create a CompletionResult."""
    return CompletionResult(
        content=content,
        tool_calls=tool_calls or [],
        finish_reason=finish_reason,
        usage=Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
    )
