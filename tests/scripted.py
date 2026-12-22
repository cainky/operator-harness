"""Scripted-provider helpers shared by engine-level tests."""

from __future__ import annotations

import json
from typing import Any

from operator_core.provider import CompletionResult, FinishReason, ToolCall, Usage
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
    out = []
    for line in (run_log.run_dir / "run.jsonl").read_text(encoding="utf8").splitlines():
        ev = json.loads(line)
        if ev["event"] == kind:
            out.append(ev)
    return out
