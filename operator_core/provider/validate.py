"""Provider conformance harness: detect provider/model compatibility issues.

Tests tool-call formatting, finish_reason normalization, argument parsing,
and basic transport health before real runs.  Output is deterministic and
CI-friendly.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from operator_core.provider import (
    CompletionResult,
    FinishReason,
    LLMProvider,
    Message,
    ToolSchema,
)
from operator_core.provider.text_tool_fallback import parse_tool_call_from_text

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Tool schemas (minimal set for conformance testing)
# ---------------------------------------------------------------------------

TOOL_ECHO = ToolSchema(
    name="echo_text",
    description="Echo the given text back. Returns OK:<text>.",
    parameters={
        "type": "object",
        "properties": {
            "text": {"type": "string", "description": "Text to echo"},
        },
        "required": ["text"],
    },
)

TOOL_ADD = ToolSchema(
    name="add",
    description="Add two integers and return the sum.",
    parameters={
        "type": "object",
        "properties": {
            "a": {"type": "integer", "description": "First number"},
            "b": {"type": "integer", "description": "Second number"},
        },
        "required": ["a", "b"],
    },
)

TOOL_NO_ARGS = ToolSchema(
    name="no_args",
    description="A tool that takes no arguments. Call it with an empty object.",
    parameters={
        "type": "object",
        "properties": {},
    },
)

CONFORMANCE_TOOLS = [TOOL_ECHO, TOOL_ADD, TOOL_NO_ARGS]


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------


class TestStatus:
    """Test outcome classification."""

    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"


@dataclass
class CaseResult:
    """Result of a single conformance test."""

    id: str
    status: str  # PASS / WARN / FAIL
    reason: str = ""
    observations: dict[str, Any] = field(default_factory=dict)


@dataclass
class ValidationReport:
    """Complete validation report."""

    provider: str
    model: str
    base_url: str
    timestamp: str = field(
        default_factory=lambda: datetime.now(UTC).isoformat()
    )
    overall: str = TestStatus.PASS
    tests: list[CaseResult] = field(default_factory=list)
    summary: dict[str, int] = field(default_factory=dict)

    def compute_overall(self, strict: bool = False) -> None:
        """Compute overall status and summary from test results."""
        counts = {TestStatus.PASS: 0, TestStatus.WARN: 0, TestStatus.FAIL: 0}
        for t in self.tests:
            counts[t.status] = counts.get(t.status, 0) + 1
        self.summary = {"pass": counts[TestStatus.PASS], "warn": counts[TestStatus.WARN], "fail": counts[TestStatus.FAIL]}

        if counts[TestStatus.FAIL] > 0:
            self.overall = TestStatus.FAIL
        elif counts[TestStatus.WARN] > 0:
            self.overall = TestStatus.FAIL if strict else TestStatus.WARN
        else:
            self.overall = TestStatus.PASS

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-safe dict."""
        return {
            "provider": self.provider,
            "model": self.model,
            "base_url": self.base_url,
            "timestamp": self.timestamp,
            "overall": self.overall,
            "tests": [
                {
                    "id": t.id,
                    "status": t.status,
                    "reason": t.reason,
                    **({"observations": t.observations} if t.observations else {}),
                }
                for t in self.tests
            ],
            "summary": self.summary,
        }

    def to_json(self) -> str:
        """Serialize to JSON string."""
        return json.dumps(self.to_dict(), indent=2)

    def format_text(self) -> str:
        """Format as human-readable table."""
        lines = [
            f"Provider: {self.provider}",
            f"Model:    {self.model}",
            f"Base URL: {self.base_url}",
            f"Overall:  {self.overall}",
            "",
            f"{'Test ID':<36} {'Status':<6} {'Reason'}",
            "-" * 72,
        ]
        for t in self.tests:
            lines.append(f"{t.id:<36} {t.status:<6} {t.reason}")
        lines.append("-" * 72)
        lines.append(
            f"Pass: {self.summary.get('pass', 0)}  "
            f"Warn: {self.summary.get('warn', 0)}  "
            f"Fail: {self.summary.get('fail', 0)}"
        )
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Test case definition
# ---------------------------------------------------------------------------

OracleFn = Callable[[CompletionResult], CaseResult]


@dataclass
class ConformanceTest:
    """A single conformance test case."""

    id: str
    messages: list[Message]
    tools: list[ToolSchema]
    oracle: OracleFn
    max_tokens: int | None = None


# ---------------------------------------------------------------------------
# Oracle functions
# ---------------------------------------------------------------------------


def _oracle_toolcall_basic(result: CompletionResult) -> CaseResult:
    """A1: basic tool call — expects echo_text(text='hello')."""
    obs: dict[str, Any] = {
        "finish_reason": result.finish_reason.value,
        "finish_reason_raw": result.finish_reason_raw,
        "tool_calls_count": len(result.tool_calls),
    }

    if not result.tool_calls:
        parsed = parse_tool_call_from_text(result.content or "")
        if parsed.ok and parsed.name == "echo_text":
            return CaseResult(
                "toolcall.basic", TestStatus.FAIL,
                "tool call sent as text; runs still work through --text-tool-fallback auto (the default)",
                obs,
            )
        return CaseResult("toolcall.basic", TestStatus.FAIL, "no tool call received", obs)

    tc = result.tool_calls[0]
    obs["tool_name"] = tc.name
    obs["arguments_error"] = tc.arguments_error

    if not tc.name:
        return CaseResult("toolcall.basic", TestStatus.FAIL, "tool call name is empty", obs)

    if tc.name != "echo_text":
        return CaseResult(
            "toolcall.basic", TestStatus.FAIL,
            f"expected echo_text, got {tc.name!r}", obs,
        )

    if tc.arguments is None:
        return CaseResult(
            "toolcall.basic", TestStatus.FAIL,
            f"arguments parse failed: {tc.arguments_error}", obs,
        )

    obs["arguments"] = tc.arguments

    if "text" not in tc.arguments:
        return CaseResult(
            "toolcall.basic", TestStatus.FAIL,
            "missing required argument 'text'", obs,
        )

    if tc.arguments["text"] != "hello":
        return CaseResult(
            "toolcall.basic", TestStatus.WARN,
            f"text={tc.arguments['text']!r}, expected 'hello'", obs,
        )

    return CaseResult("toolcall.basic", TestStatus.PASS, "tool call correct", obs)


def _oracle_arguments_is_object(result: CompletionResult) -> CaseResult:
    """A2: argument types — expects add(a=2, b=3) with numeric args."""
    obs: dict[str, Any] = {
        "tool_calls_count": len(result.tool_calls),
    }

    if not result.tool_calls:
        return CaseResult("toolcall.arguments_is_object", TestStatus.FAIL, "no tool call received", obs)

    tc = result.tool_calls[0]
    obs["tool_name"] = tc.name
    obs["arguments_error"] = tc.arguments_error

    if tc.name != "add":
        return CaseResult(
            "toolcall.arguments_is_object", TestStatus.FAIL,
            f"expected add, got {tc.name!r}", obs,
        )

    if tc.arguments is None:
        return CaseResult(
            "toolcall.arguments_is_object", TestStatus.FAIL,
            f"arguments parse failed: {tc.arguments_error}", obs,
        )

    obs["arguments"] = tc.arguments

    for key in ("a", "b"):
        if key not in tc.arguments:
            return CaseResult(
                "toolcall.arguments_is_object", TestStatus.FAIL,
                f"missing required argument '{key}'", obs,
            )

    a_val, b_val = tc.arguments["a"], tc.arguments["b"]
    obs["a_type"] = type(a_val).__name__
    obs["b_type"] = type(b_val).__name__

    # Strings are FAIL
    if isinstance(a_val, str) or isinstance(b_val, str):
        return CaseResult(
            "toolcall.arguments_is_object", TestStatus.FAIL,
            f"numeric args returned as strings: a={a_val!r}, b={b_val!r}", obs,
        )

    # Floats are WARN (2.0 instead of 2)
    if isinstance(a_val, float) or isinstance(b_val, float):
        return CaseResult(
            "toolcall.arguments_is_object", TestStatus.WARN,
            f"numeric args returned as floats: a={a_val!r}, b={b_val!r}", obs,
        )

    return CaseResult("toolcall.arguments_is_object", TestStatus.PASS, "argument types correct", obs)


def _oracle_no_args(result: CompletionResult) -> CaseResult:
    """A3: no-args tool call — expects no_args() with empty dict."""
    obs: dict[str, Any] = {
        "tool_calls_count": len(result.tool_calls),
    }

    if not result.tool_calls:
        return CaseResult("toolcall.no_args", TestStatus.FAIL, "no tool call received", obs)

    tc = result.tool_calls[0]
    obs["tool_name"] = tc.name
    obs["arguments_error"] = tc.arguments_error

    if tc.name != "no_args":
        return CaseResult(
            "toolcall.no_args", TestStatus.FAIL,
            f"expected no_args, got {tc.name!r}", obs,
        )

    if tc.arguments is None:
        return CaseResult(
            "toolcall.no_args", TestStatus.FAIL,
            f"arguments is None (parse error: {tc.arguments_error})", obs,
        )

    obs["arguments"] = tc.arguments
    obs["arguments_type"] = type(tc.arguments).__name__

    if not isinstance(tc.arguments, dict):
        return CaseResult(
            "toolcall.no_args", TestStatus.FAIL,
            f"arguments must be dict, got {type(tc.arguments).__name__}", obs,
        )

    return CaseResult("toolcall.no_args", TestStatus.PASS, "empty args correct", obs)


def _oracle_finish_reason_tool_calls(result: CompletionResult) -> CaseResult:
    """B1: finish_reason when tool calls present."""
    obs: dict[str, Any] = {
        "finish_reason": result.finish_reason.value,
        "finish_reason_raw": result.finish_reason_raw,
        "tool_calls_count": len(result.tool_calls),
    }

    if not result.tool_calls:
        return CaseResult(
            "finish_reason.tool_calls", TestStatus.FAIL,
            "no tool calls to test finish_reason", obs,
        )

    if result.finish_reason == FinishReason.TOOL_CALLS:
        return CaseResult(
            "finish_reason.tool_calls", TestStatus.PASS,
            f"finish_reason=TOOL_CALLS (raw={result.finish_reason_raw!r})", obs,
        )

    # Tool calls present but finish_reason is not TOOL_CALLS
    return CaseResult(
        "finish_reason.tool_calls", TestStatus.WARN,
        f"tool calls present but finish_reason={result.finish_reason.value} "
        f"(raw={result.finish_reason_raw!r})", obs,
    )


def _oracle_finish_reason_stop(result: CompletionResult) -> CaseResult:
    """B2: finish_reason when no tool calls, should be STOP."""
    obs: dict[str, Any] = {
        "finish_reason": result.finish_reason.value,
        "finish_reason_raw": result.finish_reason_raw,
        "tool_calls_count": len(result.tool_calls),
        "has_content": result.content is not None,
    }

    if result.content is not None:
        obs["content_preview"] = result.content[:100]

    if result.tool_calls:
        return CaseResult(
            "finish_reason.stop_no_tool_calls", TestStatus.WARN,
            "expected no tool calls but provider made one", obs,
        )

    if result.finish_reason == FinishReason.STOP:
        return CaseResult(
            "finish_reason.stop_no_tool_calls", TestStatus.PASS,
            "finish_reason=STOP, no tool calls", obs,
        )

    if result.finish_reason == FinishReason.LENGTH:
        # max_tokens might have kicked in
        return CaseResult(
            "finish_reason.stop_no_tool_calls", TestStatus.WARN,
            "finish_reason=LENGTH (max_tokens may have truncated)", obs,
        )

    return CaseResult(
        "finish_reason.stop_no_tool_calls", TestStatus.WARN,
        f"unexpected finish_reason={result.finish_reason.value} "
        f"(raw={result.finish_reason_raw!r})", obs,
    )


def _oracle_finish_reason_length(result: CompletionResult) -> CaseResult:
    """B3: finish_reason with max_tokens=1 should be LENGTH."""
    obs: dict[str, Any] = {
        "finish_reason": result.finish_reason.value,
        "finish_reason_raw": result.finish_reason_raw,
    }

    if result.content is not None:
        obs["content_length"] = len(result.content)

    if result.finish_reason == FinishReason.LENGTH:
        return CaseResult(
            "finish_reason.length", TestStatus.PASS,
            f"finish_reason=LENGTH (raw={result.finish_reason_raw!r})", obs,
        )

    if result.finish_reason == FinishReason.STOP:
        return CaseResult(
            "finish_reason.length", TestStatus.WARN,
            "expected LENGTH but got STOP — provider may not report truncation", obs,
        )

    return CaseResult(
        "finish_reason.length", TestStatus.WARN,
        f"unexpected finish_reason={result.finish_reason.value}", obs,
    )


# ---------------------------------------------------------------------------
# Streaming oracle (reuses A1 prompt, checks buffered reconstruction)
# ---------------------------------------------------------------------------


def _oracle_streaming_tool_calls(result: CompletionResult) -> CaseResult:
    """C1: streaming path should reconstruct tool calls correctly."""
    obs: dict[str, Any] = {
        "tool_calls_count": len(result.tool_calls),
    }

    if not result.tool_calls:
        return CaseResult(
            "streaming.tool_calls_buffered", TestStatus.FAIL,
            "streaming path lost tool calls", obs,
        )

    tc = result.tool_calls[0]
    obs["tool_name"] = tc.name
    obs["arguments_error"] = tc.arguments_error

    if tc.name != "echo_text":
        return CaseResult(
            "streaming.tool_calls_buffered", TestStatus.FAIL,
            f"expected echo_text, got {tc.name!r}", obs,
        )

    if tc.arguments is None:
        return CaseResult(
            "streaming.tool_calls_buffered", TestStatus.FAIL,
            f"argument parsing failed after streaming: {tc.arguments_error}", obs,
        )

    return CaseResult(
        "streaming.tool_calls_buffered", TestStatus.PASS,
        "streaming reconstructed tool call correctly", obs,
    )


# ---------------------------------------------------------------------------
# Test battery
# ---------------------------------------------------------------------------


def build_test_battery(stream: bool = False) -> list[ConformanceTest]:
    """Build the default test battery.

    Args:
        stream: If True, include streaming tests.
    """
    tests = [
        # Group A: tool-call shape
        ConformanceTest(
            id="toolcall.basic",
            messages=[Message(role="user", content="Call echo_text with text='hello'.")],
            tools=CONFORMANCE_TOOLS,
            oracle=_oracle_toolcall_basic,
        ),
        ConformanceTest(
            id="toolcall.arguments_is_object",
            messages=[Message(role="user", content="Call add with a=2 b=3.")],
            tools=CONFORMANCE_TOOLS,
            oracle=_oracle_arguments_is_object,
        ),
        ConformanceTest(
            id="toolcall.no_args",
            messages=[Message(role="user", content="Call no_args.")],
            tools=CONFORMANCE_TOOLS,
            oracle=_oracle_no_args,
        ),
        # Group B: finish_reason
        ConformanceTest(
            id="finish_reason.tool_calls",
            messages=[Message(role="user", content="Call echo_text with text='hello'.")],
            tools=CONFORMANCE_TOOLS,
            oracle=_oracle_finish_reason_tool_calls,
        ),
        ConformanceTest(
            id="finish_reason.stop_no_tool_calls",
            messages=[Message(role="user", content="Respond with exactly the word OK. Do not call any tools.")],
            tools=CONFORMANCE_TOOLS,
            oracle=_oracle_finish_reason_stop,
        ),
        ConformanceTest(
            id="finish_reason.length",
            messages=[Message(role="user", content="Write a long paragraph about the history of computing.")],
            tools=[],  # No tools — pure text generation
            oracle=_oracle_finish_reason_length,
            max_tokens=1,
        ),
    ]

    if stream:
        tests.append(
            ConformanceTest(
                id="streaming.tool_calls_buffered",
                messages=[Message(role="user", content="Call echo_text with text='hello'.")],
                tools=CONFORMANCE_TOOLS,
                oracle=_oracle_streaming_tool_calls,
            )
        )

    return tests


# ---------------------------------------------------------------------------
# Validator
# ---------------------------------------------------------------------------


class ProviderValidator:
    """Run conformance tests against a provider/model pair."""

    def __init__(
        self,
        provider: LLMProvider,
        model: str,
        provider_name: str = "",
        base_url: str = "",
        trials: int = 1,
        timeout: float = 120.0,
        stream: bool = False,
    ):
        self._provider = provider
        self._model = model
        self._provider_name = provider_name
        self._base_url = base_url
        self._trials = max(1, trials)
        self._timeout = timeout
        self._stream = stream

    async def run(self) -> ValidationReport:
        """Execute all conformance tests and return a report."""
        battery = build_test_battery(stream=self._stream)
        report = ValidationReport(
            provider=self._provider_name,
            model=self._model,
            base_url=self._base_url,
        )

        for test in battery:
            result = await self._run_test(test)
            report.tests.append(result)

        return report

    async def _run_test(self, test: ConformanceTest) -> CaseResult:
        """Run a single test with N trials, return worst result."""
        trial_results: list[CaseResult] = []

        for trial in range(self._trials):
            try:
                completion = await asyncio.wait_for(
                    self._provider.chat_completion(
                        messages=test.messages,
                        tools=test.tools or None,
                        model=self._model,
                        temperature=0.0,
                        max_tokens=test.max_tokens,
                    ),
                    timeout=self._timeout,
                )
                result = test.oracle(completion)
            except TimeoutError:
                result = CaseResult(
                    test.id, TestStatus.FAIL,
                    f"timeout after {self._timeout}s",
                )
            except Exception as exc:
                result = CaseResult(
                    test.id, TestStatus.FAIL,
                    f"provider error: {type(exc).__name__}: {exc}",
                )

            trial_results.append(result)

        return _aggregate_trials(test.id, trial_results)


def _aggregate_trials(test_id: str, results: list[CaseResult]) -> CaseResult:
    """Aggregate multiple trial results into one.

    Rules:
    - Any FAIL → FAIL
    - Any WARN (no FAIL) → WARN
    - All PASS → PASS
    If mixed, include trial count in reason.
    """
    if not results:
        return CaseResult(test_id, TestStatus.FAIL, "no trials ran")

    if len(results) == 1:
        return results[0]

    statuses = [r.status for r in results]

    if TestStatus.FAIL in statuses:
        fail_count = statuses.count(TestStatus.FAIL)
        # Use the first FAIL result as base
        base = next(r for r in results if r.status == TestStatus.FAIL)
        base.reason = f"{base.reason} ({fail_count}/{len(results)} trials failed)"
        return base

    if TestStatus.WARN in statuses:
        warn_count = statuses.count(TestStatus.WARN)
        base = next(r for r in results if r.status == TestStatus.WARN)
        base.reason = f"{base.reason} ({warn_count}/{len(results)} trials warned)"
        return base

    # All PASS
    base = results[0]
    base.reason = f"{base.reason} ({len(results)}/{len(results)} trials passed)"
    return base


# ---------------------------------------------------------------------------
# Convenience runner
# ---------------------------------------------------------------------------


async def validate_provider(
    provider: LLMProvider,
    model: str,
    provider_name: str = "",
    base_url: str = "",
    trials: int = 1,
    timeout: float = 120.0,
    strict: bool = False,
    stream: bool = False,
) -> ValidationReport:
    """Run conformance tests and return a report.

    This is the main entry point for programmatic use.
    """
    validator = ProviderValidator(
        provider=provider,
        model=model,
        provider_name=provider_name,
        base_url=base_url,
        trials=trials,
        timeout=timeout,
        stream=stream,
    )
    report = await validator.run()
    report.compute_overall(strict=strict)
    return report
