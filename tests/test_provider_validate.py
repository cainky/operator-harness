"""Tests for provider conformance harness."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock

import pytest

from operator_core.provider import (
    CompletionResult,
    FinishReason,
    ToolCall,
)
from operator_core.provider.validate import (
    CONFORMANCE_TOOLS,
    CaseResult,
    TestStatus,
    ValidationReport,
    _aggregate_trials,
    _oracle_arguments_is_object,
    _oracle_finish_reason_length,
    _oracle_finish_reason_stop,
    _oracle_finish_reason_tool_calls,
    _oracle_no_args,
    _oracle_streaming_tool_calls,
    _oracle_toolcall_basic,
    build_test_battery,
    validate_provider,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_tool_call(
    name: str = "echo_text",
    arguments: dict[str, Any] | None = None,
    arguments_raw: str = "",
    arguments_error: str | None = None,
) -> ToolCall:
    if arguments is None and not arguments_error:
        arguments = {"text": "hello"}
    if not arguments_raw:
        import json

        arguments_raw = json.dumps(arguments) if arguments else "{}"
    return ToolCall(
        id="tc_1",
        name=name,
        arguments=arguments,
        arguments_raw=arguments_raw,
        arguments_error=arguments_error,
    )


def _make_result(
    tool_calls: list[ToolCall] | None = None,
    content: str | None = None,
    finish_reason: FinishReason = FinishReason.TOOL_CALLS,
    finish_reason_raw: str = "tool_calls",
) -> CompletionResult:
    return CompletionResult(
        content=content,
        tool_calls=tool_calls or [],
        finish_reason=finish_reason,
        finish_reason_raw=finish_reason_raw,
    )


# ---------------------------------------------------------------------------
# Group A: Tool-call shape oracles
# ---------------------------------------------------------------------------


class TestOracleToolcallBasic:
    """A1: toolcall.basic oracle."""

    def test_pass_correct_call(self):
        tc = _make_tool_call(name="echo_text", arguments={"text": "hello"})
        r = _oracle_toolcall_basic(_make_result(tool_calls=[tc]))
        assert r.status == TestStatus.PASS

    def test_fail_no_tool_call(self):
        r = _oracle_toolcall_basic(_make_result(tool_calls=[]))
        assert r.status == TestStatus.FAIL
        assert "no tool call" in r.reason

    def test_fail_wrong_name(self):
        tc = _make_tool_call(name="add", arguments={"a": 1, "b": 2})
        r = _oracle_toolcall_basic(_make_result(tool_calls=[tc]))
        assert r.status == TestStatus.FAIL
        assert "expected echo_text" in r.reason

    def test_fail_empty_name(self):
        tc = _make_tool_call(name="", arguments={"text": "hello"})
        r = _oracle_toolcall_basic(_make_result(tool_calls=[tc]))
        assert r.status == TestStatus.FAIL
        assert "empty" in r.reason

    def test_fail_parse_error(self):
        tc = _make_tool_call(
            name="echo_text",
            arguments=None,
            arguments_raw="{bad json",
            arguments_error="Invalid JSON",
        )
        r = _oracle_toolcall_basic(_make_result(tool_calls=[tc]))
        assert r.status == TestStatus.FAIL
        assert "parse failed" in r.reason

    def test_fail_missing_text_arg(self):
        tc = _make_tool_call(name="echo_text", arguments={"msg": "hello"})
        r = _oracle_toolcall_basic(_make_result(tool_calls=[tc]))
        assert r.status == TestStatus.FAIL
        assert "missing" in r.reason

    def test_warn_wrong_text_value(self):
        tc = _make_tool_call(name="echo_text", arguments={"text": "world"})
        r = _oracle_toolcall_basic(_make_result(tool_calls=[tc]))
        assert r.status == TestStatus.WARN
        assert "world" in r.reason


class TestOracleArgumentsIsObject:
    """A2: toolcall.arguments_is_object oracle."""

    def test_pass_int_args(self):
        tc = _make_tool_call(name="add", arguments={"a": 2, "b": 3})
        r = _oracle_arguments_is_object(_make_result(tool_calls=[tc]))
        assert r.status == TestStatus.PASS

    def test_fail_no_tool_call(self):
        r = _oracle_arguments_is_object(_make_result(tool_calls=[]))
        assert r.status == TestStatus.FAIL

    def test_fail_wrong_name(self):
        tc = _make_tool_call(name="echo_text", arguments={"text": "hi"})
        r = _oracle_arguments_is_object(_make_result(tool_calls=[tc]))
        assert r.status == TestStatus.FAIL

    def test_fail_string_args(self):
        tc = _make_tool_call(name="add", arguments={"a": "2", "b": "3"})
        r = _oracle_arguments_is_object(_make_result(tool_calls=[tc]))
        assert r.status == TestStatus.FAIL
        assert "strings" in r.reason

    def test_warn_float_args(self):
        tc = _make_tool_call(name="add", arguments={"a": 2.0, "b": 3.0})
        r = _oracle_arguments_is_object(_make_result(tool_calls=[tc]))
        assert r.status == TestStatus.WARN
        assert "floats" in r.reason

    def test_fail_missing_key(self):
        tc = _make_tool_call(name="add", arguments={"a": 2})
        r = _oracle_arguments_is_object(_make_result(tool_calls=[tc]))
        assert r.status == TestStatus.FAIL
        assert "'b'" in r.reason

    def test_fail_parse_error(self):
        tc = _make_tool_call(
            name="add", arguments=None,
            arguments_raw="{", arguments_error="Invalid JSON",
        )
        r = _oracle_arguments_is_object(_make_result(tool_calls=[tc]))
        assert r.status == TestStatus.FAIL


class TestOracleNoArgs:
    """A3: toolcall.no_args oracle."""

    def test_pass_empty_dict(self):
        tc = _make_tool_call(name="no_args", arguments={})
        r = _oracle_no_args(_make_result(tool_calls=[tc]))
        assert r.status == TestStatus.PASS

    def test_fail_no_tool_call(self):
        r = _oracle_no_args(_make_result(tool_calls=[]))
        assert r.status == TestStatus.FAIL

    def test_fail_wrong_name(self):
        tc = _make_tool_call(name="echo_text", arguments={"text": "hi"})
        r = _oracle_no_args(_make_result(tool_calls=[tc]))
        assert r.status == TestStatus.FAIL

    def test_fail_parse_error(self):
        tc = _make_tool_call(
            name="no_args", arguments=None,
            arguments_raw="null", arguments_error="Arguments must be an object",
        )
        r = _oracle_no_args(_make_result(tool_calls=[tc]))
        assert r.status == TestStatus.FAIL


# ---------------------------------------------------------------------------
# Group B: Finish reason oracles
# ---------------------------------------------------------------------------


class TestOracleFinishReasonToolCalls:
    """B1: finish_reason.tool_calls oracle."""

    def test_pass_tool_calls_reason(self):
        tc = _make_tool_call()
        r = _oracle_finish_reason_tool_calls(
            _make_result(tool_calls=[tc], finish_reason=FinishReason.TOOL_CALLS)
        )
        assert r.status == TestStatus.PASS

    def test_warn_stop_with_tool_calls(self):
        tc = _make_tool_call()
        r = _oracle_finish_reason_tool_calls(
            _make_result(
                tool_calls=[tc],
                finish_reason=FinishReason.STOP,
                finish_reason_raw="stop",
            )
        )
        assert r.status == TestStatus.WARN

    def test_fail_no_tool_calls(self):
        r = _oracle_finish_reason_tool_calls(
            _make_result(tool_calls=[], finish_reason=FinishReason.STOP)
        )
        assert r.status == TestStatus.FAIL


class TestOracleFinishReasonStop:
    """B2: finish_reason.stop_no_tool_calls oracle."""

    def test_pass_stop_no_tools(self):
        r = _oracle_finish_reason_stop(
            _make_result(
                content="OK",
                finish_reason=FinishReason.STOP,
                finish_reason_raw="stop",
            )
        )
        assert r.status == TestStatus.PASS

    def test_warn_tool_calls_unexpected(self):
        tc = _make_tool_call()
        r = _oracle_finish_reason_stop(
            _make_result(tool_calls=[tc], finish_reason=FinishReason.TOOL_CALLS)
        )
        assert r.status == TestStatus.WARN

    def test_warn_length_reason(self):
        r = _oracle_finish_reason_stop(
            _make_result(
                content="OK",
                finish_reason=FinishReason.LENGTH,
                finish_reason_raw="length",
            )
        )
        assert r.status == TestStatus.WARN

    def test_warn_unknown_reason(self):
        r = _oracle_finish_reason_stop(
            _make_result(
                content="OK",
                finish_reason=FinishReason.ERROR,
                finish_reason_raw="content_filter",
            )
        )
        assert r.status == TestStatus.WARN


class TestOracleFinishReasonLength:
    """B3: finish_reason.length oracle."""

    def test_pass_length(self):
        r = _oracle_finish_reason_length(
            _make_result(
                content="T",
                finish_reason=FinishReason.LENGTH,
                finish_reason_raw="length",
            )
        )
        assert r.status == TestStatus.PASS

    def test_warn_stop_instead(self):
        r = _oracle_finish_reason_length(
            _make_result(
                content="T",
                finish_reason=FinishReason.STOP,
                finish_reason_raw="stop",
            )
        )
        assert r.status == TestStatus.WARN


# ---------------------------------------------------------------------------
# Group C: Streaming oracle
# ---------------------------------------------------------------------------


class TestOracleStreamingToolCalls:
    """C1: streaming.tool_calls_buffered oracle."""

    def test_pass_tool_call_intact(self):
        tc = _make_tool_call(name="echo_text", arguments={"text": "hello"})
        r = _oracle_streaming_tool_calls(_make_result(tool_calls=[tc]))
        assert r.status == TestStatus.PASS

    def test_fail_no_tool_calls(self):
        r = _oracle_streaming_tool_calls(_make_result(tool_calls=[]))
        assert r.status == TestStatus.FAIL
        assert "lost tool calls" in r.reason

    def test_fail_wrong_name(self):
        tc = _make_tool_call(name="add", arguments={"a": 1, "b": 2})
        r = _oracle_streaming_tool_calls(_make_result(tool_calls=[tc]))
        assert r.status == TestStatus.FAIL

    def test_fail_parse_error(self):
        tc = _make_tool_call(
            name="echo_text", arguments=None,
            arguments_raw="{bad", arguments_error="Invalid JSON",
        )
        r = _oracle_streaming_tool_calls(_make_result(tool_calls=[tc]))
        assert r.status == TestStatus.FAIL


# ---------------------------------------------------------------------------
# Trial aggregation
# ---------------------------------------------------------------------------


class TestAggregateTrials:
    """Trial aggregation logic."""

    def test_single_pass(self):
        r = _aggregate_trials("test", [CaseResult("test", TestStatus.PASS, "ok")])
        assert r.status == TestStatus.PASS

    def test_single_fail(self):
        r = _aggregate_trials("test", [CaseResult("test", TestStatus.FAIL, "bad")])
        assert r.status == TestStatus.FAIL

    def test_all_pass(self):
        results = [CaseResult("test", TestStatus.PASS, "ok") for _ in range(3)]
        r = _aggregate_trials("test", results)
        assert r.status == TestStatus.PASS
        assert "3/3" in r.reason

    def test_any_fail_means_fail(self):
        results = [
            CaseResult("test", TestStatus.PASS, "ok"),
            CaseResult("test", TestStatus.FAIL, "bad"),
            CaseResult("test", TestStatus.PASS, "ok"),
        ]
        r = _aggregate_trials("test", results)
        assert r.status == TestStatus.FAIL
        assert "1/3" in r.reason

    def test_warn_no_fail_means_warn(self):
        results = [
            CaseResult("test", TestStatus.PASS, "ok"),
            CaseResult("test", TestStatus.WARN, "hmm"),
        ]
        r = _aggregate_trials("test", results)
        assert r.status == TestStatus.WARN

    def test_empty_means_fail(self):
        r = _aggregate_trials("test", [])
        assert r.status == TestStatus.FAIL


# ---------------------------------------------------------------------------
# Test battery
# ---------------------------------------------------------------------------


class TestBattery:
    """build_test_battery()."""

    def test_default_battery_has_6_tests(self):
        battery = build_test_battery(stream=False)
        assert len(battery) == 6

    def test_stream_adds_one(self):
        battery = build_test_battery(stream=True)
        assert len(battery) == 7
        assert battery[-1].id == "streaming.tool_calls_buffered"

    def test_all_tests_have_oracles(self):
        for test in build_test_battery(stream=True):
            assert callable(test.oracle)

    def test_tool_schemas(self):
        assert len(CONFORMANCE_TOOLS) == 3
        names = {t.name for t in CONFORMANCE_TOOLS}
        assert names == {"echo_text", "add", "no_args"}


# ---------------------------------------------------------------------------
# ValidationReport
# ---------------------------------------------------------------------------


class TestValidationReport:
    """Report computation and serialization."""

    def test_overall_pass(self):
        report = ValidationReport(provider="test", model="m", base_url="u")
        report.tests = [
            CaseResult("a", TestStatus.PASS, "ok"),
            CaseResult("b", TestStatus.PASS, "ok"),
        ]
        report.compute_overall()
        assert report.overall == TestStatus.PASS
        assert report.summary == {"pass": 2, "warn": 0, "fail": 0}

    def test_overall_warn(self):
        report = ValidationReport(provider="test", model="m", base_url="u")
        report.tests = [
            CaseResult("a", TestStatus.PASS, "ok"),
            CaseResult("b", TestStatus.WARN, "hmm"),
        ]
        report.compute_overall()
        assert report.overall == TestStatus.WARN

    def test_overall_fail(self):
        report = ValidationReport(provider="test", model="m", base_url="u")
        report.tests = [
            CaseResult("a", TestStatus.PASS, "ok"),
            CaseResult("b", TestStatus.FAIL, "bad"),
        ]
        report.compute_overall()
        assert report.overall == TestStatus.FAIL

    def test_strict_warn_becomes_fail(self):
        report = ValidationReport(provider="test", model="m", base_url="u")
        report.tests = [
            CaseResult("a", TestStatus.PASS, "ok"),
            CaseResult("b", TestStatus.WARN, "hmm"),
        ]
        report.compute_overall(strict=True)
        assert report.overall == TestStatus.FAIL

    def test_to_json(self):
        report = ValidationReport(provider="test", model="m", base_url="u")
        report.tests = [CaseResult("a", TestStatus.PASS, "ok", {"key": "val"})]
        report.compute_overall()
        import json

        data = json.loads(report.to_json())
        assert data["provider"] == "test"
        assert data["tests"][0]["id"] == "a"
        assert data["tests"][0]["observations"]["key"] == "val"
        assert data["summary"]["pass"] == 1

    def test_to_json_omits_empty_observations(self):
        report = ValidationReport(provider="test", model="m", base_url="u")
        report.tests = [CaseResult("a", TestStatus.PASS, "ok")]
        report.compute_overall()
        import json

        data = json.loads(report.to_json())
        assert "observations" not in data["tests"][0]

    def test_format_text(self):
        report = ValidationReport(provider="ollama", model="qwen", base_url="http://localhost")
        report.tests = [
            CaseResult("toolcall.basic", TestStatus.PASS, "ok"),
            CaseResult("finish_reason.length", TestStatus.WARN, "stop instead"),
        ]
        report.compute_overall()
        text = report.format_text()
        assert "ollama" in text
        assert "qwen" in text
        assert "PASS" in text
        assert "WARN" in text
        assert "Pass: 1" in text
        assert "Warn: 1" in text


# ---------------------------------------------------------------------------
# Integration: validate_provider with mock
# ---------------------------------------------------------------------------


class TestValidateProvider:
    """Full harness run with mocked provider."""

    @pytest.fixture
    def mock_provider(self):
        """Provider that returns correct tool calls for A1/B1, text for B2, truncated for B3."""
        provider = AsyncMock()

        async def _chat(messages, tools=None, model="", temperature=0.0, max_tokens=None, tool_choice=None):
            prompt_text = messages[-1].content if messages else ""

            # A1/B1/C1: echo_text request
            if "echo_text" in prompt_text and "hello" in prompt_text:
                return CompletionResult(
                    content=None,
                    tool_calls=[
                        ToolCall(
                            id="tc_1", name="echo_text",
                            arguments={"text": "hello"},
                            arguments_raw='{"text": "hello"}',
                        )
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                    finish_reason_raw="tool_calls",
                )

            # A2: add request
            if "add" in prompt_text and "a=2" in prompt_text:
                return CompletionResult(
                    content=None,
                    tool_calls=[
                        ToolCall(
                            id="tc_2", name="add",
                            arguments={"a": 2, "b": 3},
                            arguments_raw='{"a": 2, "b": 3}',
                        )
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                    finish_reason_raw="tool_calls",
                )

            # A3: no_args request
            if "no_args" in prompt_text:
                return CompletionResult(
                    content=None,
                    tool_calls=[
                        ToolCall(
                            id="tc_3", name="no_args",
                            arguments={},
                            arguments_raw="{}",
                        )
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                    finish_reason_raw="tool_calls",
                )

            # B2: "Respond with exactly the word OK"
            if "OK" in prompt_text and "Do not call" in prompt_text:
                return CompletionResult(
                    content="OK",
                    tool_calls=[],
                    finish_reason=FinishReason.STOP,
                    finish_reason_raw="stop",
                )

            # B3: max_tokens=1 → LENGTH
            if max_tokens == 1:
                return CompletionResult(
                    content="T",
                    tool_calls=[],
                    finish_reason=FinishReason.LENGTH,
                    finish_reason_raw="length",
                )

            # Fallback
            return CompletionResult(content="unknown", tool_calls=[])

        provider.chat_completion = _chat
        provider.close = AsyncMock()
        return provider

    @pytest.mark.asyncio
    async def test_all_pass(self, mock_provider):
        report = await validate_provider(
            provider=mock_provider,
            model="test-model",
            provider_name="mock",
            base_url="http://mock",
        )
        assert report.overall == TestStatus.PASS
        assert report.summary["pass"] == 6
        assert report.summary["fail"] == 0
        assert report.summary["warn"] == 0

    @pytest.mark.asyncio
    async def test_strict_mode(self, mock_provider):
        """Even with all PASS, strict mode should still PASS."""
        report = await validate_provider(
            provider=mock_provider,
            model="test-model",
            provider_name="mock",
            base_url="http://mock",
            strict=True,
        )
        assert report.overall == TestStatus.PASS

    @pytest.mark.asyncio
    async def test_multiple_trials(self, mock_provider):
        report = await validate_provider(
            provider=mock_provider,
            model="test-model",
            provider_name="mock",
            base_url="http://mock",
            trials=3,
        )
        assert report.overall == TestStatus.PASS
        # Each test should mention trials in reason
        for t in report.tests:
            assert "3/3" in t.reason

    @pytest.mark.asyncio
    async def test_provider_error_is_fail(self):
        """Provider that raises on every call → all FAIL."""
        provider = AsyncMock()
        provider.chat_completion = AsyncMock(side_effect=ConnectionError("refused"))
        provider.close = AsyncMock()

        report = await validate_provider(
            provider=provider,
            model="broken",
            provider_name="broken",
            base_url="http://broken",
        )
        assert report.overall == TestStatus.FAIL
        assert all(t.status == TestStatus.FAIL for t in report.tests)
        assert all("ConnectionError" in t.reason for t in report.tests)

    @pytest.mark.asyncio
    async def test_warn_propagates(self):
        """Provider with float args → A2 WARN."""
        provider = AsyncMock()

        async def _chat(messages, **kwargs):
            prompt_text = messages[-1].content if messages else ""

            if "add" in prompt_text:
                return CompletionResult(
                    content=None,
                    tool_calls=[
                        ToolCall(
                            id="tc_2", name="add",
                            arguments={"a": 2.0, "b": 3.0},
                            arguments_raw='{"a": 2.0, "b": 3.0}',
                        )
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                    finish_reason_raw="tool_calls",
                )

            if "echo_text" in prompt_text:
                return CompletionResult(
                    content=None,
                    tool_calls=[
                        ToolCall(
                            id="tc_1", name="echo_text",
                            arguments={"text": "hello"},
                            arguments_raw='{"text": "hello"}',
                        )
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                    finish_reason_raw="tool_calls",
                )

            if "no_args" in prompt_text:
                return CompletionResult(
                    content=None,
                    tool_calls=[
                        ToolCall(
                            id="tc_3", name="no_args",
                            arguments={},
                            arguments_raw="{}",
                        )
                    ],
                    finish_reason=FinishReason.TOOL_CALLS,
                    finish_reason_raw="tool_calls",
                )

            if "OK" in prompt_text:
                return CompletionResult(content="OK", finish_reason=FinishReason.STOP, finish_reason_raw="stop")

            if kwargs.get("max_tokens") == 1:
                return CompletionResult(content="T", finish_reason=FinishReason.LENGTH, finish_reason_raw="length")

            return CompletionResult(content="?")

        provider.chat_completion = _chat
        provider.close = AsyncMock()

        report = await validate_provider(
            provider=provider,
            model="test",
            provider_name="test",
            base_url="http://test",
        )
        assert report.overall == TestStatus.WARN
        assert report.summary["warn"] == 1
        assert report.summary["pass"] == 5

    @pytest.mark.asyncio
    async def test_report_json_stable(self, mock_provider):
        report = await validate_provider(
            provider=mock_provider,
            model="test-model",
            provider_name="mock",
            base_url="http://mock",
        )
        import json

        data = json.loads(report.to_json())
        assert data["provider"] == "mock"
        assert data["model"] == "test-model"
        assert len(data["tests"]) == 6
        assert data["summary"]["pass"] == 6

    @pytest.mark.asyncio
    async def test_streaming_test_included(self, mock_provider):
        report = await validate_provider(
            provider=mock_provider,
            model="test-model",
            provider_name="mock",
            base_url="http://mock",
            stream=True,
        )
        assert len(report.tests) == 7
        streaming_test = report.tests[-1]
        assert streaming_test.id == "streaming.tool_calls_buffered"
        assert streaming_test.status == TestStatus.PASS
