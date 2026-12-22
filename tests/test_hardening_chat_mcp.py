"""Regression tests for bugs found in a review of the MCP server, chat runtime and providers."""

from __future__ import annotations

import asyncio
import json
import time
from unittest.mock import AsyncMock

import pytest
from starlette.testclient import TestClient

from operator_core.chat.budgets import BudgetPolicy, ProviderBudget
from operator_core.chat.context import prune_messages
from operator_core.chat.errors import BudgetExceededError, ChatError, ContextOverflowError
from operator_core.chat.runtime import ChatRuntime
from operator_core.mcp.server import MCPServer
from operator_core.provider import (
    CompletionResult,
    FinishReason,
    Message,
    Usage,
    normalize_provider_key,
    parse_tool_calls,
)
from operator_core.provider.factory import create_provider
from operator_core.provider.openai_compat import OpenAICompatProvider
from operator_core.provider.text_tool_fallback import parse_tool_call_from_text


def _provider(content="ok", usage=None, delay=0.0):
    prov = AsyncMock()

    async def chat_completion(**kwargs):
        if delay:
            await asyncio.sleep(delay)
        return CompletionResult(content=content, finish_reason=FinishReason.STOP, usage=usage)

    prov.chat_completion = AsyncMock(side_effect=chat_completion)
    prov.close = AsyncMock()
    return prov


def _runtime(cap=5000, **kw):
    rt = ChatRuntime(
        budget_policy=BudgetPolicy(provider_budgets={
            "ollama": ProviderBudget(max_total_tokens=cap, warn_at_tokens=cap),
        }), **kw)
    return rt


class TestMcpServerEnvelope:
    def _client(self, token="tok"):
        rt = AsyncMock()
        return TestClient(MCPServer(runtime=rt, bearer_token=token).create_app(),
                          raise_server_exceptions=False), {"Authorization": f"Bearer {token}",
                                                           "Content-Type": "application/json"}

    def test_empty_bearer_token_rejected_at_construction(self):
        for bad in ("", "   "):
            with pytest.raises(ValueError):
                MCPServer(runtime=AsyncMock(), bearer_token=bad)

    @pytest.mark.parametrize("body", [
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": []},
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": None},
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": ["x"]}},
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
         "params": {"name": "ask_model", "arguments": [1]}},
    ])
    def test_malformed_params_get_jsonrpc_error_not_500(self, body):
        c, h = self._client()
        r = c.post("/mcp", json=body, headers=h)
        assert r.status_code == 200 and r.json()["error"]["code"] == -32602

    def test_deeply_nested_body_is_a_parse_error_not_500(self):
        c, h = self._client()
        r = c.post("/mcp", content=b"[" * 100_000, headers=h)
        assert r.status_code == 200 and r.json()["error"]["code"] == -32700

    def test_oversized_chunked_body_rejected(self):
        c, h = self._client()

        def gen():
            for _ in range(20):
                yield b" " * 100_000
        r = c.post("/mcp", content=gen(), headers=h)
        assert r.status_code == 413

    def test_internal_errors_do_not_leak_details(self):
        rt = AsyncMock()
        rt.ask = AsyncMock(side_effect=RuntimeError("secret path C:/Users/x/.env"))
        c = TestClient(MCPServer(runtime=rt).create_app())
        r = c.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                 "params": {"name": "ask_model", "arguments": {"prompt": "hi"}}})
        assert "secret path" not in json.dumps(r.json())

    def test_provider_error_does_not_leak_through_mcp(self):
        rt = _runtime()
        provider = _provider()
        provider.chat_completion.side_effect = RuntimeError("private-provider-credential")
        rt._providers["ollama/qwen2.5-coder:14b"] = (provider, "qwen2.5-coder:14b")
        c = TestClient(MCPServer(runtime=rt).create_app())
        r = c.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                 "params": {"name": "ask_model", "arguments": {"prompt": "hi"}}})
        payload = r.json()
        assert payload["result"]["isError"]
        assert payload["result"]["metadata"]["error_code"] == "PROVIDER_ERROR"
        assert "private-provider-credential" not in json.dumps(payload)


class TestChatBudgets:
    async def test_negative_or_non_int_max_tokens_rejected(self):
        rt = _runtime()
        rt._providers["ollama/qwen2.5-coder:14b"] = (_provider(), "qwen2.5-coder:14b")
        for bad in (-10**9, 0, True, "5", 1.5):
            with pytest.raises(ChatError) as e:
                await rt.ask("hi", max_tokens=bad)
            assert e.value.code == "INVALID_ARGS"

    async def test_concurrent_asks_cannot_all_pass_the_provider_cap(self):
        rt = _runtime(cap=5000)
        rt._providers["ollama/qwen2.5-coder:14b"] = (
            _provider(usage=Usage(prompt_tokens=10, completion_tokens=10, total_tokens=20),
                      delay=0.2), "qwen2.5-coder:14b")
        results = await asyncio.gather(
            *[rt.ask("hello", session_id=f"s{i}", max_tokens=1000) for i in range(10)],
            return_exceptions=True,
        )
        ok = [r for r in results if not isinstance(r, Exception)]
        denied = [r for r in results if isinstance(r, BudgetExceededError)]
        assert denied and len(ok) < 10  # planned tokens were reserved while in flight
        assert rt._budget._reserved_tokens.get("ollama", 0) == 0  # all released

    async def test_reservation_released_when_provider_fails(self):
        rt = _runtime()
        bad = AsyncMock()
        bad.chat_completion = AsyncMock(side_effect=RuntimeError("boom"))
        rt._providers["ollama/qwen2.5-coder:14b"] = (bad, "qwen2.5-coder:14b")
        with pytest.raises(ChatError):
            await rt.ask("hi")
        assert rt._budget._reserved_tokens.get("ollama", 0) == 0


class TestProviderRouting:
    @pytest.mark.parametrize("spec,key,cls_name", [
        ("claude-3-5-sonnet", "anthropic", "AnthropicProvider"),
        ("claude/x", "anthropic", "AnthropicProvider"),
        (" anthropic/x", "anthropic", "AnthropicProvider"),
        ("qwen2.5-coder:14b", "ollama", "OpenAICompatProvider"),
    ])
    def test_budget_key_matches_routed_provider(self, spec, key, cls_name):
        provider, _ = create_provider(spec)
        assert normalize_provider_key(spec) == key
        assert type(provider).__name__ == cls_name
        assert cls_name != "OpenAICompatProvider" or isinstance(provider, OpenAICompatProvider)


class TestContextPruning:
    def test_never_silently_drops_the_users_prompt(self):
        msgs = [Message(role="system", content="s"), Message(role="user", content="x" * 10_000)]
        with pytest.raises(ContextOverflowError):
            prune_messages(msgs, max_messages=20, max_tokens=100)

    def test_drops_old_turns_but_keeps_newest(self):
        msgs = [Message(role="user", content="old " * 400), Message(role="assistant", content="a"),
                Message(role="user", content="new")]
        out = prune_messages(msgs, max_messages=20, max_tokens=50)
        assert out[-1].content == "new"

    def test_zero_max_messages_rejected(self):
        with pytest.raises(ValueError):
            prune_messages([Message(role="user", content="hi")], max_messages=0)


class TestParsers:
    def test_deeply_nested_arguments_do_not_crash(self):
        calls = parse_tool_calls([{"id": "1", "function": {"name": "x", "arguments": "[" * 100_000}}])
        assert calls[0].arguments is None and calls[0].arguments_error

    def test_malformed_function_field_does_not_crash(self):
        calls = parse_tool_calls([{"function": "oops"}, "junk", 5])
        assert len(calls) == 3
        assert all(call.arguments is None and call.arguments_error for call in calls)

    def test_unterminated_fences_are_not_quadratic(self):
        text = "```json\n{" * 8000
        t0 = time.perf_counter()
        parse_tool_call_from_text(text)
        assert time.perf_counter() - t0 < 3.0


class TestProviderCacheBound:
    async def test_distinct_model_specs_are_capped(self):
        from operator_core.chat.runtime import MAX_CACHED_PROVIDERS

        rt = ChatRuntime()
        for i in range(MAX_CACHED_PROVIDERS):
            rt._get_provider(f"ollama/model-{i}")
        with pytest.raises(ChatError) as e:
            rt._get_provider("ollama/one-too-many")
        assert e.value.code == "TOO_MANY_PROVIDERS"
        rt._get_provider("ollama/model-0")  # already cached specs keep working
        await rt.close()
