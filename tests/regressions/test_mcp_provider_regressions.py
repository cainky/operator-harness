"""Regression tests for bugs found in a review of the MCP server and providers."""

from __future__ import annotations

import json
import time
from unittest.mock import AsyncMock, MagicMock

import pytest
from starlette.testclient import TestClient

from operator_core.mcp.server import MCPServer
from operator_core.provider import parse_tool_calls
from operator_core.provider.factory import create_provider
from operator_core.provider.openai_compat import OpenAICompatProvider
from operator_core.provider.text_tool_fallback import parse_tool_call_from_text


class TestMcpServerEnvelope:
    def _client(self, token="tok"):
        return TestClient(MCPServer(sandbox=MagicMock(), bearer_token=token).create_app(),
                          raise_server_exceptions=False), {"Authorization": f"Bearer {token}",
                                                           "Content-Type": "application/json"}

    def test_empty_bearer_token_rejected_at_construction(self):
        for bad in ("", "   "):
            with pytest.raises(ValueError):
                MCPServer(sandbox=MagicMock(), bearer_token=bad)

    @pytest.mark.parametrize("body", [
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": []},
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": None},
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": ["x"]}},
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
         "params": {"name": "sandbox_exec", "arguments": [1]}},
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
        server = MCPServer(sandbox=MagicMock())
        server._sandbox_handlers = {
            "sandbox_exec": AsyncMock(side_effect=RuntimeError("secret path C:/Users/x/.env"))
        }
        c = TestClient(server.create_app())
        r = c.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                 "params": {"name": "sandbox_exec", "arguments": {"command": "true"}}})
        assert r.status_code == 200
        assert r.json()["result"]["isError"]
        assert "secret path" not in json.dumps(r.json())


class TestProviderRouting:
    @pytest.mark.parametrize("spec,cls_name", [
        ("claude-3-5-sonnet", "AnthropicProvider"),
        ("claude/x", "AnthropicProvider"),
        (" anthropic/x", "AnthropicProvider"),
        ("qwen2.5-coder:14b", "OllamaProvider"),
        ("ollama/x", "OllamaProvider"),
        ("vllm/x", "OpenAICompatProvider"),
    ])
    def test_spec_routes_to_expected_provider(self, spec, cls_name):
        provider, _ = create_provider(spec)
        assert type(provider).__name__ == cls_name


    def test_model_without_a_provider_on_another_server_is_openai_compatible(self):
        provider, _ = create_provider("m", base_url="http://box:8000")
        assert type(provider) is OpenAICompatProvider

    @pytest.mark.parametrize("spec,url", [
        ("together/x", "https://api.together.xyz"), ("ollama/x", "http://localhost:11434"),
        ("x", "http://localhost:11434"), ("vllm/x", "http://localhost:11434"),
    ])
    def test_named_provider_is_reached_at_its_own_address(self, spec, url):
        assert create_provider(spec)[0].base_url == url
        assert create_provider(spec, base_url="http://box:1/")[0].base_url == "http://box:1"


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
