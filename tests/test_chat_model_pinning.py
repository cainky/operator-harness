"""An MCP client may only use the model(s) the server operator configured.

Otherwise a client could choose a paid provider that picks up an API key from
the server's environment, or send the operator's --api-key to another vendor.
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from starlette.testclient import TestClient

from operator_core.chat.errors import ChatError
from operator_core.chat.runtime import ChatRuntime
from operator_core.mcp.server import MCPServer
from operator_core.provider import CompletionResult, FinishReason


def _fake_provider():
    prov = MagicMock()
    result = CompletionResult(content="hi", usage=None, finish_reason=FinishReason.STOP, tool_calls=[])
    prov.chat_completion = AsyncMock(return_value=result)
    return prov


@pytest.fixture
def factory():
    with patch("operator_core.chat.runtime.create_provider") as cp:
        cp.side_effect = lambda model, **kw: (_fake_provider(), model.split("/")[-1])
        yield cp


@pytest.mark.parametrize("provider,model", [
    ("openai", "gpt-4o"),
    ("anthropic", "claude-3-opus"),
    (None, "gpt-4o"),
    ("openai", None),
])
def test_client_cannot_pick_another_model(factory, provider, model):
    rt = ChatRuntime(default_provider="ollama/qwen2.5:7b", api_key="sk-operator")
    with pytest.raises(ChatError) as exc:
        asyncio.run(rt.ask("hi", provider=provider, model=model))
    assert exc.value.code == "MODEL_NOT_ALLOWED"
    factory.assert_not_called()  # no client built, so no key read or sent anywhere


def test_default_model_works(factory):
    rt = ChatRuntime(default_provider="ollama/qwen2.5:7b")
    asyncio.run(rt.ask("hi"))
    asyncio.run(rt.ask("hi", provider="ollama", model="qwen2.5:7b"))  # same spec, spelled out
    assert {c.kwargs["model"] for c in factory.call_args_list} == {"ollama/qwen2.5:7b"}


def test_operator_listed_models_allowed(factory):
    rt = ChatRuntime(default_provider="ollama/qwen2.5:7b", allowed_models=["openai/gpt-4o-mini"])
    asyncio.run(rt.ask("hi", provider="openai", model="gpt-4o-mini"))
    with pytest.raises(ChatError):
        asyncio.run(rt.ask("hi", provider="openai", model="gpt-4o"))
    assert rt.get_status()["allowed_models"] == ["ollama/qwen2.5:7b", "openai/gpt-4o-mini"]


def test_mcp_ask_model_refuses_unlisted_model(factory):
    rt = ChatRuntime(default_provider="ollama/qwen2.5:7b")
    c = TestClient(MCPServer(runtime=rt).create_app())
    r = c.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {
        "name": "ask_model",
        "arguments": {"prompt": "hi", "provider": "openai", "model": "o1-pro"}}})
    body = r.json()
    text = str(body)
    assert "MODEL_NOT_ALLOWED" in text or "not allowed" in text
    factory.assert_not_called()


def test_cli_passes_allow_model(monkeypatch):
    from typer.testing import CliRunner

    from operator_core.cli import app

    monkeypatch.delenv("OPERATOR_HARNESS_MCP_TOKEN", raising=False)
    with patch("uvicorn.run") as run:
        result = CliRunner().invoke(app, ["mcp-serve", "--model", "ollama/a",
                                          "--allow-model", "openai/gpt-4o-mini"])
    assert result.exit_code == 0, result.output
    server_app = run.call_args.args[0]
    c = TestClient(server_app, base_url="http://127.0.0.1:8741")
    r = c.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                             "params": {"name": "model_status", "arguments": {}}})
    assert "openai/gpt-4o-mini" in r.text


@pytest.mark.parametrize("provider,model", [
    (None, "qwen2.5:7b"), ("ollama", None), ("ollama", "qwen2.5:7b"), (None, None),
])
def test_partial_names_for_the_default_model_are_accepted(factory, provider, model):
    rt = ChatRuntime(default_provider="ollama/qwen2.5:7b")
    asyncio.run(rt.ask("hi", provider=provider, model=model))
    assert {c.kwargs["model"] for c in factory.call_args_list} == {"ollama/qwen2.5:7b"}
