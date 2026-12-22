"""A web page must not be able to drive a local MCP server.

Browsers can POST cross-origin with a text/plain body and no preflight, and DNS
rebinding lets a page reach 127.0.0.1 under its own domain name. The server must
refuse such requests before any tool runs, and the CLI must never expose an
unauthenticated server beyond loopback.
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from starlette.testclient import TestClient
from typer.testing import CliRunner

from operator_core.cli import app
from operator_core.mcp.server import LOOPBACK_HOSTS, MCPServer, _host_name

CALL = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": "sandbox_list", "arguments": {"path": "."}}}


def _handler():
    """A tool handler that records whether any tool actually ran."""
    return AsyncMock(return_value={"content": [{"type": "text", "text": "ok"}]})


def _server(handler, **kw):
    server = MCPServer(sandbox=MagicMock(), **kw)
    server._sandbox_handlers = {"sandbox_list": handler}
    return server


def _client(rt, **kw):
    server = _server(rt, **kw)
    return TestClient(server.create_app(), base_url="http://127.0.0.1:8741")


def test_foreign_origin_refused_before_any_tool_runs():
    rt = _handler()
    r = _client(rt).post("/mcp", json=CALL, headers={"Origin": "https://evil.example"})
    assert r.status_code == 403
    rt.assert_not_called()


def test_browser_denials_are_also_rate_limited_by_client_ip():
    rt = _handler()
    server = _server(
        rt,
        rate_limit_rps=0.0,
        rate_limit_burst=1,
    )
    client = TestClient(server.create_app(), base_url="http://127.0.0.1:8741")

    first = client.post("/mcp", json=CALL, headers={"Origin": "https://evil.example"})
    second = client.post("/mcp", json=CALL, headers={"Origin": "https://evil.example"})

    assert first.status_code == 403
    assert second.status_code == 429
    rt.assert_not_called()


def test_text_plain_simple_request_refused():
    # The no-preflight CSRF shape: a form/fetch with text/plain and a JSON body.
    rt = _handler()
    r = _client(rt).post("/mcp", content=json.dumps(CALL),
                         headers={"Content-Type": "text/plain"})
    assert r.status_code == 415
    rt.assert_not_called()


def test_dns_rebinding_host_refused():
    rt = _handler()
    c = _client(rt, allowed_hosts=LOOPBACK_HOSTS)
    r = c.post("/mcp", json=CALL, headers={"Host": "rebind.evil.example:8741"})
    assert r.status_code == 403
    rt.assert_not_called()


@pytest.mark.parametrize("host", ["127.0.0.1:8741", "localhost:8741", "[::1]:8741", "LOCALHOST"])
def test_loopback_hosts_allowed(host):
    rt = _handler()
    c = _client(rt, allowed_hosts=LOOPBACK_HOSTS)
    r = c.post("/mcp", json=CALL, headers={"Host": host})
    assert r.status_code == 200, r.text
    rt.assert_called_once()


def test_allowed_origin_passes_and_non_browser_clients_unaffected():
    rt = _handler()
    c = _client(rt, allowed_origins={"http://localhost:5173/"})
    assert c.post("/mcp", json=CALL, headers={"Origin": "http://localhost:5173"}).status_code == 200
    assert c.post("/mcp", json=CALL).status_code == 200  # no Origin header: CLI/SDK client
    assert c.post("/mcp", content=json.dumps(CALL),
                  headers={"Content-Type": "application/json; charset=utf-8"}).status_code == 200


def test_host_name_parsing():
    assert _host_name("[::1]:8741") == "::1"
    assert _host_name("LocalHost:1") == "localhost"
    assert _host_name("127.0.0.1") == "127.0.0.1"
    assert _host_name("") == ""
    for malformed in (
        "[localhost]attacker.example",
        "[::1]junk",
        "[::1]:",
        "[::1]:999999",
        "[127.0.0.1]:80",
        "localhost:999999",
        "localhost:999999999999999999999999999",
        "::1",
    ):
        assert _host_name(malformed) == ""


@pytest.mark.parametrize("host", ["[localhost]attacker.example", "[::1]junk"])
def test_malformed_allowlisted_host_is_refused(host):
    rt = _handler()
    c = _client(rt, allowed_hosts=LOOPBACK_HOSTS)
    r = c.post("/mcp", json=CALL, headers={"Host": host})
    assert r.status_code == 403
    rt.assert_not_called()


# --- CLI ---------------------------------------------------------------------

def _serve(args, env=None):
    sandbox = MagicMock()
    sandbox.close.return_value = True
    with (
        patch("uvicorn.run") as run,
        patch("operator_core.mcp.sandbox.SandboxManager", return_value=sandbox),
    ):
        result = CliRunner().invoke(
            app, ["mcp-serve", "--sandbox-workspace", ".", *args], env=env
        )
    return result, run


def test_default_bind_is_loopback(monkeypatch):
    monkeypatch.delenv("OPERATOR_HARNESS_MCP_TOKEN", raising=False)
    result, run = _serve([])
    assert result.exit_code == 0, result.output
    assert run.call_args.kwargs["host"] == "127.0.0.1"


@pytest.mark.parametrize("rate", ["0", "inf", "nan", "-1"])
def test_invalid_cli_rate_limit_fails_before_server_start(monkeypatch, rate):
    monkeypatch.delenv("OPERATOR_HARNESS_MCP_TOKEN", raising=False)
    result, run = _serve(["--rate-limit", rate])

    assert result.exit_code == 1
    assert "finite positive" in result.output
    run.assert_not_called()


@pytest.mark.parametrize("host", ["0.0.0.0", "192.168.1.5", "::", "myhost.lan"])
def test_open_bind_without_token_refused(monkeypatch, host):
    monkeypatch.delenv("OPERATOR_HARNESS_MCP_TOKEN", raising=False)
    result, run = _serve(["--host", host])
    assert result.exit_code == 1
    assert "token is required" in result.output
    run.assert_not_called()


def test_token_from_env_allows_open_bind_and_enables_auth(monkeypatch):
    secret = "env-token-xyz-0123456789abcdef0123"
    monkeypatch.setenv("OPERATOR_HARNESS_MCP_TOKEN", secret)
    result, run = _serve(["--host", "0.0.0.0"])
    assert result.exit_code == 0, result.output
    app_instance = run.call_args.args[0]
    c = TestClient(app_instance)
    assert c.post("/mcp", json=CALL).status_code == 401
    assert secret not in result.output
    assert "plain HTTP" in result.output


@pytest.mark.parametrize("token", ["weak", "x" * 31])
def test_short_token_cannot_expose_open_bind(monkeypatch, token):
    monkeypatch.setenv("OPERATOR_HARNESS_MCP_TOKEN", token)
    result, run = _serve(["--host", "0.0.0.0"])

    assert result.exit_code == 1
    assert "at least 32 bytes" in result.output
    run.assert_not_called()


def test_loopback_without_token_pins_host_header(monkeypatch):
    monkeypatch.delenv("OPERATOR_HARNESS_MCP_TOKEN", raising=False)
    result, run = _serve([])
    c = TestClient(run.call_args.args[0], base_url="http://127.0.0.1:8741")
    r = c.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
               headers={"Host": "rebind.evil.example"})
    assert r.status_code == 403
    r = c.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "ping"})
    assert r.status_code == 200
