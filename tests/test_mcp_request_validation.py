"""Reject malformed MCP requests before a tool can perform side effects."""

import logging
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from starlette.testclient import TestClient

from operator_core.mcp.server import MCPServer


@pytest.fixture
def probe():
    server = MCPServer(sandbox=MagicMock())
    handler = AsyncMock(return_value={"content": [{"type": "text", "text": "done"}]})
    server._sandbox_handlers = {"probe": handler}
    return TestClient(server.create_app(), raise_server_exceptions=False), handler


def post_raw(client, body):
    return client.post("/mcp", content=body, headers={"Content-Type": "application/json"})


@pytest.mark.parametrize("method", ["initialize", "ping", "tools/list"])
def test_known_notifications_do_not_return_jsonrpc_responses(probe, method):
    client, _ = probe
    response = client.post("/mcp", json={"jsonrpc": "2.0", "method": method})
    assert response.status_code == 204
    assert response.content == b""


def test_tool_notification_runs_without_a_response(probe):
    client, handler = probe
    response = client.post("/mcp", json={
        "jsonrpc": "2.0", "method": "tools/call", "params": {"name": "probe"},
    })
    assert response.status_code == 204
    handler.assert_awaited_once()


def test_null_id_is_a_request_not_a_notification(probe):
    client, _ = probe
    response = client.post("/mcp", json={"jsonrpc": "2.0", "id": None, "method": "ping"})
    assert response.status_code == 200
    assert response.json()["id"] is None


def test_invalid_notification_params_do_not_run_or_respond(probe):
    client, handler = probe
    response = client.post("/mcp", json={
        "jsonrpc": "2.0", "method": "tools/call", "params": [],
    })
    assert response.status_code == 204
    handler.assert_not_awaited()


@pytest.mark.parametrize("raw_id", ["NaN", "Infinity", "-Infinity", "1e999", '"\\ud800"'])
def test_unrepresentable_id_never_executes_tool(probe, raw_id):
    client, handler = probe
    response = post_raw(
        client,
        '{"jsonrpc":"2.0","id":' + raw_id
        + ',"method":"tools/call","params":{"name":"probe"}}',
    )
    handler.assert_not_awaited()
    assert response.status_code == 200
    assert response.json()["error"]["code"] == -32700
    assert response.json()["id"] is None


@pytest.mark.parametrize("request_id", [True, False, {}, [], {"nested": 1}])
def test_invalid_id_type_never_executes_tool(probe, request_id):
    client, handler = probe
    response = client.post("/mcp", json={
        "jsonrpc": "2.0", "id": request_id, "method": "tools/call",
        "params": {"name": "probe"},
    })
    handler.assert_not_awaited()
    assert response.status_code == 200
    assert response.json()["error"]["code"] == -32600
    assert response.json()["id"] is None


@pytest.mark.parametrize("version", [None, "1.0", 2, True])
def test_invalid_version_never_executes_tool(probe, version):
    client, handler = probe
    response = client.post("/mcp", json={
        "jsonrpc": version, "id": 1, "method": "tools/call",
        "params": {"name": "probe"},
    })
    handler.assert_not_awaited()
    assert response.json()["error"]["code"] == -32600


@pytest.mark.parametrize("method", [None, 1, [], {}])
def test_invalid_method_returns_protocol_error(probe, method):
    client, handler = probe
    response = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": method})
    handler.assert_not_awaited()
    assert response.json()["error"]["code"] == -32600


@pytest.mark.parametrize("raw_value", ['"\\ud800"', '{"\\udfff":1}', "NaN", "1e999"])
def test_invalid_nested_argument_never_executes_tool(probe, raw_value):
    client, handler = probe
    response = post_raw(
        client,
        '{"jsonrpc":"2.0","id":1,"method":"tools/call",'
        '"params":{"name":"probe","arguments":{"value":' + raw_value + '}}}',
    )
    handler.assert_not_awaited()
    assert response.json()["error"]["code"] == -32700


def test_oversized_integer_returns_parse_error(probe):
    client, handler = probe
    response = post_raw(client, '{"jsonrpc":"2.0","id":' + '1' * 5000 + ',"method":"ping"}')
    handler.assert_not_awaited()
    assert response.status_code == 200
    assert response.json()["error"]["code"] == -32700


@pytest.mark.parametrize("raw_id", ['"request-1"', '"\\ud83d\\ude00"', "1", "1.5", "null"])
def test_valid_ids_still_dispatch(probe, raw_id):
    client, handler = probe
    response = post_raw(
        client,
        '{"jsonrpc":"2.0","id":' + raw_id
        + ',"method":"tools/call","params":{"name":"probe"}}',
    )
    assert response.status_code == 200
    assert "result" in response.json()
    handler.assert_awaited_once()


def test_request_id_cannot_forge_or_inflate_log_entry(probe, caplog):
    client, _ = probe
    caplog.set_level(logging.INFO, logger="operator_core.mcp.server")
    request_id = "forged\nentry " + ("x" * 500)
    method = "forged\nmethod " + ("y" * 500)

    response = client.post("/mcp", json={
        "jsonrpc": "2.0", "id": request_id, "method": method,
    })

    assert response.status_code == 200
    request_log = next(
        record.getMessage()
        for record in caplog.records
        if record.name == "operator_core.mcp.server"
        and record.getMessage().startswith("MCP request:")
    )
    assert "\n" not in request_log
    assert len(request_log) < 400
    assert response.json()["error"]["code"] == -32601
    assert len(response.json()["error"]["message"]) < 150


def test_unknown_tool_error_does_not_echo_large_untrusted_name(probe):
    client, handler = probe
    response = client.post("/mcp", json={
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": "z" * 500},
    })

    assert response.status_code == 200
    assert response.json()["error"]["code"] == -32602
    assert len(response.json()["error"]["message"]) < 150
    handler.assert_not_awaited()


def test_unexpected_tool_exception_details_are_not_logged_or_returned(probe, caplog):
    client, handler = probe
    secret = "credential=do-not-log-this"
    handler.side_effect = RuntimeError(secret)
    caplog.set_level(logging.ERROR, logger="operator_core.mcp.server")

    response = client.post("/mcp", json={
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": "probe", "arguments": {}},
    })

    assert response.status_code == 200
    result = response.json()["result"]
    assert result["isError"] is True
    assert "RuntimeError" in result["content"][0]["text"]
    assert secret not in result["content"][0]["text"]
    assert secret not in caplog.text


@pytest.mark.parametrize("raw_id", ["NaN", "1e999", '"\\ud800"', "{}"])
def test_invalid_write_request_leaves_workspace_unchanged(tmp_path, raw_id):
    from operator_core.mcp.sandbox import SandboxManager

    # File operations run on the host. Only container startup is mocked.
    with patch("operator_core.mcp.sandbox.DockerRunner"):
        sandbox = SandboxManager(workspace=tmp_path / "workspace")
    sandbox._runner._container_id = None
    client = TestClient(MCPServer(sandbox=sandbox).create_app(), raise_server_exceptions=False)
    body = (
        '{"jsonrpc":"2.0","id":' + raw_id
        + ',"method":"tools/call","params":{"name":"sandbox_write",'
        '"arguments":{"path":"result.txt","content":"written"}}}'
    )
    response = post_raw(client, body)
    assert "error" in response.json()
    assert not (sandbox.workspace / "result.txt").exists()

    # The same file operation with a valid ID must still work.
    response = post_raw(client, body.replace('"id":' + raw_id, '"id":1'))
    assert not response.json()["result"].get("isError")
    assert (sandbox.workspace / "result.txt").read_text() == "written"
