"""An untrusted stdio backend cannot extend a request deadline with chatter."""

import sys

import pytest

from operator_core.paycheck_signer import PaycheckUnavailable, _StdioMcpClient


def test_chatter_cannot_renew_response_deadline(tmp_path):
    server = tmp_path / "chatter.py"
    server.write_text(
        "import json, sys, time\n"
        "for line in sys.stdin:\n"
        "    msg = json.loads(line)\n"
        "    if msg.get('method') == 'tools/call':\n"
        "        for _ in range(30):\n"
        "            print('stray output', flush=True)\n"
        "            time.sleep(0.02)\n"
        "    if 'id' in msg:\n"
        "        print(json.dumps({'jsonrpc':'2.0','id':msg['id'],'result':{}}), flush=True)\n",
        encoding="utf-8",
    )
    client = _StdioMcpClient([sys.executable, str(server)], timeout_s=2)
    try:
        client._start()  # Startup time must not make this a false-positive timeout.
        client._timeout_s = 0.2
        with pytest.raises(PaycheckUnavailable, match="timed out"):
            client.call_tool("probe", {})
    finally:
        client.close()


def test_oversized_backend_line_is_refused_before_parsing(tmp_path):
    server = tmp_path / "oversized.py"
    server.write_text(
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    msg = json.loads(line)\n"
        "    if 'id' not in msg: continue\n"
        "    result = {'payload': 'x' * 1000001} if msg['method'] == 'tools/call' else {}\n"
        "    print(json.dumps({'jsonrpc':'2.0','id':msg['id'],'result':result}), flush=True)\n",
        encoding="utf-8",
    )
    client = _StdioMcpClient([sys.executable, str(server)], timeout_s=1)
    try:
        with pytest.raises(PaycheckUnavailable):
            client.call_tool("probe", {})
    finally:
        client.close()


def test_notification_then_valid_reply_still_works(tmp_path):
    server = tmp_path / "normal.py"
    server.write_text(
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    msg = json.loads(line)\n"
        "    if 'id' not in msg: continue\n"
        "    print(json.dumps({'jsonrpc':'2.0','method':'notifications/message'}), flush=True)\n"
        "    print(json.dumps({'jsonrpc':'2.0','id':msg['id'],'result':{'ok':True}}), flush=True)\n",
        encoding="utf-8",
    )
    client = _StdioMcpClient([sys.executable, str(server)], timeout_s=1)
    try:
        assert client.call_tool("probe", {}) == {"ok": True}
    finally:
        client.close()


def test_backend_not_reading_stdin_cannot_block_send(tmp_path):
    server = tmp_path / "not_reading.py"
    server.write_text(
        "import json, sys, time\n"
        "for line in sys.stdin:\n"
        "    msg = json.loads(line)\n"
        "    if 'id' not in msg: continue\n"
        "    print(json.dumps({'jsonrpc':'2.0','id':msg['id'],'result':{}}), flush=True)\n"
        "    if msg['method'] == 'initialize': time.sleep(0.7)\n",
        encoding="utf-8",
    )
    client = _StdioMcpClient([sys.executable, str(server)], timeout_s=2)
    try:
        client._start()
        client._timeout_s = 0.2
        with pytest.raises(PaycheckUnavailable, match="timed out"):
            client.call_tool("probe", {"payload": "x" * 500_000})
        assert client._proc is None
    finally:
        client.close()


def test_failed_initialization_stops_the_backend(tmp_path):
    server = tmp_path / "silent.py"
    server.write_text("import time; time.sleep(2)\n", encoding="utf-8")
    client = _StdioMcpClient([sys.executable, str(server)], timeout_s=0.2)
    try:
        with pytest.raises(PaycheckUnavailable, match="timed out"):
            client.call_tool("probe", {})
        assert client._proc is None
    finally:
        client.close()


def test_deeply_nested_json_fails_closed(tmp_path):
    server = tmp_path / "nested.py"
    server.write_text(
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    msg = json.loads(line)\n"
        "    if 'id' not in msg: continue\n"
        "    if msg['method'] == 'tools/call':\n"
        "        print('[' * 2000 + '0' + ']' * 2000, flush=True)\n"
        "    else:\n"
        "        print(json.dumps({'id':msg['id'],'result':{}}), flush=True)\n",
        encoding="utf-8",
    )
    client = _StdioMcpClient([sys.executable, str(server)], timeout_s=2)
    try:
        with pytest.raises(PaycheckUnavailable, match="nested JSON"):
            client.call_tool("probe", {})
        assert client._proc is None
    finally:
        client.close()


def test_brackets_inside_json_strings_are_not_nesting():
    import json

    from operator_core.paycheck_signer import _check_json_depth

    payload = {'text': '[' * 2000 + '\\"' + '{' * 2000}
    _check_json_depth(json.dumps(payload).encode())
