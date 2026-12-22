"""An untrusted stdio backend cannot extend a request deadline with chatter."""

import sys
import time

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


def test_partial_line_chatter_cannot_hold_reader_past_deadline(tmp_path):
    server = tmp_path / "partial_line.py"
    server.write_text(
        "import json, sys, time\n"
        "for line in sys.stdin:\n"
        "    msg = json.loads(line)\n"
        "    if 'id' not in msg: continue\n"
        "    if msg['method'] == 'initialize':\n"
        "        print(json.dumps({'jsonrpc':'2.0','id':msg['id'],'result':{}}), flush=True)\n"
        "    else:\n"
        "        sys.stdout.write('{\\\"jsonrpc\\\":\\\"2.0\\\",\\\"id\\\":')\n"
        "        sys.stdout.flush()\n"
        "        while True:\n"
        "            sys.stdout.write(' ')\n"
        "            sys.stdout.flush()\n"
        "            time.sleep(0.02)\n",
        encoding="utf-8",
    )
    client = _StdioMcpClient([sys.executable, str(server)], timeout_s=2)
    try:
        client._start()
        client._timeout_s = 0.2
        started = time.monotonic()
        with pytest.raises(PaycheckUnavailable, match="timed out"):
            client.call_tool("probe", {})
        assert time.monotonic() - started < 1.5
        assert client._proc is None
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


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process-group escape probe")
def test_escaped_descendant_holding_stdin_cannot_block_shutdown(tmp_path):
    import os
    import signal
    import threading

    server = tmp_path / "escaped_stdin.py"
    pidfile = tmp_path / "escaped.pid"
    child = (
        "import os,time; "
        f"open({str(pidfile)!r},'w').write(str(os.getpid())); time.sleep(60)"
    )
    server.write_text(
        "import json, subprocess, sys, time\n"
        "for line in sys.stdin:\n"
        "    msg = json.loads(line)\n"
        "    if msg.get('method') == 'initialize':\n"
        "        print(json.dumps({'jsonrpc':'2.0','id':msg['id'],'result':{}}), flush=True)\n"
        "    elif msg.get('method') == 'notifications/initialized':\n"
        f"        subprocess.Popen([sys.executable, '-c', {child!r}], stdin=sys.stdin, "
        "stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)\n"
        "        time.sleep(60)\n",
        encoding="utf-8",
    )
    client = _StdioMcpClient([sys.executable, str(server)], timeout_s=2)
    escaped_pid = None
    escape_timer = None

    def kill_escaped_child():
        if escaped_pid is not None:
            try:
                os.kill(escaped_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    try:
        client._start()
        for _ in range(200):
            if pidfile.exists() and pidfile.stat().st_size:
                break
            time.sleep(0.01)
        assert pidfile.exists() and pidfile.stat().st_size, "backend did not start the escaped descendant"
        escaped_pid = int(pidfile.read_text())
        # A timer bounds this regression even against the old implementation, whose
        # stdin close hangs until the escaped process releases its inherited pipe.
        escape_timer = threading.Timer(1.2, kill_escaped_child)
        escape_timer.daemon = True
        escape_timer.start()
        client._timeout_s = 0.2
        started = time.monotonic()
        with pytest.raises(PaycheckUnavailable, match="timed out"):
            client.call_tool("probe", {"payload": "x" * 500_000})
        assert time.monotonic() - started < 1.0
        assert client._cleanup_failed
        assert client._proc is not None
    finally:
        if escape_timer is not None:
            escape_timer.cancel()
        kill_escaped_child()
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
            "        print(json.dumps({'jsonrpc':'2.0','id':msg['id'],'result':{}}), flush=True)\n",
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

    from operator_core.paycheck_signer import _check_json_complexity

    payload = {'text': '[' * 2000 + '\\"' + '{' * 2000}
    _check_json_complexity(json.dumps(payload).encode())
