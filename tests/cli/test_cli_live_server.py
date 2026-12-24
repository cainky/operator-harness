"""The real command line against a real local HTTP model server.

Mocked providers cannot show event-loop, encoding or stdin problems, and those are
what a first-time user meets.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest


def _tool_call(name, arguments):
    return {"choices": [{"finish_reason": "tool_calls", "message": {"content": None, "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}},
    ]}}]}


def _text(content):
    return {"choices": [{"finish_reason": "stop", "message": {"content": content}}]}


def _as_ollama(reply):
    """The same answer in the format of Ollama's own API."""
    message = dict(reply["choices"][0]["message"])
    message["tool_calls"] = [
        {"function": {"name": call["function"]["name"], "arguments": json.loads(call["function"]["arguments"])}}
        for call in message.get("tool_calls") or []
    ]
    return {"message": message, "done_reason": "stop", "prompt_eval_count": 1, "eval_count": 1}


@pytest.fixture
def model_server():
    """Serve scripted chat completions; records requests."""
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.server.requests.append(body)
            replies = self.server.replies
            status, reply = replies.pop(0) if len(replies) > 1 else replies[0]
            if self.path == "/api/chat" and status == 200:
                reply = _as_ollama(reply)
            data = json.dumps(reply).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.requests, server.replies = [], []
    server.url = f"http://127.0.0.1:{server.server_port}"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture
def cli(tmp_path):
    def run(*args, encoding="cp1252"):
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONUTF8", "OPENAI_API_KEY")}
        env.update(PYTHONIOENCODING=encoding, NO_COLOR="1", COLUMNS="80")
        return subprocess.run(
            [sys.executable, "-m", "operator_core.cli", *args], cwd=tmp_path, env=env,
            stdin=subprocess.DEVNULL, capture_output=True, timeout=120,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    return run


FINISH = (200, _tool_call("finish", {"message": "Fixed the discount"}))


def test_provider_validate_completes_against_a_server(cli, model_server):
    model_server.replies = [(200, _tool_call("echo_text", {"text": "hello"}))]
    result = cli("provider-validate", "--provider", "ollama", "--model", "m", "--base-url", model_server.url)
    assert b"Traceback" not in result.stderr
    assert b"tool call correct" in result.stdout


def test_ollama_is_asked_for_the_context_the_run_plans_for(cli, model_server):
    model_server.replies = [FINISH]
    result = cli("run", "task", "--workspace", "p", "--model", "ollama/m", "--base-url", model_server.url,
                 "--context-tokens", "9000", "--output-tokens", "700")
    assert result.returncode == 0, result.stdout.decode()
    options = model_server.requests[0]["options"]
    assert options["num_ctx"] == 9000 and options["num_predict"] == 700


def test_openai_style_server_still_gets_the_openai_format(cli, model_server):
    model_server.replies = [FINISH]
    result = cli("run", "task", "--workspace", "p", "--model", "vllm/m", "--base-url", model_server.url)
    assert result.returncode == 0, result.stdout.decode()
    assert "options" not in model_server.requests[0] and model_server.requests[0]["max_tokens"]


def test_missing_model_says_how_to_get_it(cli, model_server):
    model_server.replies = [(404, {"error": {"message": "model 'm:1b' not found"}})]
    result = cli("run", "task", "--model", "ollama/m:1b", "--base-url", model_server.url)
    out = result.stdout.decode()
    assert result.returncode == 1
    assert "HTTP 404: model 'm:1b' not found" in out
    assert "ollama pull m:1b" in out


def test_run_shows_progress_result_and_an_unbroken_report_command(cli, model_server, tmp_path):
    model_server.replies = [
        (200, _text('I will write it.\n\n{"name": "write_file", "arguments": {"path": "a.py", "content": "x"}}')),
        FINISH,
    ]
    result = cli("run", "task", "--workspace", "project", "--model", "ollama/m", "--base-url", model_server.url)
    out = result.stdout.decode()
    assert result.returncode == 0, out
    assert "write_file a.py  -> Wrote 1 bytes" in out
    assert "Done (2 steps" in out and "Fixed the discount" in out
    assert "nothing verified this result" in out
    assert "Files changed: a.py" in out
    (run_dir,) = (path for path in (tmp_path / "project" / ".runs").iterdir() if path.is_dir())
    assert f'operator-harness report {run_dir.name} --runs-dir "{run_dir.parent}"' in out
    assert (run_dir.parent / ".gitignore").read_text() == "*\n"


def test_unattended_prompt_is_denied_and_the_run_continues(cli, model_server):
    model_server.replies = [(200, _tool_call("run_cmd", {"cmd": ["python", "-c", "print(1)"]})), FINISH]
    result = cli("run", "task", "--workspace", "p", "--model", "ollama/m", "--base-url", model_server.url)
    out = result.stdout.decode()
    assert result.returncode == 0, out
    assert "POLICY_DENIED" in out and "Approval Required" not in out
    assert "nobody is available to approve" in model_server.requests[1]["messages"][-1]["content"]


@pytest.mark.parametrize("json_flag", [[], ["--json"]])
def test_file_name_outside_the_console_encoding_does_not_break_the_run(cli, model_server, tmp_path, json_flag):
    name = "caf\u00e9-\U0001f600.txt"
    model_server.replies = [(200, _tool_call("write_file", {"path": name, "content": "x"})), FINISH]
    result = cli("run", "task", "--workspace", "p", "--model", "ollama/m",
                 "--base-url", model_server.url, *json_flag)
    assert result.returncode == 0, result.stderr.decode(errors="replace")
    assert (tmp_path / "p" / name).exists()
    if json_flag:
        events = [json.loads(line) for line in result.stdout.decode("utf-8").splitlines()]
        assert any(event.get("args_summary", {}).get("path") == name for event in events)


def test_check_that_cannot_start_fails_before_the_model_is_asked(cli, model_server):
    model_server.replies = [FINISH]
    result = cli("run", "task", "--workspace", "p", "--model", "ollama/m", "--base-url", model_server.url,
                 "--check", "no-such-test-runner -q")
    assert result.returncode == 1
    assert b"--check cannot run: no-such-test-runner was not found on PATH" in result.stderr
    assert model_server.requests == []


def test_run_that_loops_after_a_failed_check_still_shows_the_check(cli, model_server):
    model_server.replies = [FINISH, (200, _tool_call("list_dir", {"path": "."}))]
    result = cli("run", "task", "--workspace", "p", "--model", "ollama/m", "--base-url", model_server.url,
                 "--check", f'"{sys.executable}" -c "print(\'no module named cart\'); raise SystemExit(3)"')
    out = result.stdout.decode()
    assert result.returncode == 3, out
    assert "Loop detected" in out
    assert "  | no module named cart" in out
    assert "Run your --check command yourself" in out


def test_failed_checks_are_shown_and_sent_back(cli, model_server):
    model_server.replies = [FINISH]
    result = cli("run", "task", "--workspace", "p", "--model", "ollama/m", "--base-url", model_server.url,
                 "--check", f'"{sys.executable}" -c "print(\'2 failed\'); raise SystemExit(3)"', "--check-rounds", "1")
    out = result.stdout.decode()
    assert result.returncode == 8, out
    assert out.count("checks failed; back to the model") == 1
    assert "the operator checks kept failing" in out
    assert "  | 2 failed" in out
