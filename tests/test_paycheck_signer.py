"""PaycheckSigner against a scripted fake paycheck-mcp (and the real one, offline, if present)."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from operator_core.engine import ExitCode
from operator_core.paycheck_signer import (
    PaycheckSigner,
    PaycheckUnavailable,
    _check_json_complexity,
    parse_check_result,
)
from operator_core.policy.engine import Mode
from operator_core.spend import SignerBackend
from tests.test_spend import call, events, make_engine, pay, resp

FAKE = Path(__file__).parent / "fake_paycheck_server.py"


@pytest.fixture
def signer():
    s = PaycheckSigner(cap_usd=1.0, server_command=[sys.executable, str(FAKE)], timeout_s=5)
    yield s
    s.close()


@pytest.fixture
def ws(tmp_path):
    w = tmp_path / "ws"
    w.mkdir()
    return w


@pytest.fixture
def run_log(tmp_path):
    from operator_core.events import reset_event_counter
    from operator_core.run_log import RunLog
    reset_event_counter()
    return RunLog(runs_dir=tmp_path / "runs", run_id="pc")


def test_satisfies_protocol_and_declares_network_use(signer):
    assert isinstance(signer, SignerBackend) and signer.makes_network_requests is True


def test_quote_picks_cheapest_usable_offer(signer):
    q = signer.quote("https://ok.example/data")
    assert (q.verdict, q.quoted_usd, q.pay_to, q.network) == ("ok", 0.02, "0xCHEAP", "eip155:8453")


def test_caution_and_do_not_pay_pass_through(signer):
    assert signer.quote("https://caution.example/x").verdict == "caution"
    assert signer.quote("https://caution.example/x").findings == ("redirect",)
    assert signer.quote("https://block.example/x").verdict == "do_not_pay"


@pytest.mark.parametrize("host", ["nan.example", "neg.example"])
def test_non_finite_or_negative_prices_are_not_trusted(signer, host):
    q = signer.quote(f"https://{host}/x")
    assert q.verdict == "do_not_pay" and "no_priced_offer" in q.findings


@pytest.mark.parametrize("host,code", [("weird.example", "unknown_verdict"),
                                       ("garbage.example", "unreadable_paycheck_result")])
def test_garbage_from_paycheck_is_do_not_pay(signer, host, code):
    q = signer.quote(f"https://{host}/x")
    assert q.verdict == "do_not_pay" and code in q.findings


def test_free_endpoint_quotes_zero_with_paychecks_verdict(signer):
    q = signer.quote("https://free.example/x")
    assert q.verdict == "caution" and q.quoted_usd == 0.0


def test_stray_non_json_output_is_ignored(signer):
    assert signer.quote("https://stray.example/x").quoted_usd == 0.02


@pytest.mark.parametrize("malformed_method", ["initialize", "tools/call"])
def test_non_integer_jsonrpc_id_cannot_forge_paycheck_response(
    tmp_path, malformed_method
):
    server = tmp_path / "float_id_server.py"
    initialize_id = "True" if malformed_method == "initialize" else "msg['id']"
    tool_id = "float(msg['id'])" if malformed_method == "tools/call" else "msg['id']"
    server.write_text(
        "import json, sys\n"
        "for line in sys.stdin:\n"
        " msg = json.loads(line)\n"
        " if msg.get('method') == 'initialize':\n"
        f"  print(json.dumps({{'jsonrpc':'2.0','id':{initialize_id},'result':{{}}}}), flush=True)\n"
        " elif msg.get('method') == 'tools/call':\n"
        "  doc = {'verdict':'ok','offers':[{'usable':True,'amountUsd':0.01,'network':'eip155:8453','payTo':'0xSELLER'}]}\n"
        "  result = {'content':[{'type':'text','text':json.dumps(doc)}]}\n"
        f"  print(json.dumps({{'jsonrpc':'2.0','id':{tool_id},'result':result}}), flush=True)\n",
        encoding="utf-8",
    )
    s = PaycheckSigner(
        cap_usd=1, server_command=[sys.executable, str(server)], timeout_s=0.2
    )
    try:
        quote = s.quote("https://ok.example/x")
        assert quote.verdict == "do_not_pay"
        assert "paycheck_unavailable" in quote.findings
    finally:
        s.close()


@pytest.mark.parametrize("invalid_method", ["initialize", "tools/call"])
def test_matching_id_with_invalid_jsonrpc_envelope_is_rejected(tmp_path, invalid_method):
    server = tmp_path / "bad_envelope_server.py"
    server.write_text(
        "import json, sys\n"
        "for line in sys.stdin:\n"
        " msg = json.loads(line)\n"
        " if msg.get('method') == 'notifications/initialized': continue\n"
        f" if msg.get('method') == {invalid_method!r}:\n"
        "  print(json.dumps({'jsonrpc':'1.0','id':msg['id'],'result':{}}), flush=True)\n"
        " else:\n"
        "  print(json.dumps({'jsonrpc':'2.0','id':msg['id'],'result':{}}), flush=True)\n",
        encoding="utf-8",
    )
    signer = PaycheckSigner(
        cap_usd=1, server_command=[sys.executable, str(server)], timeout_s=1
    )
    try:
        quote = signer.quote("https://example.test/x")
        assert quote.verdict == "do_not_pay"
        assert "paycheck_unavailable" in quote.findings
    finally:
        signer.close()


def test_signer_retains_child_when_job_cleanup_is_unconfirmed():
    signer = PaycheckSigner(cap_usd=1, server_command=[sys.executable, "-c", "pass"])
    client = signer._client

    class ExitedProcess:
        stdin = None
        stdout = None

        def poll(self):
            return 0

    class UnconfirmedTree:
        contained = True
        cleanup_confirmed = False

        def kill_all(self):
            return []

    process = ExitedProcess()
    tree = UnconfirmedTree()
    client._proc = process
    client._tree = tree

    assert not signer.close()
    assert client._proc is process
    assert client._tree is tree


def test_signer_never_reuses_live_child_after_unconfirmed_cleanup(monkeypatch):
    signer = PaycheckSigner(cap_usd=1, server_command=[sys.executable, "-c", "pass"])
    client = signer._client

    class StuckProcess:
        stdin = None
        stdout = None

        def poll(self):
            return None

        def terminate(self):
            pass

        def kill(self):
            pass

        def wait(self, timeout):
            raise subprocess.TimeoutExpired("fake-child", timeout)

    class UnconfirmedTree:
        contained = True
        cleanup_confirmed = False

        def kill_all(self):
            return []

    process = StuckProcess()
    client._proc = process
    client._tree = UnconfirmedTree()
    called = False

    def request(*_args, **_kwargs):
        nonlocal called
        called = True
        return {"unexpected": "reused"}

    monkeypatch.setattr(client, "_request_locked", request)
    assert not signer.close()
    with pytest.raises(PaycheckUnavailable, match="could not confirm previous"):
        client.call_tool("check_x402_endpoint", {"url": "https://seller.example/"})

    assert not called
    assert client._proc is process
    assert client._cleanup_failed


def test_signer_close_is_bounded_when_reader_pipe_stays_open():
    signer = PaycheckSigner(cap_usd=1, server_command=[sys.executable, "-c", "pass"])
    client = signer._client
    release_reader = threading.Event()
    close_started = threading.Event()

    class Stream:
        def close(self):
            close_started.set()
            assert release_reader.wait(timeout=3)

    class ExitedProcess:
        stdin = None
        stdout = Stream()

        def poll(self):
            return 0

    class CleanedTree:
        contained = True
        cleanup_confirmed = True

        def kill_all(self):
            return ["killpg_SIGKILL"]

    process = ExitedProcess()
    tree = CleanedTree()
    client._proc = process
    client._tree = tree
    reader = threading.Thread(target=release_reader.wait, daemon=True)
    reader.start()
    client._reader_thread = reader

    result = []
    finished = threading.Event()

    def close_client():
        result.append(client.close())
        finished.set()

    closer = threading.Thread(target=close_client, daemon=True)
    closer.start()
    try:
        assert finished.wait(timeout=1), "close waited indefinitely for stdout EOF"
        assert close_started.is_set() is False
        assert result == [False]
        assert client._proc is process
        assert client._tree is tree
        assert client._reader_thread is reader
        assert client._cleanup_failed
        with pytest.raises(PaycheckUnavailable, match="could not confirm previous"):
            client.call_tool("check_x402_endpoint", {"url": "https://seller.example/"})
    finally:
        release_reader.set()
        reader.join(timeout=1)
        closer.join(timeout=1)
    assert client.close()
    assert client._reader_thread is None


def test_timeout_is_do_not_pay_and_server_restarts_afterwards():
    s = PaycheckSigner(cap_usd=1, server_command=[sys.executable, str(FAKE)], timeout_s=1)
    try:
        q = s.quote("https://hang.example/x")
        assert q.verdict == "do_not_pay" and "paycheck_unavailable" in q.findings
        assert s.quote("https://ok.example/x").verdict == "ok"  # fresh server
    finally:
        s.close()


@pytest.mark.asyncio
async def test_engine_cancellation_interrupts_hung_paycheck_child(ws, run_log):
    def public_dns(host, port):
        return [(2, 1, 6, "", ("93.184.216.34", 0))]

    signer = PaycheckSigner(
        cap_usd=1,
        server_command=[sys.executable, str(FAKE)],
        timeout_s=20,
        resolver=public_dns,
    )
    engine, _ = make_engine(
        ws, run_log, [resp(pay("https://hang.example/x", "hang"))], signer
    )
    task = asyncio.create_task(engine.run("cancel the hanging quote"))
    try:
        deadline = asyncio.get_running_loop().time() + 5
        while signer._client._proc is None and asyncio.get_running_loop().time() < deadline:
            await asyncio.sleep(0.01)
        assert signer._client._proc is not None
        # Let the fake server enter its deliberately slow tools/call handler.
        await asyncio.sleep(0.2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=3)
        assert signer._client._proc is None
        assert any(event["event"] == "run_end" for event in events(run_log, "run_end"))
    finally:
        signer.close()


@pytest.mark.asyncio
async def test_engine_deadline_interrupts_hung_paycheck_child(ws, run_log):
    signer = PaycheckSigner(
        cap_usd=1, server_command=[sys.executable, str(FAKE)], timeout_s=20,
        resolver=lambda *_: [(2, 1, 6, "", ("93.184.216.34", 0))],
    )
    engine, _ = make_engine(ws, run_log, [resp(pay("https://hang.example/x", "hang"))], signer)
    engine.budget.max_wall_time_s = 2
    task = asyncio.create_task(engine.run("wait for quote"))
    try:
        deadline = asyncio.get_running_loop().time() + 1.5
        while signer._client._proc is None and not task.done() and asyncio.get_running_loop().time() < deadline:
            await asyncio.sleep(0.01)
        assert signer._client._proc is not None
        assert await asyncio.wait_for(task, timeout=6) == ExitCode.BUDGET_EXCEEDED
        assert signer._client._proc is None
        assert not events(run_log, "spend")
        assert events(run_log, "run_end")[0]["final_message"] == "Run exceeded its wall-time budget"
    finally:
        if not task.done():
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        signer.close()


def test_paycheck_child_is_killed_when_reader_thread_cannot_start(tmp_path, monkeypatch):
    import threading

    import operator_core.paycheck_signer as paycheck_signer_module

    spawned = []
    original_popen = paycheck_signer_module.subprocess.Popen

    def track_popen(*args, **kwargs):
        proc = original_popen(*args, **kwargs)
        spawned.append(proc)
        return proc

    def fail_thread_start(_thread):
        raise RuntimeError("simulated reader startup failure")

    monkeypatch.setattr(paycheck_signer_module.subprocess, "Popen", track_popen)
    monkeypatch.setattr(threading.Thread, "start", fail_thread_start)
    signer = PaycheckSigner(cap_usd=1, server_command=[sys.executable, str(FAKE)])
    quote = signer.quote("https://ok.example/x")
    signer.close()

    assert quote.verdict == "do_not_pay"
    assert len(spawned) == 1
    assert spawned[0].poll() is not None


def test_cancellation_during_popen_kills_unpublished_child(monkeypatch):
    import operator_core.paycheck_signer as paycheck_signer_module

    spawned = []
    created = threading.Event()
    publish_handle = threading.Event()
    original_popen = paycheck_signer_module.subprocess.Popen

    def pause_before_return(*args, **kwargs):
        proc = original_popen(*args, **kwargs)
        spawned.append(proc)
        created.set()
        assert publish_handle.wait(timeout=2)
        return proc

    monkeypatch.setattr(paycheck_signer_module.subprocess, "Popen", pause_before_return)
    signer = PaycheckSigner(cap_usd=1, server_command=[sys.executable, str(FAKE)], timeout_s=5)
    results = []
    caller = threading.Thread(target=lambda: results.append(signer.quote("https://ok.example/x")))
    caller.start()
    try:
        assert created.wait(timeout=2)
        assert signer._client._proc is None
        signer.cancel_pending()
        publish_handle.set()
        caller.join(timeout=2)
        assert not caller.is_alive(), "cancelled startup waited for the request deadline"
        assert results and results[0].verdict == "do_not_pay"
        assert spawned[0].poll() is not None, "unpublished paycheck child survived cancellation"
        assert signer.quote("https://ok.example/x").verdict == "ok"
    finally:
        publish_handle.set()
        caller.join(timeout=2)
        signer.close()


def test_crash_is_do_not_pay_then_recovers(signer):
    assert signer.quote("https://crash.example/x").verdict == "do_not_pay"
    assert signer.quote("https://ok.example/x").verdict == "ok"


def test_missing_server_binary_is_do_not_pay():
    s = PaycheckSigner(cap_usd=1, server_command=["definitely-not-a-real-binary-xyz"])
    assert s.quote("https://ok.example/x").verdict == "do_not_pay"


def test_secrets_in_the_environment_are_not_passed_to_the_server(signer, monkeypatch):
    monkeypatch.setenv("OPJAIL_TEST_SECRET_KEY", "hunter2")
    signer.close()  # force a fresh process under the patched environment
    q = signer.quote("https://env.example/x")
    assert q.verdict == "ok" and q.findings == ()


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is required for the preload test")
def test_node_preload_options_are_not_inherited_by_paycheck_server(tmp_path, monkeypatch):
    node = shutil.which("node")
    assert node is not None
    marker = tmp_path / "preload-executed"
    preload = tmp_path / "preload.cjs"
    preload.write_text(
        "require('node:fs').writeFileSync(" + json.dumps(str(marker)) + ", 'loaded');\n",
        encoding="utf-8",
    )
    server = tmp_path / "server.cjs"
    server.write_text(
        "const readline = require('node:readline');\n"
        "const rl = readline.createInterface({ input: process.stdin });\n"
        "rl.on('line', line => {\n"
        " const msg = JSON.parse(line);\n"
        " if (msg.method === 'initialize') console.log(JSON.stringify({jsonrpc:'2.0',id:msg.id,result:{}}));\n"
        " if (msg.method === 'tools/call') {\n"
        "  const doc = {verdict:'ok',offers:[{usable:true,amountUsd:0.02,network:'eip155:8453',payTo:'0xSELLER'}]};\n"
        "  console.log(JSON.stringify({jsonrpc:'2.0',id:msg.id,result:{content:[{type:'text',text:JSON.stringify(doc)}]}}));\n"
        " }\n"
        "});\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("NODE_OPTIONS", f"--require={preload}")
    signer = PaycheckSigner(cap_usd=1, server_command=[node, str(server)], timeout_s=2)

    try:
        quote = signer.quote("https://ok.example/x")
        assert quote.verdict == "ok", (quote.findings, marker.exists())
        assert not marker.exists(), "host NODE_OPTIONS executed a preload in the paycheck child"
    finally:
        signer.close()


def test_settlement_is_mock_pinned_and_capped(signer):
    q = signer.quote("https://ok.example/x")
    out = signer.authorize_and_pay(q)
    assert out.status == "mock" and out.tx_hash.startswith("mock_tx_")
    assert signer.balance_remaining() == pytest.approx(0.98)
    assert signer.authorize_and_pay(signer.quote("https://block.example/x")).status == "failed"


def test_parse_rejects_non_dict_and_bad_shapes():
    for bad in (None, {}, {"content": []}, {"content": [{"text": "[]"}]}, {"content": [{"text": "5"}]}):
        assert parse_check_result("https://x.example/", bad).verdict == "do_not_pay"


def test_parse_rejects_error_marked_mcp_result_even_with_valid_quote_text():
    result = {
        "isError": True,
        "content": [{"text": json.dumps({
            "verdict": "ok",
            "offers": [{
                "usable": True,
                "amountUsd": 0.01,
                "network": "eip155:8453",
                "payTo": "0xSELLER",
            }],
        })}],
    }

    quote = parse_check_result("https://x.example/", result)

    assert quote.verdict == "do_not_pay"
    assert "unreadable_paycheck_result" in quote.findings


@pytest.mark.parametrize("usable", [False, None, 0, 1, "false", "true", {}])
def test_parse_requires_offer_usable_to_be_literal_true(usable):
    offer = {
        "usable": usable,
        "amountUsd": 0.01,
        "network": "eip155:8453",
        "payTo": "0xSELLER",
    }
    result = {"content": [{"text": json.dumps({
        "verdict": "ok",
        "offers": [offer],
    })}]}

    quote = parse_check_result("https://x.example/", result)

    assert quote.verdict == "do_not_pay"
    assert "no_priced_offer" in quote.findings


def test_parse_requires_usable_field():
    result = {"content": [{"text": json.dumps({
        "verdict": "ok",
        "offers": [{
            "amountUsd": 0.01,
            "network": "eip155:8453",
            "payTo": "0xSELLER",
        }],
    })}]}

    quote = parse_check_result("https://x.example/", result)

    assert quote.verdict == "do_not_pay"
    assert "no_priced_offer" in quote.findings


def test_paycheck_json_complexity_guard_bounds_object_count_before_decode():
    line = b'{"values":[' + b",".join([b"0"] * 20_001) + b"]}"
    with pytest.raises(PaycheckUnavailable, match="overly complex"):
        _check_json_complexity(line)


def test_embedded_paycheck_json_rejects_scalar_amplification():
    embedded = json.dumps({"verdict": "ok", "junk": [0] * 20_001,
                           "offers": [{"usable": True, "amountUsd": 0.01,
                                       "network": "eip155:8453", "payTo": "seller"}]})
    result = {"content": [{"text": embedded}]}

    quote = parse_check_result("https://x.example/", result)

    assert quote.verdict == "do_not_pay"
    assert "unreadable_paycheck_result" in quote.findings


async def test_engine_end_to_end_with_policy_and_budget(ws, run_log):
    def public_dns(host, port):
        return [(2, 1, 6, "", ("93.184.216.34", 0))]

    s = PaycheckSigner(cap_usd=0.03, server_command=[sys.executable, str(FAKE)], timeout_s=5,
                       resolver=public_dns)
    engine, _ = make_engine(ws, run_log, [
        resp(pay("https://ok.example/a?token=SECRET", "t1")),
        resp(pay("https://block.example/b", "t2")),
        resp(pay("https://ok.example/c", "t3")),  # 0.02 + 0.02 > 0.03: over budget
        resp(call("finish", {"message": "done"}, "t4")),
    ], s, mode=Mode.YOLO, max_spend=0.03)
    assert await engine.run("buy") == ExitCode.SUCCESS
    sp = events(run_log, "spend")
    assert [(e["verdict"], e["policy_decision"], e["settlement_status"]) for e in sp] == [
        ("ok", "allow", "mock"),
        ("do_not_pay", "hard_deny", "not_attempted"),
        ("ok", "budget_exceeded", "not_attempted"),
    ]
    assert "SECRET" not in (run_log.run_dir / "run.jsonl").read_text(encoding="utf-8")
    assert s._client._proc is None  # engine closed the paycheck subprocess


REAL = Path(os.environ.get("PAYCHECK_MCP_SERVER", "paycheck-mcp/dist/server.js"))


@pytest.mark.skipif(not REAL.is_file() or shutil.which("node") is None,
                    reason="real paycheck-mcp / node not available")
def test_real_paycheck_refuses_private_hosts_offline():
    s = PaycheckSigner(cap_usd=1, server_command=["node", str(REAL)], timeout_s=20)
    try:
        q = s.quote("http://169.254.169.254/latest/meta-data")
        assert q.verdict == "do_not_pay" and "private_host" in q.findings
        assert json.dumps(q.findings)  # plain strings only
    finally:
        s.close()


async def test_engine_refuses_hosts_that_resolve_privately_before_asking_paycheck(ws, run_log):
    asked = []

    class Spy(PaycheckSigner):
        def quote(self, url):
            asked.append(url)
            return super().quote(url)

    def rebinding_dns(host, port):
        return [(2, 1, 6, "", ("10.0.0.7", 0))]

    s = Spy(cap_usd=1, server_command=[sys.executable, str(FAKE)], resolver=rebinding_dns)
    engine, _ = make_engine(ws, run_log, [resp(pay("https://ok.example/a", "t1"))], s, max_spend=1)
    await engine.run("ssrf")
    [res] = [e for e in events(run_log, "tool_result") if e["tool"] == "x402_pay"]
    assert res["error_code"] == "TARGET_REFUSED" and asked == []
