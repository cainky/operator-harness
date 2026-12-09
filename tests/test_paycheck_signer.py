"""PaycheckSigner against a scripted fake paycheck-mcp (and the real one, offline, if present)."""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import pytest

from operator_core.engine import ExitCode
from operator_core.paycheck_signer import PaycheckSigner, parse_check_result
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


def test_timeout_is_do_not_pay_and_server_restarts_afterwards():
    s = PaycheckSigner(cap_usd=1, server_command=[sys.executable, str(FAKE)], timeout_s=1)
    try:
        q = s.quote("https://hang.example/x")
        assert q.verdict == "do_not_pay" and "paycheck_unavailable" in q.findings
        assert s.quote("https://ok.example/x").verdict == "ok"  # fresh server
    finally:
        s.close()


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


def test_settlement_is_mock_pinned_and_capped(signer):
    q = signer.quote("https://ok.example/x")
    out = signer.authorize_and_pay(q)
    assert out.status == "mock" and out.tx_hash.startswith("mock_tx_")
    assert signer.balance_remaining() == pytest.approx(0.98)
    assert signer.authorize_and_pay(signer.quote("https://block.example/x")).status == "failed"


def test_parse_rejects_non_dict_and_bad_shapes():
    for bad in (None, {}, {"content": []}, {"content": [{"text": "[]"}]}, {"content": [{"text": "5"}]}):
        assert parse_check_result("https://x.example/", bad).verdict == "do_not_pay"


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


REAL = Path(os.environ.get("PAYCHECK_MCP_SERVER", r"C:\Users\kylec\paycheck-mcp\dist\server.js"))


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
