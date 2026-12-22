"""Regression tests for payment-path bugs found in the second adversarial review."""

from __future__ import annotations

import asyncio
import json
import math
import threading

import pytest
from typer.testing import CliRunner

from operator_core.cli import app
from operator_core.engine import ExitCode
from operator_core.paycheck_signer import PaycheckSigner, parse_check_result
from operator_core.spend import (
    MockLedgerSigner,
    PayOutcome,
    Quote,
    _is_private_ip,
    sanitize_url,
    target_refusal,
    target_refusal_bounded,
)
from tests.test_spend import events, make_engine, pay, resp, run_log, ws  # noqa: F401


def _result(doc) -> dict:
    return {"content": [{"type": "text", "text": json.dumps(doc)}]}


class TestHostSyntax:
    @pytest.mark.parametrize("url", [
        "https://8.8.8.8%2e10-0-0-7.nip.io/x",   # Node decodes %2e -> private name
        "https://evil%2ecom/x",
        "https://a\\b.com/x",
        "http://[fe80::1%25eth0]/x",              # zone id
        "https://exa mple.com/x",
    ])
    def test_rejects_non_plain_hosts(self, url):
        assert sanitize_url(url) is None

    def test_idn_becomes_punycode(self):
        assert sanitize_url("https://bücher.de/a?b=1") == "https://xn--bcher-kva.de/a"

    def test_ipv6_literal_is_canonical(self):
        assert sanitize_url("http://[0:0:0:0:0:0:0:1]/x") == "http://[::1]/x"

    def test_percent_host_never_reaches_backend(self, ws, run_log):  # noqa: F811
        asked, dns = [], []

        class Spy(PaycheckSigner):
            def quote(self, url):
                asked.append(url)
                return Quote(url=url, verdict="do_not_pay", quoted_usd=0.0, network="",
                             pay_to="")

        def fake_dns(host, port):
            dns.append(host)
            return [(2, 1, 6, "", ("10.0.0.7", 0))]

        s = Spy(cap_usd=1, server_command=["unused"], resolver=fake_dns)
        engine, _ = make_engine(ws, run_log, [resp(pay("https://8.8.8.8%2e10-0-0-7.nip.io/x", "t1"))],
                                s, max_spend=1)
        import asyncio
        asyncio.run(engine.run("ssrf"))
        assert asked == []


class TestPrivateRanges:
    @pytest.mark.parametrize("addr", ["fec0::1", "::ffff:0:7f00:1", "::ffff:0:a00:7"])
    def test_more_ipv6_forms_are_private(self, addr):
        assert _is_private_ip(addr)

    def test_public_ipv6_still_public(self):
        assert not _is_private_ip("2606:4700:4700::1111")

    def test_target_refusal_ipv4_translated(self):
        assert target_refusal("http://[::ffff:0:7f00:1]/", resolve=False) is not None

    @pytest.mark.asyncio
    async def test_timed_out_dns_is_bounded_and_capacity_recovers(self):
        release = threading.Event()
        all_started = threading.Event()
        started = 0
        started_lock = threading.Lock()

        def slow_dns(_host, _port):
            nonlocal started
            with started_lock:
                started += 1
                if started == 4:
                    all_started.set()
            release.wait(2)
            return [(2, 1, 6, "", ("93.184.216.34", 0))]

        try:
            results = await asyncio.gather(*(
                target_refusal_bounded(
                    f"https://slow-{index}.example/",
                    resolve=True,
                    resolver=slow_dns,
                    timeout_s=0.05,
                )
                for index in range(5)
            ))
            assert await asyncio.to_thread(all_started.wait, 1)
            assert started == 4
            assert results.count("target hostname resolution capacity is exhausted") == 1
            assert results.count("target hostname resolution timed out") == 4
        finally:
            release.set()

        for _ in range(50):
            result = await target_refusal_bounded(
                "https://recovered.example/",
                resolve=True,
                resolver=lambda *_: [(2, 1, 6, "", ("93.184.216.34", 0))],
                timeout_s=0.2,
            )
            if result is None:
                break
            await asyncio.sleep(0.01)
        assert result is None


class TestHostilePaycheckOutput:
    @pytest.mark.parametrize("doc", [
        {"verdict": "ok", "findings": {"x": 1},
         "offers": [{"usable": True, "payTo": "0xabc", "network": "base", "amountUsd": 0.01}]},
        {"verdict": "ok", "findings": 5,
         "offers": [{"usable": True, "payTo": "0xabc", "network": "base", "amountUsd": 0.01}]},
        {"verdict": "ok", "offers": [{"payTo": "0xabc", "network": "base",
                                      "usable": True, "amountUsd": int("9" * 400)}]},
    ])
    def test_never_raises(self, doc):
        q = parse_check_result("https://s.example/x", _result(doc))
        assert q.verdict in ("ok", "do_not_pay")
        if doc.get("findings") in ({"x": 1}, 5):
            assert q.pay_to == "0xabc"  # malformed findings are dropped, offer still read
        else:
            assert q.verdict == "do_not_pay"  # unpriceable offer

    @pytest.mark.parametrize("offer", [
        {"usable": True, "payTo": 123, "network": "base", "amountUsd": 0.01},
        {"usable": True, "payTo": "0xabc", "network": ["base"], "amountUsd": 0.01},
        {"usable": True, "payTo": "", "network": "base", "amountUsd": 0.01},
        {"usable": True, "payTo": "0x" + "a" * 200, "network": "base", "amountUsd": 0.01},
    ])
    def test_bad_recipient_is_never_paid(self, offer):
        q = parse_check_result("https://s.example/x", _result({"verdict": "ok", "offers": [offer]}))
        assert q.verdict == "do_not_pay"
        assert q.pay_to == ""

    def test_exact_recipient_is_pinned(self):
        pay_to = "0x" + "b" * 40
        q = parse_check_result("https://s.example/x", _result(
            {"verdict": "ok", "offers": [{"usable": True, "payTo": pay_to, "network": "base", "amountUsd": 0.02}]}))
        assert (q.verdict, q.pay_to, q.network, q.quoted_usd) == ("ok", pay_to, "base", 0.02)


class TestBackendExceptions:
    def test_quote_exception_is_logged_refusal(self, ws, run_log):  # noqa: F811
        class Broken(MockLedgerSigner):
            def quote(self, url):
                raise KeyError("boom")

        engine, _ = make_engine(ws, run_log, [resp(pay("https://s.example/x", "t1"))],
                                Broken(cap_usd=1), max_spend=1)
        import asyncio
        assert asyncio.run(engine.run("x")) == ExitCode.SUCCESS
        spends = events(run_log, "spend")
        assert len(spends) == 1
        assert spends[0]["verdict"] == "do_not_pay"
        assert spends[0]["settlement_status"] == "not_attempted"

    def test_pay_exception_counts_conservatively(self, ws, run_log):  # noqa: F811
        class Flaky(MockLedgerSigner):
            def authorize_and_pay(self, quote):
                raise TimeoutError("rpc")

        s = Flaky(cap_usd=1, default_price_usd=0.03)
        engine, _ = make_engine(ws, run_log, [resp(pay("https://s.example/x", "t1"))],
                                s, max_spend=0.05)
        import asyncio
        asyncio.run(engine.run("x"))
        spend = events(run_log, "spend")[0]
        assert spend["settlement_status"] == "mismatch"
        assert math.isclose(engine._remaining_spend(), 0.02)

    def test_payoutcome_unchanged(self):
        assert PayOutcome("mock").status == "mock"


class TestCapMustBeFinite:
    @pytest.mark.parametrize("value", ["nan", "inf"])
    def test_cli_rejects(self, value, tmp_path):
        r = CliRunner().invoke(app, ["run", "x", "--workspace", str(tmp_path),
                                     "--max-spend-usd", value, "--json"])
        assert r.exit_code != 0
        assert "finite" in r.output or "Invalid value for '--max-spend-usd'" in r.output

    @pytest.mark.parametrize("cap", [math.nan, math.inf, -1.0])
    def test_ledger_rejects(self, cap):
        with pytest.raises(ValueError):
            MockLedgerSigner(cap_usd=cap)
