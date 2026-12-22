"""Tests for the spend seam: x402_pay, max_spend_usd, spend events, payment policy."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from typing import Any

import pytest

from operator_core.engine import AgentEngine, BudgetConfig, ExitCode
from operator_core.events import reset_event_counter
from operator_core.policy.engine import Mode, PolicyDecision, PolicyEngine
from operator_core.provider import CompletionResult, FinishReason, ToolCall, Usage
from operator_core.report import generate_report
from operator_core.run_log import RunLog
from operator_core.spend import (
    MockLedgerSigner,
    SignerBackend,
    sanitize_url,
    target_refusal,
    to_micro,
)
from operator_core.verify import verify_run


class ScriptedProvider:
    def __init__(self, responses: list[CompletionResult]):
        self.responses = responses
        self.i = 0
        self.tools_seen: list[list[str]] = []

    async def chat_completion(self, messages, tools=None, **kwargs) -> CompletionResult:
        self.tools_seen.append([t.name for t in tools or []])
        if self.i < len(self.responses):
            r = self.responses[self.i]
            self.i += 1
            return r
        return resp(call("finish", {"message": "done"}, "tc_fin"))

    async def close(self) -> None:
        pass


def call(name: str, args: dict[str, Any], cid: str) -> ToolCall:
    return ToolCall(id=cid, name=name, arguments=args, arguments_raw=json.dumps(args))


def test_finite_large_usd_converts_without_float_overflow():
    assert to_micro(1e308) == 10**314


def resp(*calls: ToolCall) -> CompletionResult:
    return CompletionResult(
        content=None, tool_calls=list(calls), finish_reason=FinishReason.TOOL_CALLS,
        usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )


def pay(url: str, cid: str, **extra: Any) -> ToolCall:
    return call("x402_pay", {"url": url, **extra}, cid)


def events(run_log: RunLog, kind: str) -> list[dict[str, Any]]:
    out = []
    for line in (run_log.run_dir / "run.jsonl").read_text(encoding="utf8").splitlines():
        ev = json.loads(line)
        if ev["event"] == kind:
            out.append(ev)
    return out


@pytest.fixture
def ws(tmp_path):
    w = tmp_path / "ws"
    w.mkdir()
    return w


@pytest.fixture
def run_log(tmp_path):
    reset_event_counter()
    return RunLog(runs_dir=tmp_path / "runs", run_id="spend-run",
                  config={"max_spend_usd": 0.05})


def make_engine(ws, run_log, responses, signer, *, mode=Mode.YOLO, interactive=False,
                max_spend=0.05, callback=None):
    provider = ScriptedProvider(responses)
    engine = AgentEngine(
        provider=provider, workspace=ws, run_log=run_log,
        policy=PolicyEngine(mode=mode, interactive=interactive),
        budget=BudgetConfig(max_spend_usd=max_spend),
        signer=signer, confirmation_callback=callback,
    )
    return engine, provider


@pytest.mark.parametrize("stage", ["quote", "payment", "payment_error"])
@pytest.mark.asyncio
async def test_cancel_waits_for_signer_and_records_payment(ws, run_log, stage):
    from contextlib import suppress

    entered, release, interrupted, closed = (threading.Event() for _ in range(4))

    class BlockingSigner(MockLedgerSigner):
        def quote(self, url):
            if stage == "quote":
                entered.set()
                release.wait(timeout=5)
            return super().quote(url)

        def authorize_and_pay(self, quote):
            entered.set()
            release.wait(timeout=5)
            if stage == "payment_error":
                raise RuntimeError("outcome unknown")
            return super().authorize_and_pay(quote)

        def cancel_pending(self):
            interrupted.set()

        def close(self):
            closed.set()

    signer = BlockingSigner(cap_usd=1)
    engine, _ = make_engine(ws, run_log, [resp(pay("https://safe.example/x", "p"))], signer)
    task = asyncio.create_task(engine.run("pay"))
    try:
        assert await asyncio.to_thread(entered.wait, 3)
        task.cancel()
        assert await asyncio.to_thread(interrupted.wait, 3)
        task.cancel()
        await asyncio.sleep(0.05)
        assert not task.done()
        assert not closed.is_set()
    finally:
        release.set()
        with suppress(asyncio.CancelledError):
            await task

    assert closed.is_set()
    spend = events(run_log, "spend")
    if stage == "quote":
        assert spend == []
    else:
        assert len(spend) == 1
        assert spend[0]["settlement_status"] == ("mismatch" if stage == "payment_error" else "mock")
        assert spend[0]["settled_usd"] == pytest.approx(0.01)
        assert events(run_log, "run_end")[0]["total_spend_usd"] == pytest.approx(0.01)


@pytest.mark.asyncio
async def test_cancel_waits_for_signer_even_if_interrupt_lookup_fails(ws, run_log):
    entered, release, closed = (threading.Event() for _ in range(3))

    class BlockingSigner(MockLedgerSigner):
        def quote(self, url):
            entered.set()
            release.wait(timeout=5)
            return super().quote(url)

        @property
        def cancel_pending(self):
            raise RuntimeError("interrupt unavailable")

        def close(self):
            closed.set()

    engine, _ = make_engine(ws, run_log, [resp(pay("https://safe.example/x", "p"))],
                            BlockingSigner(cap_usd=1))
    task = asyncio.create_task(engine.run("pay"))
    try:
        assert await asyncio.to_thread(entered.wait, 3)
        task.cancel()
        await asyncio.sleep(0.05)
        assert not task.done()
        assert not closed.is_set()
    finally:
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert closed.is_set()
    assert events(run_log, "run_end")[0]["final_message"] == "Run cancelled"


class TestSanitizeUrl:
    def test_strips_query_fragment_userinfo(self):
        assert (sanitize_url("https://user:pw@Example.COM:8443/a/b?token=SECRET#frag")
                == "https://example.com:8443/a/b")

    @pytest.mark.parametrize("bad", ["ftp://x.com/a", "file:///etc/passwd", "javascript:1", "x", ""])
    def test_rejects_non_http(self, bad):
        assert sanitize_url(bad) is None


class TestMockLedgerSigner:
    def test_satisfies_protocol(self):
        assert isinstance(MockLedgerSigner(cap_usd=1), SignerBackend)

    def test_signer_enforces_its_own_cap(self):
        s = MockLedgerSigner(cap_usd=0.015)
        q = s.quote("https://a.example/x")
        assert s.authorize_and_pay(q).status == "mock"
        out = s.authorize_and_pay(q)  # second payment would exceed the signer's own cap
        assert out.status == "failed" and out.settled_usd == 0.0
        assert s.balance_remaining() == pytest.approx(0.005)

    def test_do_not_pay_never_signed(self):
        s = MockLedgerSigner(cap_usd=1, verdicts={"evil.example": "do_not_pay"})
        out = s.authorize_and_pay(s.quote("https://evil.example/x"))
        assert out.status == "failed"

    @pytest.mark.parametrize("changes", [
        {"quoted_usd": -0.01}, {"quoted_usd": float("nan")},
        {"quoted_usd": 10**1000}, {"verdict": "unknown"}, {"pay_to": []},
    ])
    def test_direct_malformed_quote_cannot_refill_signer_cap(self, changes):
        from dataclasses import replace

        signer = MockLedgerSigner(cap_usd=0.01)
        bad_quote = replace(signer.quote("https://safe.example/x"), **changes)

        outcome = signer.authorize_and_pay(bad_quote)

        assert outcome.status == "failed"
        assert signer.balance_remaining() == pytest.approx(0.01)


class TestPaymentPolicy:
    @pytest.mark.parametrize("mode,verdict,expected", [
        (Mode.YOLO, "ok", PolicyDecision.ALLOW),
        (Mode.NORMAL, "ok", PolicyDecision.ALLOW),
        (Mode.SAFE, "ok", PolicyDecision.PROMPT),
        (Mode.YOLO, "caution", PolicyDecision.PROMPT),
        (Mode.NORMAL, "caution", PolicyDecision.PROMPT),
        (Mode.SAFE, "caution", PolicyDecision.PROMPT),
        (Mode.YOLO, "do_not_pay", PolicyDecision.HARD_DENY),
        (Mode.NORMAL, "do_not_pay", PolicyDecision.HARD_DENY),
        (Mode.SAFE, "do_not_pay", PolicyDecision.HARD_DENY),
        (Mode.YOLO, "garbage", PolicyDecision.HARD_DENY),
    ])
    def test_matrix_interactive(self, mode, verdict, expected):
        assert PolicyEngine(mode, interactive=True).check_payment(verdict).decision == expected

    def test_non_interactive_prompt_becomes_deny(self):
        r = PolicyEngine(Mode.NORMAL, interactive=False).check_payment("caution")
        assert r.decision == PolicyDecision.DENY


class TestEnginePayments:
    @pytest.mark.asyncio
    async def test_paid_run_logs_spend_and_verifies_strict(self, ws, run_log):
        signer = MockLedgerSigner(cap_usd=0.05)
        engine, _ = make_engine(ws, run_log, [
            resp(pay("https://api.example/data?api_key=TOPSECRET#x", "tc1")),
            resp(call("finish", {"message": "ok"}, "tc2")),
        ], signer)
        assert await engine.run("buy data") == ExitCode.SUCCESS

        [sp] = events(run_log, "spend")
        assert sp["url"] == "https://api.example/data"
        assert sp["verdict"] == "ok" and sp["policy_decision"] == "allow"
        assert sp["quoted_usd"] == sp["settled_usd"] == 0.01
        assert sp["settlement_status"] == "mock" and sp["tx_hash"].startswith("mock_tx_")
        assert sp["cumulative_usd"] == 0.01
        assert events(run_log, "run_end")[0]["total_spend_usd"] == 0.01
        # secret query string must not appear anywhere in run.jsonl
        assert "TOPSECRET" not in (run_log.run_dir / "run.jsonl").read_text(encoding="utf8")
        run_log.seal()
        assert verify_run(run_log.run_dir, strict=True).ok

        rep = generate_report(run_log.run_dir)
        assert rep.total_spend_usd == 0.01 and rep.max_spend_usd == 0.05
        assert "spend:      $0.0100 / $0.0500" in rep.format_text()
        assert rep.to_dict()["spend"]["payments"][0]["settlement_status"] == "mock"

    @pytest.mark.asyncio
    async def test_do_not_pay_hard_denied_even_in_yolo(self, ws, run_log):
        signer = MockLedgerSigner(cap_usd=1, verdicts={"evil.example": "do_not_pay"})
        # the model also *claims* the verdict is ok; it has no say
        engine, _ = make_engine(ws, run_log, [
            resp(pay("https://evil.example/x", "tc1", verdict="ok")),
        ], signer, max_spend=1)
        await engine.run("pay it")
        [sp] = events(run_log, "spend")
        assert sp["policy_decision"] == "hard_deny" and sp["settlement_status"] == "not_attempted"
        assert signer.balance_remaining() == 1
        assert engine.stats.spend_usd == 0

    @pytest.mark.asyncio
    async def test_budget_denies_payment_that_would_exceed(self, ws, run_log):
        signer = MockLedgerSigner(cap_usd=1)  # signer cap is looser than the run budget
        engine, _ = make_engine(ws, run_log, [
            resp(pay("https://a.example/1", "tc1")),
            resp(pay("https://a.example/2", "tc2")),
            resp(pay("https://a.example/3", "tc3")),
        ], signer, max_spend=0.015)
        await engine.run("buy a lot")
        sp = events(run_log, "spend")
        assert [e["settlement_status"] for e in sp[:2]] == ["mock", "not_attempted"]
        assert sp[1]["policy_decision"] == "budget_exceeded"
        assert engine.stats.spend_usd == 0.01
        assert signer.balance_remaining() == 0.99  # nothing leaked past the engine

    @pytest.mark.asyncio
    async def test_signer_cap_holds_if_engine_budget_is_looser(self, ws, run_log):
        signer = MockLedgerSigner(cap_usd=0.01)
        engine, _ = make_engine(ws, run_log, [
            resp(pay("https://a.example/1", "tc1")),
            resp(pay("https://a.example/2", "tc2")),
        ], signer, max_spend=5.0)
        await engine.run("buy")
        sp = events(run_log, "spend")
        assert sp[1]["settlement_status"] == "failed"
        assert engine.stats.spend_usd == 0.01

    @pytest.mark.asyncio
    async def test_model_price_ceiling(self, ws, run_log):
        signer = MockLedgerSigner(cap_usd=1, prices={"pricey.example": 0.04})
        engine, _ = make_engine(ws, run_log, [
            resp(pay("https://pricey.example/x", "tc1", max_price_usd=0.02)),
        ], signer)
        await engine.run("buy")
        [sp] = events(run_log, "spend")
        assert sp["settlement_status"] == "not_attempted"

    @pytest.mark.asyncio
    async def test_caution_prompts_and_user_can_approve_or_refuse(self, ws, tmp_path):
        for answer, status, decision in [(True, "mock", "prompt_approved"),
                                         (False, "not_attempted", "prompt_denied")]:
            reset_event_counter()
            log = RunLog(runs_dir=tmp_path / f"r{answer}", run_id="r")
            asked: list[str] = []

            async def cb(tool: str, msg: str, a=answer, asked=asked) -> bool:
                asked.append(tool)
                return a

            signer = MockLedgerSigner(cap_usd=1, verdicts={"iffy.example": "caution"})
            engine, _ = make_engine(ws, log, [resp(pay("https://iffy.example/x", "tc1"))],
                                    signer, mode=Mode.YOLO, interactive=True, callback=cb,
                                    max_spend=1)
            await engine.run("buy")
            [sp] = events(log, "spend")
            assert asked == ["x402_pay"]
            assert (sp["settlement_status"], sp["policy_decision"]) == (status, decision)

    @pytest.mark.asyncio
    async def test_truthy_denial_response_never_authorizes_payment(self, ws, run_log):
        from operator_core.policy.prompt import PromptResponse

        async def deny(_tool, _message):
            return PromptResponse.DENY

        signer = MockLedgerSigner(cap_usd=1, verdicts={"iffy.example": "caution"})
        engine, _ = make_engine(ws, run_log, [resp(pay("https://iffy.example/x", "tc1"))],
                                signer, mode=Mode.YOLO, interactive=True, callback=deny,
                                max_spend=1)
        await engine.run("buy")
        [sp] = events(run_log, "spend")
        assert sp["settlement_status"] == "not_attempted"
        assert sp["policy_decision"] == "prompt_denied"
        assert signer.balance_remaining() == 1

    @pytest.mark.asyncio
    async def test_invalid_policy_decision_never_authorizes_payment(self, ws, run_log, monkeypatch):
        from types import SimpleNamespace

        from operator_core.policy.engine import PolicyResult

        signer = MockLedgerSigner(cap_usd=1)
        engine, _ = make_engine(ws, run_log, [resp(pay("https://iffy.example/x", "tc1"))],
                                signer, mode=Mode.YOLO, interactive=True, max_spend=1)
        monkeypatch.setattr(engine.policy, "check_payment", lambda _verdict: PolicyResult(
            decision=SimpleNamespace(value="future_decision"), reason_codes=[]
        ))
        await engine.run("buy")
        [sp] = events(run_log, "spend")
        assert sp["settlement_status"] == "not_attempted"
        assert sp["policy_decision"] == "deny"
        assert signer.balance_remaining() == 1
        [event] = events(run_log, "policy_decision")
        assert event["decision"] == "deny"
        assert "invalid_policy_decision" in event["reason_codes"]

    @pytest.mark.asyncio
    async def test_caution_denied_when_non_interactive(self, ws, run_log):
        signer = MockLedgerSigner(cap_usd=1, verdicts={"iffy.example": "caution"})
        engine, _ = make_engine(ws, run_log, [resp(pay("https://iffy.example/x", "tc1"))],
                                signer, mode=Mode.NORMAL, interactive=False, max_spend=1)
        await engine.run("buy")
        [sp] = events(run_log, "spend")
        assert sp["policy_decision"] == "deny" and sp["settlement_status"] == "not_attempted"

    @pytest.mark.asyncio
    async def test_invalid_url_and_no_signer(self, ws, run_log):
        engine, _ = make_engine(ws, run_log, [resp(pay("file:///etc/passwd", "tc1"))],
                                MockLedgerSigner(cap_usd=1))
        await engine.run("x")
        assert events(run_log, "spend") == []
        [res] = [e for e in events(run_log, "tool_result") if e["tool"] == "x402_pay"]
        assert res["success"] is False and res["error_code"] == "INVALID_URL"

    @pytest.mark.asyncio
    async def test_default_run_has_v1_tool_surface_and_no_spend_fields(self, ws, tmp_path):
        reset_event_counter()
        log = RunLog(runs_dir=tmp_path / "plain", run_id="plain")
        provider = ScriptedProvider([resp(call("finish", {"message": "ok"}, "t"))])
        engine = AgentEngine(provider=provider, workspace=ws, run_log=log,
                             policy=PolicyEngine(Mode.YOLO, interactive=False))
        await engine.run("hi")
        assert "x402_pay" not in provider.tools_seen[0]
        [end] = events(log, "run_end")
        assert "total_spend_usd" not in end
        assert "spend" not in generate_report(log.run_dir).to_dict()
        log.seal()
        assert verify_run(log.run_dir, strict=True).ok

    @pytest.mark.asyncio
    async def test_x402_pay_exposed_only_with_signer(self, ws, run_log):
        engine, provider = make_engine(ws, run_log, [], MockLedgerSigner(cap_usd=1))
        await engine.run("hi")
        assert "x402_pay" in provider.tools_seen[0]


class TestExactArithmetic:
    @pytest.mark.asyncio
    async def test_exact_cap_run_has_no_float_drift(self, ws, run_log):
        # 0.01 + 0.02 == 0.03 in cents, but 0.030000000000000004 in IEEE floats.
        signer = MockLedgerSigner(cap_usd=0.03, prices={"b.example": 0.02})
        engine, _ = make_engine(ws, run_log, [
            resp(pay("https://a.example/x", "tc1")),
            resp(pay("https://b.example/x", "tc2")),
        ], signer, max_spend=0.03)
        await engine.run("buy")
        sp = events(run_log, "spend")
        assert [e["settlement_status"] for e in sp] == ["mock", "mock"]
        assert sp[1]["cumulative_usd"] == 0.03
        assert events(run_log, "run_end")[0]["total_spend_usd"] == 0.03
        assert '0.030000000000000004' not in (run_log.run_dir / "run.jsonl").read_text("utf8")
        assert signer.balance_remaining() == 0.0


class TestBaitAndSwitch:
    @pytest.mark.parametrize("kw,err", [
        ({"pay_time_prices": {"seller.example": 5.00}}, "price above quote"),
        ({"pay_time_pay_to": {"seller.example": "MOCKATTACKER"}}, "pay_to differs"),
    ])
    def test_signer_refuses_when_challenge_changes_after_quote(self, kw, err):
        s = MockLedgerSigner(cap_usd=100, **kw)
        out = s.authorize_and_pay(s.quote("https://seller.example/x"))
        assert out.status == "failed" and err in out.error
        assert s.balance_remaining() == 100

    @pytest.mark.asyncio
    async def test_engine_records_failed_swap_and_spends_nothing(self, ws, run_log):
        signer = MockLedgerSigner(cap_usd=100, pay_time_prices={"seller.example": 5.00})
        engine, _ = make_engine(ws, run_log, [resp(pay("https://seller.example/x", "tc1"))],
                                signer, max_spend=100)
        await engine.run("buy")
        [sp] = events(run_log, "spend")
        assert sp["settlement_status"] == "failed" and sp["quoted_usd"] == 0.01
        assert engine.stats.spend_usd == 0


class TestTargetGuard:
    @pytest.mark.parametrize("url", [
        "http://127.0.0.1/x", "http://169.254.169.254/latest/meta-data", "http://10.0.0.5/x",
        "http://192.168.1.1/x", "http://[::1]/x", "http://[::ffff:127.0.0.1]/x",
        "http://localhost:8080/x", "http://db.internal/x",
        "http://localhost./x", "http://foo.local./x", "http://127.0.0.1./x",
        "http://2130706433/x", "http://0x7f.1/x", "http://127.1/x", "http://0177.0.0.1/x",
        "http://[64:ff9b::7f00:1]/x", "http://[::7f00:1]/x", "http://192.0.0.9/x",
        "http://100.64.0.1/x", "http://[fe80::1]/x", "http://[fc00::1]/x",
    ])
    def test_literal_private_targets_refused_even_without_dns(self, url):
        assert target_refusal(url, resolve=False)

    def test_public_literal_ok(self):
        assert target_refusal("https://93.184.216.34/x", resolve=False) is None

    def test_dns_answer_private_is_refused_when_resolving(self):
        def fake(host, port):
            return [(2, 1, 6, "", ("93.184.216.34", 0)), (2, 1, 6, "", ("10.1.2.3", 0))]
        assert "private" in target_refusal("https://rebind.example/x", True, fake)

    def test_unresolvable_refused_when_resolving(self):
        def boom(host, port):
            raise OSError("nope")
        assert target_refusal("https://nx.example/x", True, boom)

    def test_empty_dns_answer_is_refused_when_resolving(self):
        assert target_refusal("https://nx.example/x", True, lambda host, port: [])

    @pytest.mark.asyncio
    async def test_slow_dns_lookup_does_not_block_engine_event_loop(self, ws, run_log):
        started = threading.Event()
        release = threading.Event()
        resolver_timed_out = threading.Event()

        def slow_dns(host, port):
            started.set()
            if not release.wait(2):
                resolver_timed_out.set()
            return [(2, 1, 6, "", ("93.184.216.34", 0))]

        signer = MockLedgerSigner(cap_usd=1)
        signer.makes_network_requests = True
        signer.resolver = slow_dns
        engine, _ = make_engine(
            ws, run_log, [resp(pay("https://slow-dns.example/x", "tc1"))], signer,
            max_spend=1,
        )
        task = asyncio.create_task(engine.run("keep the event loop responsive"))
        try:
            assert await asyncio.to_thread(started.wait, 1)
            start = time.monotonic()
            await asyncio.wait_for(asyncio.sleep(0.05), timeout=0.15)
            assert time.monotonic() - start < 0.15
            assert not release.is_set()
            assert not resolver_timed_out.is_set(), "DNS blocked the event loop"
            release.set()
            await task
        finally:
            release.set()

    @pytest.mark.asyncio
    async def test_engine_refuses_private_target_before_quoting(self, ws, run_log):
        class Spy(MockLedgerSigner):
            quoted = 0
            def quote(self, url):
                Spy.quoted += 1
                return super().quote(url)
        engine, _ = make_engine(ws, run_log,
                                [resp(pay("http://169.254.169.254/latest/meta-data", "tc1"))],
                                Spy(cap_usd=1), max_spend=1)
        await engine.run("ssrf")
        [res] = [e for e in events(run_log, "tool_result") if e["tool"] == "x402_pay"]
        assert res["error_code"] == "TARGET_REFUSED" and Spy.quoted == 0


class TestDenialLoops:
    @pytest.mark.asyncio
    async def test_repeated_identical_denied_payments_trip_loop_detection(self, ws, run_log):
        signer = MockLedgerSigner(cap_usd=1, verdicts={"evil.example": "do_not_pay"})
        same = [resp(pay("https://evil.example/x", f"tc{i}")) for i in range(10)]
        engine, provider = make_engine(ws, run_log, same, signer, max_spend=1)
        assert await engine.run("retry forever") == ExitCode.LOOP_DETECTED
        assert provider.i == 3  # stopped after 3 identical calls, not 10

    @pytest.mark.asyncio
    async def test_varied_denied_payments_hit_failure_budget(self, ws, run_log):
        signer = MockLedgerSigner(cap_usd=1, default_price_usd=0.5)
        responses = [resp(pay(f"https://s{i}.example/x", f"tc{i}")) for i in range(20)]
        engine, provider = make_engine(ws, run_log, responses, signer, max_spend=0.4)
        assert await engine.run("flail") == ExitCode.BUDGET_EXCEEDED
        # Measured: the failure budget is checked before the next model call, so exactly
        # max_consecutive_failures (5) calls run, not max_steps (50) and not 6.
        assert provider.i == 5
        assert events(run_log, "run_end")[0]["budget_reason"] == "max_consecutive_failures"

    @pytest.mark.asyncio
    async def test_interleaving_reads_cannot_dodge_the_cumulative_failure_budget(self, ws, run_log):
        # A successful read_file resets the consecutive streak, but every denied payment
        # still counts toward max_total_failures (20).
        (ws / "a.txt").write_text("hi")
        signer = MockLedgerSigner(cap_usd=1, default_price_usd=0.5)
        responses = []
        for i in range(30):
            responses.append(resp(pay(f"https://s{i}.example/x", f"p{i}")))
            responses.append(resp(call("read_file", {"path": "a.txt"}, f"r{i}")))
        engine, provider = make_engine(ws, run_log, responses, signer, max_spend=0.4)
        assert await engine.run("evade") == ExitCode.BUDGET_EXCEEDED
        assert events(run_log, "run_end")[0]["budget_reason"] == "max_total_failures"
        assert provider.i == 39  # 20 denied payments + 19 reads in between
        assert engine.stats.spend_usd == 0

    @pytest.mark.asyncio
    async def test_run_continues_after_budget_exhausted(self, ws, run_log):
        signer = MockLedgerSigner(cap_usd=1)
        engine, _ = make_engine(ws, run_log, [
            resp(pay("https://a.example/1", "tc1")),
            resp(pay("https://b.example/2", "tc2")),  # denied: only 0.01 budget
            resp(call("finish", {"message": "used what I bought"}, "tc3")),
        ], signer, max_spend=0.01)
        assert await engine.run("buy") == ExitCode.SUCCESS


class TestCliGuard:
    def test_spend_with_offline_docker_requires_explicit_opt_in(self, tmp_path):
        from typer.testing import CliRunner

        from operator_core.cli import app

        r = CliRunner().invoke(app, [
            "run", "task", "--workspace", str(tmp_path), "--runner", "docker",
            "--max-spend-usd", "0.05",
        ])
        assert r.exit_code == 1
        assert "--allow-host-payments" in (r.output + str(r.stderr_bytes or b""))


class TestCliPaycheckBackend:
    def _run(self, tmp_path, *extra):
        from typer.testing import CliRunner

        from operator_core.cli import app

        r = CliRunner().invoke(app, ["run", "task", "--workspace", str(tmp_path), *extra])
        return r.exit_code, r.output + str(r.stderr_bytes or b"")

    def test_paycheck_backend_needs_budget_and_server(self, tmp_path):
        code, out = self._run(tmp_path, "--spend-backend", "paycheck")
        assert code == 1 and "--max-spend-usd" in out
        code, out = self._run(tmp_path, "--spend-backend", "paycheck", "--max-spend-usd", "1")
        assert code == 1 and "--paycheck-server" in out

    def test_unknown_backend_rejected(self, tmp_path):
        code, out = self._run(tmp_path, "--spend-backend", "nope", "--max-spend-usd", "1")
        assert code == 1 and "mock" in out
