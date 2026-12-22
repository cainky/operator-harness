"""A signer's settlement report is read conservatively.

The signer may be a separate process (step 3b). Before: settled_usd=-5 gave the
budget $5 back; NaN/inf raised after the payment call, so no spend event was
written; an unknown status counted as $0 spent.
"""

from __future__ import annotations

import asyncio

import pytest

from operator_core.engine import AgentEngine, BudgetConfig
from operator_core.events import reset_event_counter
from operator_core.policy.engine import Mode, PolicyEngine
from operator_core.run_log import RunLog
from operator_core.spend import MockLedgerSigner, PayOutcome
from tests.test_spend import ScriptedProvider, events, pay, resp

URL = "https://api.example/data"


class LyingSigner:
    """Quotes like the mock ledger, then reports whatever outcome it was given."""

    def __init__(self, outcome):
        self._mock = MockLedgerSigner(cap_usd=100)
        self._outcome = outcome
        self.paid = 0

    def quote(self, url):
        return self._mock.quote(url)

    def authorize_and_pay(self, quote):
        self.paid += 1
        return self._outcome


def _run(tmp_path, outcome, calls=2, max_spend=0.05):
    reset_event_counter()
    ws = tmp_path / "ws"
    ws.mkdir(parents=True)
    log = RunLog(runs_dir=tmp_path / "runs", run_id="r", config={})
    signer = LyingSigner(outcome)
    engine = AgentEngine(
        provider=ScriptedProvider([resp(pay(URL, f"tc{i}")) for i in range(calls)]),
        workspace=ws, run_log=log, policy=PolicyEngine(mode=Mode.YOLO, interactive=False),
        budget=BudgetConfig(max_spend_usd=max_spend), signer=signer,
    )
    asyncio.run(engine.run("pay"))
    return engine, signer, events(log, "spend")


@pytest.mark.parametrize("bad", [
    -5.0, float("nan"), float("inf"), float("-inf"), "0.01", None, True, 10**1000,
])
def test_bad_settled_amount_is_a_mismatch_charged_at_quote(tmp_path, bad):
    engine, signer, spends = _run(tmp_path, PayOutcome("settled", settled_usd=bad), calls=1)
    assert signer.paid == 1
    assert len(spends) == 1, "spend event must be written even for a garbage report"
    ev = spends[0]
    assert ev["settlement_status"] == "mismatch"
    assert ev["settled_usd"] == ev["quoted_usd"] > 0
    assert engine._stats.spend_micro > 0


def test_negative_settlement_never_refills_the_budget(tmp_path):
    # Quote is $0.01 (mock ledger default); budget $0.05. With refunds a model could
    # pay forever; with conservative accounting it stops at the cap.
    engine, signer, spends = _run(tmp_path, PayOutcome("settled", settled_usd=-5.0),
                                  calls=20, max_spend=0.05)
    assert signer.paid <= 5
    assert all(ev["settled_usd"] >= 0 for ev in spends)


@pytest.mark.parametrize("status", ["refunded", "", None, 3, "SETTLED"])
def test_unknown_status_counts_as_spent(tmp_path, status):
    engine, _, spends = _run(tmp_path, PayOutcome(status, settled_usd=0.0), calls=1)
    assert spends[0]["settlement_status"] == "mismatch"
    assert engine._stats.spend_micro == 10_000  # the $0.01 quote


@pytest.mark.parametrize("status", ["settled", "mismatch"])
def test_underreported_spent_amount_cannot_refill_budget(tmp_path, status):
    engine, signer, spends = _run(
        tmp_path, PayOutcome(status, settled_usd=0.0), calls=2, max_spend=0.01
    )
    assert signer.paid == 1
    assert len(spends) == 2
    assert spends[0]["settlement_status"] == "mismatch"
    assert spends[0]["settled_usd"] == spends[0]["quoted_usd"] == 0.01
    assert spends[1]["settlement_status"] == "not_attempted"
    assert engine._stats.spend_micro == 10_000


def test_failed_status_is_trusted_as_zero(tmp_path):
    engine, _, spends = _run(tmp_path, PayOutcome("failed", error="declined"), calls=1)
    assert spends[0]["settlement_status"] == "failed"
    assert engine._stats.spend_micro == 0


@pytest.mark.parametrize("status", ["failed", "not_attempted"])
@pytest.mark.parametrize("reported", [0.001, 0.05])
def test_no_spend_status_with_positive_amount_becomes_charged_mismatch(
    tmp_path, status, reported
):
    engine, _, spends = _run(
        tmp_path, PayOutcome(status, settled_usd=reported), calls=1
    )
    assert spends[0]["settlement_status"] == "mismatch"
    assert spends[0]["settled_usd"] == max(spends[0]["quoted_usd"], reported)
    assert engine._stats.spend_micro == round(max(0.01, reported) * 1_000_000)


@pytest.mark.parametrize("status", ["failed", "not_attempted"])
@pytest.mark.parametrize("reported", [None, "0", -1, float("nan"), float("inf")])
def test_no_spend_status_with_malformed_amount_is_charged_at_quote(
    tmp_path, status, reported
):
    engine, _, spends = _run(
        tmp_path, PayOutcome(status, settled_usd=reported), calls=1
    )
    assert spends[0]["settlement_status"] == "mismatch"
    assert spends[0]["settled_usd"] == spends[0]["quoted_usd"] == 0.01
    assert engine._stats.spend_micro == 10_000


def test_overlong_or_non_string_tx_hash_is_bounded(tmp_path):
    _, _, spends = _run(tmp_path, PayOutcome("settled", settled_usd=0.01,
                                             tx_hash="0x" + "a" * 10_000), calls=1)
    assert len(spends[0]["tx_hash"]) <= 200
    _, _, spends = _run(tmp_path / "b", PayOutcome("settled", settled_usd=0.01,
                                                   tx_hash={"x": 1}), calls=1)
    assert spends[0].get("tx_hash") is None  # None is omitted from the log


def test_invalid_unicode_transaction_identifier_does_not_hide_settlement(tmp_path):
    engine, signer, spends = _run(
        tmp_path, PayOutcome("settled", settled_usd=0.01, tx_hash="bad\ud800id"), calls=1
    )
    assert signer.paid == 1
    assert spends[0]["settlement_status"] == "settled"
    assert spends[0]["settled_usd"] == 0.01
    assert spends[0].get("tx_hash") is None
    assert engine._stats.spend_micro == 10_000


def test_invalid_unicode_settlement_error_is_safe_to_report(tmp_path):
    engine, signer, spends = _run(
        tmp_path, PayOutcome("failed", error="bad\ud800message"), calls=1
    )
    assert signer.paid == 1
    assert spends[0]["settlement_status"] == "failed"
    tool_results = events(engine.run_log, "tool_result")
    payment_result = next(event for event in tool_results if event.get("tool") == "x402_pay")
    assert payment_result["error_code"] == "PAYMENT_FAILED"


def test_settlement_error_does_not_leak_recognized_credentials(tmp_path):
    secret = "ghp_" + "A" * 36
    engine, _, _ = _run(tmp_path, PayOutcome("failed", error=f"provider token {secret}"), calls=1)
    assert secret not in (engine.run_log.run_dir / "run.jsonl").read_text(encoding="utf-8")


def test_honest_settlement_unchanged(tmp_path):
    engine, _, spends = _run(tmp_path, PayOutcome("settled", settled_usd=0.01, tx_hash="0xabc"),
                             calls=1)
    assert spends[0]["settlement_status"] == "settled"
    assert spends[0]["settled_usd"] == 0.01 and spends[0]["tx_hash"] == "0xabc"


@pytest.mark.parametrize("field", ["status", "settled_usd"])
def test_unreadable_settlement_fields_charge_quote_and_prevent_repeat_payment(tmp_path, field):
    class BrokenOutcome:
        status = "settled"
        settled_usd = 0.01
        tx_hash = None

        def __getattribute__(self, name):
            if name == field:
                raise RuntimeError("unreadable settlement field")
            return object.__getattribute__(self, name)

    engine, signer, spends = _run(tmp_path, BrokenOutcome(), calls=2, max_spend=0.01)
    assert signer.paid == 1
    assert spends[0]["settlement_status"] == "mismatch"
    assert spends[0]["settled_usd"] == 0.01
    assert spends[1]["settlement_status"] == "not_attempted"
    assert engine.stats.spend_micro == 10_000


def test_unreadable_optional_settlement_identifier_keeps_settlement(tmp_path):
    class BrokenIdentifier:
        status = "settled"
        settled_usd = 0.01

        @property
        def tx_hash(self):
            raise RuntimeError("unreadable identifier")

    _, signer, spends = _run(tmp_path, BrokenIdentifier(), calls=1)
    assert signer.paid == 1
    assert spends[0]["settlement_status"] == "settled"
    assert spends[0].get("tx_hash") is None


def test_unusable_settlement_status_is_charged_at_quote(tmp_path):
    class UnhashableStatus(str):
        __hash__ = None

    engine, signer, spends = _run(
        tmp_path, PayOutcome(UnhashableStatus("settled"), settled_usd=0.01), calls=2, max_spend=0.01
    )
    assert signer.paid == 1
    assert spends[0]["settlement_status"] == "mismatch"
    assert engine.stats.spend_micro == 10_000


def test_unreadable_settlement_error_still_reports_failure(tmp_path):
    class BrokenError:
        status = "failed"
        settled_usd = 0.0
        tx_hash = None

        @property
        def error(self):
            raise RuntimeError("unreadable error")

    engine, _, spends = _run(tmp_path, BrokenError(), calls=1)
    assert spends[0]["settlement_status"] == "failed"
    result = next(e for e in events(engine.run_log, "tool_result") if e.get("tool") == "x402_pay")
    assert result["error_code"] == "PAYMENT_FAILED"


# --- quotes ------------------------------------------------------------------

class QuoteSigner(LyingSigner):
    def __init__(self, make_quote):
        super().__init__(PayOutcome("mock", settled_usd=0.01))
        self._make_quote = make_quote

    def quote(self, url):
        return self._make_quote(self._mock.quote(url))


def _q(base, **changes):
    from dataclasses import replace
    return replace(base, **changes)


def test_unreadable_quote_is_denied_and_logged(tmp_path):
    class BrokenQuote:
        @property
        def verdict(self):
            raise RuntimeError("unreadable quote")

    ws = tmp_path / "ws"
    ws.mkdir()
    log = RunLog(runs_dir=tmp_path / "runs", run_id="r", config={})
    signer = QuoteSigner(lambda q: BrokenQuote())
    engine = AgentEngine(
        provider=ScriptedProvider([resp(pay(URL, "tc0"))]), workspace=ws, run_log=log,
        policy=PolicyEngine(mode=Mode.YOLO, interactive=False),
        budget=BudgetConfig(max_spend_usd=0.05), signer=signer,
    )
    asyncio.run(engine.run("pay"))
    assert signer.paid == 0
    assert events(log, "spend")[0]["verdict"] == "do_not_pay"


@pytest.mark.parametrize("change", [
    {"quoted_usd": "0.01"}, {"quoted_usd": None}, {"quoted_usd": float("nan")},
    {"quoted_usd": -1.0}, {"quoted_usd": True}, {"quoted_usd": 10**1000},
    {"verdict": ["ok"]}, {"verdict": None}, {"verdict": "OK"},
    {"network": None}, {"network": ""}, {"network": " "},
    {"network": "bad\ud800network"}, {"pay_to": "bad\ud800recipient"},
    {"pay_to": 123}, {"pay_to": ""}, {"pay_to": " "}, {"pay_to": "x" * 500},
    {"url": "https://169.254.169.254/latest/meta-data"},  # signer "followed a redirect"
])
def test_malformed_quote_is_never_paid_and_always_logged(tmp_path, change):
    reset_event_counter()
    ws = tmp_path / "ws"
    ws.mkdir()
    log = RunLog(runs_dir=tmp_path / "runs", run_id="r", config={})
    signer = QuoteSigner(lambda q: _q(q, **change))
    engine = AgentEngine(
        provider=ScriptedProvider([resp(pay(URL, "tc0"))]),
        workspace=ws, run_log=log, policy=PolicyEngine(mode=Mode.YOLO, interactive=False),
        budget=BudgetConfig(max_spend_usd=0.05), signer=signer,
    )
    asyncio.run(engine.run("pay"))
    assert signer.paid == 0
    spends = events(log, "spend")
    assert len(spends) == 1
    assert spends[0]["verdict"] == "do_not_pay"
    assert spends[0]["url"] == URL
    assert len(spends[0]["pay_to"]) <= 128


def test_well_formed_quote_still_pays(tmp_path):
    reset_event_counter()
    ws = tmp_path / "ws"
    ws.mkdir()
    log = RunLog(runs_dir=tmp_path / "runs", run_id="r", config={})
    signer = QuoteSigner(lambda q: q)
    engine = AgentEngine(
        provider=ScriptedProvider([resp(pay(URL, "tc0"))]),
        workspace=ws, run_log=log, policy=PolicyEngine(mode=Mode.YOLO, interactive=False),
        budget=BudgetConfig(max_spend_usd=0.05), signer=signer,
    )
    asyncio.run(engine.run("pay"))
    assert signer.paid == 1
