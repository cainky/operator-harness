"""Quote backend that asks a local paycheck-mcp server about a seller before paying.

``PaycheckSigner`` talks to `paycheck-mcp <https://github.com/cainky/paycheck-mcp>`_ over
stdio (newline-delimited JSON-RPC), calls its read-only ``check_x402_endpoint`` tool, and
turns the answer into a ``Quote``. paycheck sends one unpaid request to the seller and
refuses private addresses itself.

**Settlement is still a mock.** No key exists anywhere in this process or in paycheck, and
``authorize_and_pay`` only books the payment against an in-memory ledger. It exists so the
verdict, price, and policy plumbing can be tested against real x402 sellers before any
signer holds money. A real signer runs in a separate OS process behind the same protocol.

Everything paycheck returns is treated as untrusted text: types are checked, numbers must
be finite, strings are length-capped, and anything unexpected becomes ``do_not_pay``.
"""

from __future__ import annotations

import json
import math
import os
import queue
import socket
import subprocess
import threading
import time
from collections.abc import Sequence
from typing import Any

from operator_core.spend import (
    VERDICT_CAUTION,
    VERDICT_DO_NOT_PAY,
    VERDICT_OK,
    VERDICTS,
    MockLedgerSigner,
    PayOutcome,
    Quote,
)
from operator_core.tools._proctree import ProcessTree, popen_flags

_PROTOCOL_VERSION = "2024-11-05"
_MAX_FINDINGS = 8
_MAX_FIELD = 128
_MAX_RESPONSE_LINE_BYTES = 1_000_000
_MAX_QUEUED_LINES = 32
_MAX_JSON_DEPTH = 128
_SAFE_ENV_KEYS = ("PATH", "SYSTEMROOT", "TEMP", "TMP", "HOME", "USERPROFILE", "LANG", "NODE_OPTIONS")


def _check_json_depth(line: bytes) -> None:
    """Bound nesting before the JSON decoder, regardless of Python's recursion limit."""
    depth = 0
    quoted = escaped = False
    for ch in line:
        if quoted:
            if escaped:
                escaped = False
            elif ch == 92:  # backslash
                escaped = True
            elif ch == 34:
                quoted = False
        elif ch == 34:
            quoted = True
        elif ch in (91, 123):  # [ {
            depth += 1
            if depth > _MAX_JSON_DEPTH:
                raise PaycheckUnavailable("paycheck server returned excessively nested JSON")
        elif ch in (93, 125):
            depth -= 1


class PaycheckUnavailable(RuntimeError):
    """The paycheck server could not be started or did not answer in time."""


class _StdioMcpClient:
    """Minimal MCP-over-stdio client: one request at a time, with timeouts."""

    def __init__(self, command: Sequence[str], timeout_s: float) -> None:
        self._command = list(command)
        self._timeout_s = timeout_s
        self._proc: subprocess.Popen[bytes] | None = None
        self._tree: ProcessTree | None = None
        self._lines: queue.Queue[bytes | None] = queue.Queue(maxsize=_MAX_QUEUED_LINES)
        self._next_id = 0
        self._lock = threading.Lock()

    @staticmethod
    def _child_env() -> dict[str, str]:
        # The child needs a working Node, not the operator's API keys or tokens.
        return {k: v for k, v in os.environ.items() if k.upper() in _SAFE_ENV_KEYS}

    def _start(self) -> None:
        flags, start_new_session = popen_flags()
        try:
            self._proc = subprocess.Popen(
                self._command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                env=self._child_env(),
                creationflags=flags,
                start_new_session=start_new_session,
            )
        except (OSError, ValueError) as exc:
            raise PaycheckUnavailable(f"cannot start paycheck server: {type(exc).__name__}") from exc
        self._tree = ProcessTree(self._proc)
        self._lines = queue.Queue(maxsize=_MAX_QUEUED_LINES)
        threading.Thread(target=self._pump, args=(self._proc, self._lines), daemon=True).start()
        self._request_locked("initialize", {
            "protocolVersion": _PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {"name": "operator-harness", "version": "0"},
        })
        self._send({"jsonrpc": "2.0", "method": "notifications/initialized"})

    @staticmethod
    def _pump(proc: subprocess.Popen[bytes], lines: queue.Queue[bytes | None]) -> None:
        assert proc.stdout is not None
        try:
            while line := proc.stdout.readline(_MAX_RESPONSE_LINE_BYTES + 1):
                if len(line) > _MAX_RESPONSE_LINE_BYTES:
                    break
                lines.put_nowait(line)
        except (OSError, ValueError, queue.Full):
            pass
        finally:
            # Overflow or oversized output fails closed. Never block the reader
            # thread on an inbox that the request has stopped consuming.
            try:
                lines.put_nowait(None)
            except queue.Full:
                while True:
                    try:
                        lines.get_nowait()
                    except queue.Empty:
                        break
                lines.put_nowait(None)

    def _send(self, message: dict[str, Any], *, deadline: float | None = None) -> None:
        assert self._proc is not None and self._proc.stdin is not None
        deadline = deadline if deadline is not None else time.monotonic() + self._timeout_s
        data = (json.dumps(message) + "\n").encode("utf-8")
        if len(data) > _MAX_RESPONSE_LINE_BYTES:
            raise PaycheckUnavailable("paycheck request is too large")
        stream = self._proc.stdin
        sent: queue.Queue[Exception | None] = queue.Queue(maxsize=1)

        def write() -> None:
            try:
                stream.write(data)
                stream.flush()
            except (OSError, ValueError) as exc:
                sent.put_nowait(exc)
            else:
                sent.put_nowait(None)

        # A server that stops reading stdin must not stall the harness in write().
        # On timeout, call_tool kills the process tree, releasing any blocked writer.
        threading.Thread(target=write, daemon=True).start()
        try:
            error = sent.get(timeout=max(0, deadline - time.monotonic()))
        except queue.Empty as exc:
            raise PaycheckUnavailable("paycheck server timed out writing request") from exc
        if error is not None:
            raise PaycheckUnavailable("paycheck server closed its input") from error

    def _request_locked(self, method: str, params: dict[str, Any]) -> Any:
        self._next_id += 1
        request_id = self._next_id
        deadline = time.monotonic() + self._timeout_s
        self._send({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params},
                   deadline=deadline)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise PaycheckUnavailable("paycheck server timed out")
            try:
                line = self._lines.get(timeout=remaining)
            except queue.Empty as exc:
                raise PaycheckUnavailable("paycheck server timed out") from exc
            if line is None:
                raise PaycheckUnavailable("paycheck server exited")
            _check_json_depth(line)
            try:
                message = json.loads(line)
            except RecursionError as exc:
                raise PaycheckUnavailable("paycheck server returned excessively nested JSON") from exc
            except ValueError:
                continue  # ignore stray non-JSON output
            if not isinstance(message, dict) or message.get("id") != request_id:
                continue
            if "error" in message:
                raise PaycheckUnavailable("paycheck server returned an error")
            if time.monotonic() > deadline:
                raise PaycheckUnavailable("paycheck server timed out")
            return message.get("result")

    def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        """Call an MCP tool; (re)starts the server if it is not running."""
        with self._lock:
            try:
                if self._proc is None or self._proc.poll() is not None:
                    self._stop()
                    self._start()
                return self._request_locked("tools/call", {"name": name, "arguments": arguments})
            except PaycheckUnavailable:
                self._stop()  # next call starts a fresh server
                raise

    def _stop(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        if self._tree is not None:
            self._tree.kill_all()
            self._tree = None
        # Kill first: closing stdout while the reader thread is blocked in read() would
        # wait for that read to finish.
        try:
            proc.terminate()
            proc.wait(timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            proc.kill()
        for stream in (proc.stdin, proc.stdout):
            try:
                if stream:
                    stream.close()
            except OSError:
                pass

    def close(self) -> None:
        with self._lock:
            self._stop()


def _do_not_pay(url: str, *findings: str) -> Quote:
    return Quote(url=url, verdict=VERDICT_DO_NOT_PAY, quoted_usd=0.0, network="", pay_to="",
                 findings=tuple(findings))


def _clean(value: Any, limit: int = 128) -> str:
    return value[:limit] if isinstance(value, str) else ""


def parse_check_result(url: str, result: Any) -> Quote:
    """Turn a ``check_x402_endpoint`` tool result into a Quote (untrusted input).

    Never raises: anything unexpected becomes ``do_not_pay``.
    """
    try:
        return _parse_check_result(url, result)
    except Exception:  # noqa: BLE001 - hostile input must not crash the tool
        return _do_not_pay(url, "unreadable_paycheck_result")


def _valid_str(value: Any, limit: int) -> bool:
    return isinstance(value, str) and 0 < len(value) <= limit


def _parse_check_result(url: str, result: Any) -> Quote:
    try:
        content = result["content"]
        doc = json.loads(content[0]["text"])
    except (KeyError, IndexError, TypeError, ValueError):
        return _do_not_pay(url, "unreadable_paycheck_result")
    if not isinstance(doc, dict):
        return _do_not_pay(url, "unreadable_paycheck_result")

    verdict = doc.get("verdict")
    if verdict not in VERDICTS:
        return _do_not_pay(url, "unknown_verdict")

    raw_findings = doc.get("findings")
    findings = tuple(
        _clean(f.get("code"), 48)
        for f in (raw_findings if isinstance(raw_findings, list) else [])[:_MAX_FINDINGS]
        if isinstance(f, dict) and _clean(f.get("code"), 48)
    )

    # An offer is payable only if its recipient and network are plain strings we can
    # pin exactly: no blanking, no truncation.
    offers = doc.get("offers")
    usable = [
        o for o in (offers if isinstance(offers, list) else [])
        if isinstance(o, dict) and o.get("usable") is not False
        and _valid_str(o.get("payTo"), _MAX_FIELD) and _valid_str(o.get("network"), _MAX_FIELD)
    ]

    def price(offer: dict[str, Any]) -> float | None:
        amount = offer.get("amountUsd")
        if isinstance(amount, bool) or not isinstance(amount, (int, float)):
            return None
        try:
            value = float(amount)
        except OverflowError:
            return None
        return value if math.isfinite(value) and value >= 0 else None

    priced = [(price(o), o) for o in usable]
    priced = [(p, o) for p, o in priced if p is not None]
    if not priced:
        if verdict == VERDICT_OK:
            # paycheck found nothing payable: do not invent a price.
            return _do_not_pay(url, "no_priced_offer", *findings)
        return Quote(url=url, verdict=verdict, quoted_usd=0.0, network="", pay_to="",
                     findings=findings)

    cheapest_price, cheapest = min(priced, key=lambda po: po[0])
    return Quote(
        url=url,
        verdict=verdict,
        quoted_usd=round(cheapest_price, 6),
        network=cheapest["network"],
        pay_to=cheapest["payTo"],
        findings=findings,
    )


class PaycheckSigner:
    """SignerBackend: real pre-flight checks via paycheck-mcp, mock settlement."""

    makes_network_requests = True

    def __init__(
        self,
        cap_usd: float,
        server_command: Sequence[str],
        timeout_s: float = 30.0,
        resolver: Any = None,
    ) -> None:
        # DNS resolver the engine uses for its private-address check (injectable for tests).
        self.resolver = resolver or socket.getaddrinfo
        self._client = _StdioMcpClient(server_command, timeout_s)
        self._ledger = MockLedgerSigner(cap_usd=cap_usd, network="paycheck-mock")

    def quote(self, url: str) -> Quote:
        try:
            result = self._client.call_tool(
                "check_x402_endpoint",
                {"url": url, "max_price_usd": self._ledger.balance_remaining()},
            )
        except PaycheckUnavailable as exc:
            return _do_not_pay(url, "paycheck_unavailable", str(exc)[:48])
        return parse_check_result(url, result)

    def authorize_and_pay(self, quote: Quote) -> PayOutcome:
        # Pinned quote + the ledger's own cap. No key exists, so settlement is mock.
        if quote.verdict == VERDICT_CAUTION or quote.verdict == VERDICT_OK:
            return self._ledger.authorize_and_pay(quote)
        return PayOutcome("failed", error="signer refused: do_not_pay")

    def balance_remaining(self) -> float:
        return self._ledger.balance_remaining()

    def close(self) -> None:
        self._client.close()
