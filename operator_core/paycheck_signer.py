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
from operator_core.tools.command import _kill_process_tree

_PROTOCOL_VERSION = "2024-11-05"
_MAX_FINDINGS = 8
_MAX_FIELD = 128
_MAX_RESPONSE_LINE_BYTES = 1_000_000
_MAX_QUEUED_LINES = 32
_MAX_JSON_STRUCTURAL_CHARS = 20_000
_MAX_JSON_DEPTH = 128
_READER_SHUTDOWN_TIMEOUT_S = 0.25
_SAFE_ENV_KEYS = ("PATH", "SYSTEMROOT", "TEMP", "TMP", "HOME", "USERPROFILE", "LANG")


def _check_json_complexity(line: bytes) -> None:
    """Bound bytes, nesting, and object count before JSON decoding allocates objects."""
    if len(line) > _MAX_RESPONSE_LINE_BYTES:
        raise PaycheckUnavailable("paycheck server returned an oversized JSON value")
    structural = 0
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
        elif ch in (91, 123, 93, 125, 44, 58):  # {}[] , :
            structural += 1
            if structural > _MAX_JSON_STRUCTURAL_CHARS:
                raise PaycheckUnavailable("paycheck server returned overly complex JSON")
            if ch in (91, 123):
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
        self._reader_thread: threading.Thread | None = None
        self._writer_thread: threading.Thread | None = None
        self._lines: queue.Queue[bytes | None] = queue.Queue(maxsize=_MAX_QUEUED_LINES)
        self._next_id = 0
        self._lock = threading.Lock()
        self._cleanup_failed = False
        self._interrupt_requested = threading.Event()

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
        # interrupt() can run after Popen has created the child but before this
        # thread publishes the returned handle in self._proc. Consume that
        # pending cancellation before attaching readers or sending a request.
        if self._interrupt_requested.is_set():
            self._stop()
            raise PaycheckUnavailable("paycheck server startup was interrupted")
        try:
            self._tree = ProcessTree(self._proc)
            self._lines = queue.Queue(maxsize=_MAX_QUEUED_LINES)
            self._reader_thread = threading.Thread(
                target=self._pump, args=(self._proc, self._lines), daemon=True
            )
            self._reader_thread.start()
            self._request_locked("initialize", {
                "protocolVersion": _PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "operator-harness", "version": "0"},
            })
            self._send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        except Exception as exc:
            try:
                self._stop()
            except Exception:
                pass
            if isinstance(exc, PaycheckUnavailable):
                raise
            raise PaycheckUnavailable(
                f"cannot initialize paycheck server: {type(exc).__name__}"
            ) from exc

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
        # Keep the thread handle: an escaped descendant can retain the pipe after
        # the direct child exits, so cleanup must not close the buffered stream while
        # this thread is blocked in write/flush.
        writer = threading.Thread(target=write, daemon=True)
        self._writer_thread = writer
        writer.start()
        try:
            error = sent.get(timeout=max(0, deadline - time.monotonic()))
        except queue.Empty as exc:
            raise PaycheckUnavailable("paycheck server timed out writing request") from exc
        if error is not None:
            raise PaycheckUnavailable("paycheck server closed its input") from error
        writer.join()
        if self._writer_thread is writer:
            self._writer_thread = None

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
            _check_json_complexity(line)
            try:
                message = json.loads(line)
            except RecursionError as exc:
                raise PaycheckUnavailable("paycheck server returned excessively nested JSON") from exc
            except ValueError:
                continue  # ignore stray non-JSON output
            # In Python, bool is a subclass of int (True == 1), and JSON can also
            # supply a float (2.0 == 2). JSON-RPC IDs here are generated integers;
            # accept only that exact type so malformed child output cannot forge a
            # response for the outstanding request.
            if (
                not isinstance(message, dict)
                or type(message.get("id")) is not int
                or message["id"] != request_id
            ):
                continue
            if (
                message.get("jsonrpc") != "2.0"
                or ("result" in message) == ("error" in message)
            ):
                raise PaycheckUnavailable("paycheck server returned an invalid JSON-RPC response")
            if "error" in message:
                raise PaycheckUnavailable("paycheck server returned an error")
            if time.monotonic() > deadline:
                raise PaycheckUnavailable("paycheck server timed out")
            return message.get("result")

    def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        """Call an MCP tool; (re)starts the server if it is not running."""
        with self._lock:
            if self._interrupt_requested.is_set():
                self._interrupt_requested.clear()
                raise PaycheckUnavailable("paycheck request was interrupted")
            try:
                if self._cleanup_failed and not self._stop():
                    raise PaycheckUnavailable("could not confirm previous paycheck server exit")
                if self._proc is None or self._proc.poll() is not None:
                    if not self._stop():
                        raise PaycheckUnavailable("could not confirm previous paycheck server exit")
                    self._start()
                return self._request_locked("tools/call", {"name": name, "arguments": arguments})
            except PaycheckUnavailable:
                self._stop()  # next call starts a fresh server
                self._interrupt_requested.clear()
                raise

    def _stop(self) -> bool:
        proc = self._proc
        if proc is None:
            self._cleanup_failed = False
            return True
        tree = self._tree
        cleanup_confirmed = True
        if tree is not None:
            try:
                tree_contained = tree.contained
                tree.kill_all()
                cleanup_confirmed = tree.cleanup_confirmed
                if not tree_contained:
                    _kill_process_tree(proc)
            except Exception:
                cleanup_confirmed = False
                _kill_process_tree(proc)
        # Kill first: closing stdout while the reader thread is blocked in read() would
        # wait for that read to finish.
        if proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                pass
            try:
                proc.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    proc.kill()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=5)
                except (OSError, subprocess.TimeoutExpired):
                    pass
        if proc.poll() is None or not cleanup_confirmed:
            # Keep the process/tree handles so a later close can retry; callers treat
            # False as an explicit cleanup failure instead of silently losing the PID
            # or forgetting that descendants may still be alive.
            self._cleanup_failed = True
            return False
        reader = self._reader_thread
        writer = self._writer_thread
        shutdown_deadline = time.monotonic() + _READER_SHUTDOWN_TIMEOUT_S
        for thread in (writer, reader):
            if thread is not None and thread.is_alive():
                thread.join(timeout=max(0, shutdown_deadline - time.monotonic()))
        if any(thread is not None and thread.is_alive() for thread in (writer, reader)):
            # A descendant outside the process-group boundary may still hold
            # a stdio pipe open. Closing a buffered stream while its reader/writer
            # thread is blocked can wait on that stream's lock, so retain the
            # handles and fail closed instead of hanging or reporting cleanup success.
            self._cleanup_failed = True
            return False
        if self._writer_thread is writer:
            self._writer_thread = None
        for stream in (proc.stdin, proc.stdout):
            try:
                if stream:
                    stream.close()
            except OSError:
                pass
        if self._proc is proc:
            self._proc = None
            self._tree = None
            self._reader_thread = None
        self._cleanup_failed = False
        return True

    def close(self) -> bool:
        with self._lock:
            return self._stop()

    def interrupt(self) -> None:
        """Kill an in-flight child without waiting for the request serialization lock."""
        self._interrupt_requested.set()
        proc, tree = self._proc, self._tree
        if proc is None:
            return
        if tree is not None:
            try:
                tree_contained = tree.contained
                methods = tree.kill_all()
            except Exception:
                _kill_process_tree(proc)
                return
            if tree_contained and methods:
                return
            if not tree_contained:
                _kill_process_tree(proc)
                return
        # ProcessTree may not have finished attaching the child to its Windows job
        # yet, or job creation may have failed. Kill the direct child so its blocked
        # stdio request wakes; call_tool's normal error path then finishes cleanup.
        try:
            if proc.poll() is None:
                proc.kill()
        except OSError:
            pass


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
    if not isinstance(result, dict) or (
        "isError" in result and result["isError"] is not False
    ):
        return _do_not_pay(url, "unreadable_paycheck_result")
    try:
        content = result["content"]
        embedded = content[0]["text"]
        if not isinstance(embedded, str):
            raise TypeError("paycheck content is not text")
        _check_json_complexity(embedded.encode("utf-8"))
        doc = json.loads(embedded)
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
        if isinstance(o, dict) and o.get("usable") is True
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
    close_requires_confirmation = True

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

    def close(self) -> bool:
        return self._client.close()

    def cancel_pending(self) -> None:
        """Interrupt quote I/O when an engine task is cancelled."""
        self._client.interrupt()
