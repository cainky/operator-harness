"""Spend seam: the interface between the engine and anything that can move money.

The engine never holds keys. It talks to a ``SignerBackend``, which owns the
wallet, quotes prices, and independently enforces its own spending cap. Today the
only backend is ``MockLedgerSigner`` (no keys, no network, no real money). A real
signer will run in a separate OS process behind the same three methods, so swapping
it in changes no engine code.

Trust rules baked into this module:

* The ``verdict`` (``ok`` / ``caution`` / ``do_not_pay``) comes from the backend's
  ``quote()``, never from the model. A model cannot argue its way to ``ok``.
* The backend enforces its own cap. The engine also tracks spend for deterministic
  stops and reports, but a bug in the engine must not be able to overspend.
* URLs are logged without query strings, fragments or userinfo (they often carry
  tokens).
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import hashlib
import ipaddress
import math
import re
import socket
import threading
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Protocol, runtime_checkable
from urllib.parse import urlsplit

from operator_core.tools.base import ToolResult

# Verdicts a backend may return from quote().
VERDICT_OK = "ok"
VERDICT_CAUTION = "caution"
VERDICT_DO_NOT_PAY = "do_not_pay"
VERDICTS = frozenset({VERDICT_OK, VERDICT_CAUTION, VERDICT_DO_NOT_PAY})

# settlement_status values written to run.jsonl.
STATUS_MOCK = "mock"
STATUS_SETTLED = "settled"
STATUS_FAILED = "failed"
STATUS_MISMATCH = "mismatch"
STATUS_NOT_ATTEMPTED = "not_attempted"
# Statuses where money (real or mock) left the wallet and counts against the budget.
SPENT_STATUSES = frozenset({STATUS_MOCK, STATUS_SETTLED, STATUS_MISMATCH})

# policy_decision values written to spend events.
DECISION_ALLOW = "allow"
DECISION_PROMPT_APPROVED = "prompt_approved"
DECISION_PROMPT_DENIED = "prompt_denied"
DECISION_DENY = "deny"  # prompt needed but no user available
DECISION_HARD_DENY = "hard_deny"
DECISION_BUDGET_EXCEEDED = "budget_exceeded"

MICRO = 1_000_000  # USDC has 6 decimals; all money arithmetic is in integer micro-USD
DNS_LOOKUP_TIMEOUT_S = 10.0
_DNS_LOOKUP_WORKERS = 4
_DNS_LOOKUP_EXECUTOR = concurrent.futures.ThreadPoolExecutor(
    max_workers=_DNS_LOOKUP_WORKERS, thread_name_prefix="operator-dns"
)
_DNS_LOOKUP_SLOTS = threading.BoundedSemaphore(_DNS_LOOKUP_WORKERS)


def to_micro(usd: float) -> int:
    """USD -> integer micro-USD (rounded), so 0.01 + 0.02 == 0.03 exactly."""
    # Multiplying a finite but very large float by MICRO can overflow to infinity
    # before round() sees it. Decimal-from-string keeps the conversion finite and
    # lets budget checks reject huge quotes instead of crashing the engine.
    return round(Decimal(str(usd)) * MICRO)


def from_micro(micro: int) -> float:
    """Integer micro-USD -> USD, as the canonical float written to run.jsonl."""
    return micro / MICRO


def is_finite_usd(value: object) -> bool:
    """Whether a number is a non-negative USD value representable as a float.

    ``math.isfinite`` converts integers to float and raises ``OverflowError`` for
    sufficiently large values. Signer and model inputs are untrusted, so treat
    those as invalid instead of letting validation abort accounting.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value) and value >= 0
    except (OverflowError, TypeError, ValueError):
        return False


def sanitize_url(url: str) -> str | None:
    """Return scheme://host[:port]/path, or None if the URL is not http(s)."""
    try:
        parts = urlsplit(url.strip())
    except ValueError:
        return None
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return None
    host = _canonical_host(parts.hostname)
    if host is None:
        return None
    if ":" in host:  # IPv6 literal
        host = f"[{host}]"
    try:
        port = f":{parts.port}" if parts.port else ""
    except ValueError:
        return None
    return f"{parts.scheme}://{host}{port}{parts.path}"


_HOSTNAME_RE = re.compile(r"^[a-z0-9.-]+$")


def _canonical_host(hostname: str) -> str | None:
    """Lowercase ASCII host, or None if it is not a plain hostname / IP literal.

    Rejects percent-encoding, backslashes, zone ids and anything else that a URL
    parser downstream (paycheck runs on Node) might decode into a different host
    than the one the private-address check looked at. IDNs become punycode.
    """
    host = hostname.lower()
    if "%" in host:
        return None
    if ":" in host:
        try:
            return str(ipaddress.IPv6Address(host))
        except ValueError:
            return None  # includes zone ids ("fe80::1%eth0")
    try:
        host = host.encode("idna").decode("ascii")
    except UnicodeError:
        return None
    return host if _HOSTNAME_RE.match(host) else None


_NAT64 = ipaddress.ip_network("64:ff9b::/96")
_IPV4_TRANSLATED = ipaddress.ip_network("::ffff:0:0:0/96")  # RFC 2765 SIIT
_SITE_LOCAL = ipaddress.ip_network("fec0::/10")  # deprecated, still routed internally
_V4_COMPATIBLE = ipaddress.ip_network("::/96")
_IETF_PROTOCOL_BLOCK = ipaddress.ip_network("192.0.0.0/24")  # includes 192.0.0.9 (PCP anycast)


def _is_private_ip(addr: str) -> bool:
    ip = ipaddress.ip_address(addr.split("%")[0])
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped:
            ip = ip.ipv4_mapped
        elif ip in _SITE_LOCAL:
            return True
        elif ip in _NAT64 or ip in _IPV4_TRANSLATED or (ip in _V4_COMPATIBLE and int(ip) > 1):
            # IPv4 embedded in an IPv6 address (NAT64 / IPv4-compatible): judge the IPv4.
            ip = ipaddress.IPv4Address(ip.packed[-4:])
    if isinstance(ip, ipaddress.IPv4Address) and ip in _IETF_PROTOCOL_BLOCK:
        return True
    return not ip.is_global or ip.is_multicast


def _literal_ip(host: str) -> str | None:
    """Return the dotted/IPv6 form if *host* is an IP literal in any notation, else None.

    inet_aton accepts the legacy forms browsers and libc also accept: 2130706433,
    0x7f.1, 127.1, 0177.0.0.1.
    """
    try:
        ipaddress.ip_address(host.split("%")[0] if ":" in host else host)
        return host
    except ValueError:
        pass
    try:
        return socket.inet_ntoa(socket.inet_aton(host))
    except OSError:
        return None


def target_refusal(url: str, resolve: bool, resolver=socket.getaddrinfo) -> str | None:
    """Return a reason to refuse this target, or None if it looks like a public host.

    Literal IPs (any notation) and ``localhost``-style names are always checked. With
    ``resolve=True`` (a backend that makes real requests) every DNS answer must be public,
    and a name that does not resolve is refused: "refuse if any answer is private".
    """
    host = (urlsplit(url).hostname or "").rstrip(".")
    if host == "localhost" or host.endswith((".localhost", ".local", ".internal")):
        return "target is a local hostname"
    literal = _literal_ip(host)
    if literal is not None:
        return "target is a private address" if _is_private_ip(literal) else None
    if not resolve:
        return None
    try:
        answers = resolver(host, None)
    except OSError:
        return "target hostname does not resolve"
    if not answers:
        return "target hostname does not resolve"
    for answer in answers:
        if _is_private_ip(answer[4][0]):
            return "target resolves to a private address"
    return None


async def target_refusal_bounded(
    url: str,
    *,
    resolve: bool,
    resolver=socket.getaddrinfo,
    timeout_s: float = DNS_LOOKUP_TIMEOUT_S,
) -> str | None:
    """Resolve targets under a deadline without consuming the shared async pool.

    Resolver calls cannot be stopped once the OS lookup is in progress. Keep them
    in a dedicated pool and admit at most one lookup per worker, so timed-out DNS
    cannot queue unbounded work or starve unrelated ``asyncio.to_thread`` tasks.
    """
    if not resolve:
        return target_refusal(url, resolve=False, resolver=resolver)
    if not _DNS_LOOKUP_SLOTS.acquire(blocking=False):
        return "target hostname resolution capacity is exhausted"

    release_lock = threading.Lock()
    released = False

    def release_slot() -> None:
        nonlocal released
        with release_lock:
            if not released:
                released = True
                _DNS_LOOKUP_SLOTS.release()

    def lookup() -> str | None:
        try:
            return target_refusal(url, resolve=True, resolver=resolver)
        finally:
            release_slot()

    try:
        worker = _DNS_LOOKUP_EXECUTOR.submit(lookup)
    except RuntimeError:
        release_slot()
        return "target hostname resolution is unavailable"
    worker.add_done_callback(lambda done: release_slot() if done.cancelled() else None)
    try:
        return await asyncio.wait_for(asyncio.wrap_future(worker), timeout=timeout_s)
    except TimeoutError:
        return "target hostname resolution timed out"
    except Exception:
        return "target hostname resolution failed"


@dataclass(frozen=True)
class Quote:
    """A price quote plus the backend's pre-flight verdict."""

    url: str  # sanitized
    verdict: str
    quoted_usd: float
    network: str
    pay_to: str
    findings: tuple[str, ...] = ()


@dataclass(frozen=True)
class PayOutcome:
    """What the backend reports after attempting a payment."""

    status: str  # one of the STATUS_* values
    settled_usd: float = 0.0
    tx_hash: str | None = None
    error: str | None = None


class PaymentResult(ToolResult):
    """Tool result returned to the model after an x402_pay call."""

    url: str = ""
    settled_usd: float = 0.0
    tx_hash: str | None = None
    settlement_status: str = STATUS_NOT_ATTEMPTED
    remaining_usd: float | None = None


@runtime_checkable
class SignerBackend(Protocol):
    """Everything the engine needs from a wallet. Keys never cross this boundary.

    A resource-owning backend may also define a synchronous ``close()`` method.
    Backends that need explicit cleanup confirmation set
    ``close_requires_confirmation = True`` and return exactly ``True`` on success.
    An unconfirmed close may be retried and must be safe to call again.
    """

    def quote(self, url: str) -> Quote:
        """Pre-flight: price and verdict for a (sanitized) URL. Spends nothing."""
        ...

    def authorize_and_pay(self, quote: Quote) -> PayOutcome:
        """Pay exactly the quote the policy engine approved. Enforces the backend's own cap.

        The quote is *pinned*: a real backend must sign only for ``quote.pay_to`` on
        ``quote.network`` for an amount <= ``quote.quoted_usd``, and must refuse (status
        ``failed``) if the seller's 402 challenge changed since quote() (bait-and-switch).
        """
        ...

    def balance_remaining(self) -> float:
        """USD the backend will still authorize under its own cap."""
        ...

    makes_network_requests: bool
    """True if quote()/authorize_and_pay() make outbound HTTP requests from the host.
    The engine then resolves DNS and refuses private targets before calling quote()."""


def signer_cleanup_confirmed(signer: object, result: object) -> bool:
    """Accept conventional None closes only when explicit confirmation is not required."""
    return result is True or (
        result is None and getattr(signer, "close_requires_confirmation", False) is not True
    )


@dataclass
class MockLedgerSigner:
    """In-memory signer for development and tests. Holds no keys and moves no money.

    ``prices`` and ``verdicts`` map a lowercase hostname to a price / verdict;
    anything unlisted costs ``default_price_usd`` with verdict ``ok``.
    """

    cap_usd: float
    default_price_usd: float = 0.01
    prices: dict[str, float] = field(default_factory=dict)
    verdicts: dict[str, str] = field(default_factory=dict)
    blocked_pay_to: frozenset[str] = frozenset()
    network: str = "mock"
    # Simulates a seller changing its 402 challenge between the unpaid probe (quote)
    # and the paid request: host -> price / pay_to the seller demands at pay time.
    pay_time_prices: dict[str, float] = field(default_factory=dict)
    pay_time_pay_to: dict[str, str] = field(default_factory=dict)
    makes_network_requests: bool = False

    def __post_init__(self) -> None:
        if not is_finite_usd(self.cap_usd):
            raise ValueError("cap_usd must be a finite, non-negative number")
        self._spent_micro = 0
        self._seq = 0
        self._lock = threading.Lock()

    @staticmethod
    def _host(url: str) -> str:
        return (urlsplit(url).hostname or "").lower()

    def quote(self, url: str) -> Quote:
        host = self._host(url)
        verdict = self.verdicts.get(host, VERDICT_OK)
        pay_to = "MOCK" + hashlib.sha256(host.encode()).hexdigest()[:20].upper()
        findings: list[str] = []
        if pay_to in self.blocked_pay_to:
            verdict = VERDICT_DO_NOT_PAY
            findings.append("pay_to_blocked")
        return Quote(
            url=url,
            verdict=verdict,
            quoted_usd=round(self.prices.get(host, self.default_price_usd), 6),
            network=self.network,
            pay_to=pay_to,
            findings=tuple(findings),
        )

    def authorize_and_pay(self, quote: Quote) -> PayOutcome:
        with self._lock:
            # The engine validates quotes before reaching the signer, but the
            # backend owns an independent cap. Reject malformed direct calls
            # here as well so negative prices cannot decrement the ledger and
            # replenish that cap.
            if (
                not isinstance(quote, Quote)
                or quote.verdict not in (VERDICT_OK, VERDICT_CAUTION, VERDICT_DO_NOT_PAY)
                or not is_finite_usd(quote.quoted_usd)
                or not isinstance(quote.pay_to, str) or not quote.pay_to
                or not isinstance(quote.network, str) or not quote.network
                or not isinstance(quote.url, str)
            ):
                return PayOutcome(STATUS_FAILED, error="signer refused: malformed quote")
            if quote.verdict == VERDICT_DO_NOT_PAY or quote.pay_to in self.blocked_pay_to:
                return PayOutcome(STATUS_FAILED, error="signer refused: do_not_pay")
            # The quote is pinned: sign only if the seller's challenge still matches it.
            host = self._host(quote.url)
            demanded_usd = self.pay_time_prices.get(host, quote.quoted_usd)
            if not is_finite_usd(demanded_usd):
                return PayOutcome(STATUS_FAILED, error="challenge changed: invalid price")
            quoted_micro = to_micro(quote.quoted_usd)
            if to_micro(demanded_usd) > quoted_micro:
                return PayOutcome(STATUS_FAILED, error="challenge changed: price above quote")
            if self.pay_time_pay_to.get(host, quote.pay_to) != quote.pay_to:
                return PayOutcome(STATUS_FAILED, error="challenge changed: pay_to differs")
            if self._spent_micro + quoted_micro > to_micro(self.cap_usd):
                return PayOutcome(STATUS_FAILED, error="signer cap exceeded")
            self._seq += 1
            self._spent_micro += quoted_micro
            digest = hashlib.sha256(f"{quote.url}|{self._seq}".encode()).hexdigest()[:16]
            return PayOutcome(
                STATUS_MOCK, settled_usd=quote.quoted_usd, tx_hash=f"mock_tx_{digest}"
            )

    def balance_remaining(self) -> float:
        with self._lock:
            return from_micro(max(to_micro(self.cap_usd) - self._spent_micro, 0))
