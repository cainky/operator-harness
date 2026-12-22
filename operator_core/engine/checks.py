"""Validation shared by the engine and CLI for completion checks."""

from __future__ import annotations

from collections.abc import Sequence

DEFAULT_CHECK_TIMEOUT_S = 300


class CheckFailureSummary:
    """Keep bounded diagnostic output from both ends of a check run."""

    _HEAD_BYTES = 8192
    _TAIL_BYTES = 8064
    _OMITTED = "\n\n[intermediate check output omitted]\n\n"

    def __init__(self) -> None:
        self._head = bytearray()
        self._tail = bytearray()
        self._total = 0
        self._count = 0

    def add(self, report: str) -> None:
        data = (("\n\n" if self._count else "") + report).encode("utf-8")
        self._count += 1
        self._total += len(data)
        remaining = self._HEAD_BYTES - len(self._head)
        self._head.extend(data[:remaining])
        rest = data[remaining:]
        if len(rest) >= self._TAIL_BYTES:
            self._tail[:] = rest[-self._TAIL_BYTES:]
        else:
            self._tail.extend(rest)
            del self._tail[:max(0, len(self._tail) - self._TAIL_BYTES)]

    def __bool__(self) -> bool:
        return self._count > 0

    def render(self) -> str:
        if self._total <= len(self._head) + len(self._tail):
            return (self._head + self._tail).decode("utf-8")
        return (self._head.decode("utf-8", errors="ignore") + self._OMITTED
                + self._tail.decode("utf-8", errors="ignore"))


def validate_done_checks(checks: Sequence[Sequence[str]] | None) -> list[list[str]]:
    """Validate and copy check argument lists without running them."""
    if checks is None:
        return []
    if not isinstance(checks, Sequence) or isinstance(checks, (str, bytes)):
        raise ValueError("checks must be a sequence of command argument lists")
    result: list[list[str]] = []
    for check in checks:
        if (not isinstance(check, Sequence) or isinstance(check, (str, bytes))
                or not check or not isinstance(check[0], str) or not check[0]):
            raise ValueError("check must have a non-empty executable")
        if any(not isinstance(arg, str) or "\x00" in arg for arg in check):
            raise ValueError("check arguments must be strings without NUL bytes")
        try:
            for arg in check:
                arg.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ValueError("check arguments must be valid Unicode text") from exc
        result.append(list(check))
    return result
