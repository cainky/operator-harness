"""Redaction and size-bounding of text that reaches run.jsonl."""

from __future__ import annotations

from itertools import islice
from typing import Any

from operator_core.redaction import Redactor

_LOG_REDACTOR = Redactor()


def _loggable(value: Any, depth: int = 0) -> Any:
    """Redact credentials and bound the size of a tool argument before it hits run.jsonl."""
    if isinstance(value, str):
        text, _ = _LOG_REDACTOR.redact(value)
        return f"{text[:100]}... ({len(value)} chars)" if len(text) > 100 else text
    if depth >= 4:
        return "<nested>"
    if isinstance(value, list):
        items = [_loggable(v, depth + 1) for v in value[:20]]
        if len(value) > 20:
            items.append(f"... ({len(value)} items)")
        return items
    if isinstance(value, dict):
        result = {}
        for key, item in islice(value.items(), 20):
            clean_key, _ = _LOG_REDACTOR.redact(key)
            label = _loggable(clean_key, depth + 1)
            base = label
            suffix = 2
            while label in result:
                label = f"{base}#{suffix}"
                suffix += 1
            if isinstance(item, str):
                prefix = f"{clean_key}="
                redacted, _ = _LOG_REDACTOR.redact(prefix + item)
                item = redacted[len(prefix):] if redacted.startswith(prefix) else "[REDACTED]"
            result[label] = _loggable(item, depth + 1)
        return result
    return value


def _summarize_args(args: dict[str, Any]) -> dict[str, Any]:
    """Create a summary of tool arguments for logging (secrets redacted, sizes bounded)."""
    # Reports use these fields even if a model puts them after many extra keys.
    selected = {key: args[key] for key in ("path", "cmd") if key in args}
    for key, value in args.items():
        if len(selected) == 20:
            break
        selected.setdefault(key, value)
    return _loggable(selected)


def _bounded_log_text(
    value: str | None, max_bytes: int, *, keep_tail: bool = True,
) -> tuple[str | None, bool]:
    """Bound log fields without splitting Unicode, indicating omitted text."""
    if value is None:
        return None, False
    raw = value.encode("utf-8")
    if len(raw) <= max_bytes:
        return value, False
    if keep_tail:
        marker = "[truncated] "
        return marker + raw[-(max_bytes - len(marker)):].decode("utf-8", errors="ignore"), True
    marker = " [truncated]"
    return raw[:max_bytes - len(marker)].decode("utf-8", errors="ignore") + marker, True


def provider_error_detail(exc: Exception) -> str | None:
    """Redacted, size-bounded text describing a failed provider request."""
    try:
        detail = str(exc).encode("utf-8", errors="replace").decode("utf-8")
    except Exception:
        detail = type(exc).__name__
    return _bounded_log_text(_LOG_REDACTOR.redact(detail)[0], 2048)[0]
