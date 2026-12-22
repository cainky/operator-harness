"""Validate values accepted by Python but not representable in UTF-8 JSON."""

from __future__ import annotations

import math


def validate_json_values(
    data: object, *, check_finite: bool = True, max_string_chars: int | None = None,
) -> None:
    pending = [(data, False)]
    active: set[int] = set()
    complete: set[int] = set()
    while pending:
        value, leaving = pending.pop()
        if leaving:
            active.remove(id(value))
            complete.add(id(value))
            continue
        if isinstance(value, str):
            if max_string_chars is not None and len(value) > max_string_chars:
                raise ValueError("JSON string exceeds the size limit")
            value.encode("utf-8")
        elif check_finite and isinstance(value, float) and not math.isfinite(value):
            raise ValueError("Non-finite JSON number")
        elif isinstance(value, (dict, list)):
            marker = id(value)
            if marker in active:
                raise ValueError("Cyclic JSON value")
            if marker in complete:
                continue
            active.add(marker)
            pending.append((value, True))
            if isinstance(value, dict):
                if any(not isinstance(key, str) for key in value):
                    raise ValueError("JSON object keys must be strings")
                pending.extend((item, False) for item in value.keys())
                pending.extend((item, False) for item in value.values())
            else:
                pending.extend((item, False) for item in value)
        elif value is not None and not isinstance(value, (bool, int, float)):
            raise ValueError("Value is not a JSON type")
